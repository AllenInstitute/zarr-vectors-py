"""A damaged stored object is reported by name, never read as missing data."""

from __future__ import annotations

import asyncio
import json
import shutil

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.exceptions import DamagedDataError, StoreError
from zarr_vectors.validate import validate

N = 60


@pytest.fixture(params=["plain", "sharded"])
def store(tmp_path, request):
    rng = np.random.default_rng(3)
    path = tmp_path / "s.zv"
    ds = zv.create(path, schema=zv.Schema(
        ndim=3, bounds=([0.0] * 3, [100.0] * 3), kind="graph",
        layout=zv.Layout(cells=[3, 3, 3], shard_cells=3 if request.param == "sharded" else None),
    ))
    ds.add_graph(
        rng.random((N, 3)) * 99 + 0.5, np.c_[np.arange(N - 1), np.arange(1, N)],
        attributes={"i": np.arange(N)}, edge_attributes={"w": np.arange(N - 1.0)},
    )
    return path


def _first_chunk(store, array):
    return next(f for f in sorted((store / "0" / array / "c").rglob("*")) if f.is_file())


@pytest.mark.parametrize(
    "array", ["vertices", "vertex_attributes/i", "links/0", "vertex_fragments"])
def test_a_cut_off_chunk_names_its_array(store, array):
    chunk = _first_chunk(store, array)
    chunk.write_bytes(chunk.read_bytes()[:-5])
    with pytest.raises(DamagedDataError, match=array):
        zv.open(store).read()


def test_a_cut_off_id_list_names_its_array(tmp_path):
    path = tmp_path / "p.zv"
    ds = zv.create(path, schema=zv.Schema(
        ndim=3, bounds=([0.0] * 3, [100.0] * 3), kind="point_cloud"))
    ds.add_points(
        np.random.default_rng(0).random((N, 3)) * 99, object_ids=np.repeat([3, 9, 11], N // 3))
    _first_chunk(path, "object_index/object_ids").write_bytes(b"")
    with pytest.raises(DamagedDataError, match="object_ids"):
        zv.open(path).read(objects=[9])


@pytest.mark.parametrize(
    "body", [b"", b"{", b"\xff\xfe", b"[]", b'{"zarr_format": 3, "node_type": "x"}'])
@pytest.mark.parametrize("node", ["", "0/vertices", "0/vertex_attributes/i"])
def test_damaged_metadata_is_named(store, node, body):
    (store / node / "zarr.json").write_bytes(body)
    # zarr calls a root of an unknown type "no group here".
    kind = DamagedDataError if node else (DamagedDataError, StoreError)
    with pytest.raises(kind, match=node or "the root|Not a valid ZV store"):
        zv.open(store).read()


def test_a_missing_fragment_index_does_not_drop_its_rows(tmp_path):
    path = tmp_path / "p.zv"
    ds = zv.create(path, schema=zv.Schema(
        ndim=3, bounds=([0.0] * 3, [100.0] * 3), kind="point_cloud",
        layout=zv.Layout(cells=[3, 3, 3])))
    ds.add_points(np.random.default_rng(0).random((N, 3)) * 99)
    _first_chunk(path, "vertex_fragments").unlink()
    with pytest.raises(DamagedDataError, match="vertex_fragments"):
        zv.open(path).read()
    assert not validate(path, level=3).ok


@pytest.mark.parametrize(
    "node", ["vertex_attributes", "vertex_attributes/i", "link_attributes/w", "vertex_fragments"])
def test_validate_notices_an_array_without_its_metadata(store, node):
    assert validate(store, level=1).ok
    (store / "0" / node / "zarr.json").unlink()
    report = validate(store, level=1)
    assert not report.ok
    assert any(node in e for e in report.errors), report.errors


def test_validate_ignores_an_empty_directory_and_a_working_copy(store):
    (store / "0" / "leftover").mkdir()
    copy = store / "0" / "__set_octree"
    (copy / "vertices").mkdir(parents=True)
    (copy / "zarr.json").write_bytes((store / "0" / "vertex_attributes" / "zarr.json").read_bytes())
    (copy / "vertices" / "c").write_bytes(b"x")
    assert validate(store, level=1).ok


def test_async_reads_name_the_damage(store):
    from zarr_vectors.core.aio import read_async
    from zarr_vectors.types.graphs import read_graph

    chunk = _first_chunk(store, "vertices")
    chunk.write_bytes(chunk.read_bytes()[:-5])
    with pytest.raises(DamagedDataError, match="vertices"):
        asyncio.run(read_async(read_graph, str(store)))


def test_an_edit_does_not_overwrite_what_it_cannot_read(store):
    chunk = _first_chunk(store, "vertices")
    chunk.write_bytes(chunk.read_bytes()[:-5])
    before = {f: f.read_bytes() for f in store.rglob("*") if f.is_file()}
    with pytest.raises(DamagedDataError):
        with zv.open(store, mode="r+").editing() as edit:
            for at in np.random.default_rng(3).random((N, 3)) * 99 + 0.5:
                edit.move_vertex(at=at, to=[50.0, 50.0, 50.0])
    assert {f: f.read_bytes() for f in store.rglob("*") if f.is_file()} == before


def test_a_missing_store_is_not_damage(store):
    shutil.rmtree(store)
    with pytest.raises(StoreError):
        zv.open(store)
    assert not issubclass(DamagedDataError, StoreError)


def _zstd_codecs(codecs):
    for codec in codecs:
        config = codec.get("configuration") or {}
        if codec["name"] == "zstd":
            yield config
        yield from _zstd_codecs(config.get("codecs", []))


def test_every_array_of_a_default_store_has_a_checksum(store):
    zv.open(store, mode="r+").build_pyramid(factors=[(2.0, 1.0)])
    nodes = [json.loads(f.read_text()) for f in store.rglob("zarr.json")]
    found = [c for n in nodes for c in _zstd_codecs(n.get("codecs", []))]
    assert len(found) > 5 and all(c["checksum"] for c in found)


@pytest.mark.parametrize("array", ["vertices", "vertex_attributes/i", "link_attributes/w/0"])
def test_a_changed_byte_is_noticed_wherever_it_is(store, array):
    good = zv.open(store).read()
    chunk = _first_chunk(store, array)
    body = chunk.read_bytes()
    for at in range(0, len(body), 7):
        changed = bytearray(body)
        changed[at] ^= 0x10
        chunk.write_bytes(changed)
        try:
            read = zv.open(store).read()
        except DamagedDataError:
            continue
        # Bits a frame does not use; what is read must be right.
        np.testing.assert_array_equal(read.positions, good.positions)
        np.testing.assert_array_equal(read.attributes["i"], good.attributes["i"])
        np.testing.assert_array_equal(read.edge_attributes["w"], good.edge_attributes["w"])


def test_a_codec_list_is_used_as_given():
    from zarr_vectors.encoding.compression import resolve_compressor

    given = {"name": "zstd", "configuration": {"level": 5}}
    assert resolve_compressor([given]) == [{"name": "bytes"}, given]
