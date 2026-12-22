"""Creating or writing never removes what is already at the target."""

from __future__ import annotations

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore, MemoryStore

import zarr_vectors as zv
from zarr_vectors.building import create_store, open_store
from zarr_vectors.exceptions import StoreError, UnsupportedFormatVersionError
from zarr_vectors.types.points import read_points, write_points

PTS = np.random.default_rng(0).uniform(0, 100, (20, 3)).astype(np.float32)
SCHEMA = zv.Schema(bounds=((0.0, 0.0, 0.0), (100.0, 100.0, 100.0)))


def _obstore_memory():
    obstore = pytest.importorskip("obstore")
    from zarr.storage import ObjectStore

    return ObjectStore(obstore.store.MemoryStore())


@pytest.fixture(params=["memory", "local_object", "obstore"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStore()
    if request.param == "local_object":
        return LocalStore(tmp_path / "s")
    return _obstore_memory()


def _foreign_group(store):
    zarr.open_group(store, mode="a").create_array("image", data=np.arange(5))


def _foreign_array(store):
    zarr.create_array(store, data=np.arange(5))


def _old_format(store):
    root = zarr.open_group(store, mode="a")
    root.attrs["zarr_vectors"] = {"zv_version": "0.9.0"}


@pytest.mark.parametrize("fill", [_foreign_group, _foreign_array, _old_format])
@pytest.mark.parametrize("call", [
    lambda s: write_points(s, PTS, chunk_shape=(100.0,) * 3),
    lambda s: create_store(s),
    lambda s: zv.create(s, schema=SCHEMA),
    lambda s: zv.open_or_create(s, schema=SCHEMA),
])
def test_existing_keys_survive(store, fill, call):
    fill(store)
    before = dict(_contents(store))
    with pytest.raises((StoreError, UnsupportedFormatVersionError)):
        call(store)
    assert dict(_contents(store)) == before


def _contents(store):
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.sync import sync

    async def read():
        return [
            (key, (await store.get(key, default_buffer_prototype())).to_bytes())
            async for key in store.list_prefix("")
        ]

    return sync(read())


def test_populated_store_is_kept_unless_overwrite(store):
    write_points(store, PTS, chunk_shape=(100.0,) * 3)
    for call in (create_store, lambda s: zv.create(s, schema=SCHEMA)):
        with pytest.raises(StoreError, match="already exists"):
            call(store)
    assert read_points(store)["vertex_count"] == 20
    create_store(store, overwrite=True)
    assert open_store(store)["0"].list_chunks("vertices") == []
    write_points(store, PTS[:3], chunk_shape=(100.0,) * 3, overwrite=True)
    assert read_points(store)["vertex_count"] == 3


def test_overwrite_stays_inside_its_prefix(tmp_path):
    keep = tmp_path / "keep"
    keep.write_text("x")
    write_points(tmp_path / "s.zv", PTS, chunk_shape=(100.0,) * 3)
    create_store(tmp_path / "s.zv", overwrite=True)
    assert keep.read_text() == "x"


def _write_again(kind, path):
    from zarr_vectors.types.graphs import write_graph
    from zarr_vectors.types.lines import write_lines
    from zarr_vectors.types.meshes import write_mesh
    from zarr_vectors.types.polylines import write_polylines

    cs = (100.0,) * 3
    edges = np.array([[0, 1]])
    return {
        "points": lambda: write_points(path, PTS, chunk_shape=cs),
        "lines": lambda: write_lines(path, PTS.reshape(-1, 2, 3), chunk_shape=cs),
        "polylines": lambda: write_polylines(path, [PTS], chunk_shape=cs),
        "graph": lambda: write_graph(path, PTS, edges, chunk_shape=cs),
        "skeleton": lambda: write_graph(path, PTS, edges, chunk_shape=cs, kind="skeleton"),
        "mesh": lambda: write_mesh(path, PTS, np.array([[0, 1, 2]]), chunk_shape=cs),
    }[kind]


@pytest.mark.parametrize(
    "kind", ["points", "lines", "polylines", "graph", "skeleton", "mesh"])
def test_second_write_is_refused(tmp_path, kind):
    path = tmp_path / "s.zv"
    write_points(path, PTS, chunk_shape=(100.0,) * 3)
    with pytest.raises(StoreError, match="already holds 20 vertices"):
        _write_again(kind, path)()
    assert read_points(path)["vertex_count"] == 20


def test_cells_without_a_count_also_refuse(tmp_path):
    from zarr_vectors.building import get_resolution_level, write_chunk_vertices

    root = create_store(tmp_path / "s.zv")
    write_chunk_vertices(get_resolution_level(root, 0), (0, 0, 0), [PTS])
    with pytest.raises(StoreError, match="already holds vertex data"):
        write_points(tmp_path / "s.zv", PTS[:2], chunk_shape=(128.0,) * 3)
