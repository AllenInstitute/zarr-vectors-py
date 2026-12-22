"""Cases a random round-trip and edit check found wrong, one test each."""

from __future__ import annotations

import asyncio
import pickle

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.exceptions import EditError
from zarr_vectors.ops.vacuum import vacuum
from zarr_vectors.validate import validate

KINDS = ["point_cloud", "line", "streamline", "polyline", "mesh", "graph", "skeleton"]
N = 24


def _store(target, kind, *, ndim=3, bounds=None, seed=0, low=5.0, high=45.0, **kw):
    """A store of ``N`` vertices between ``low`` and ``high``; vertex ``i``
    has attribute ``i``."""
    lay = {"cells": [4] * ndim, **kw.pop("layout", {})}
    ds = zv.create(
        target,
        schema=zv.Schema(
            ndim=ndim, bounds=bounds or ([0.0] * ndim, [100.0] * ndim), kind=kind,
            position_dtype="float64", layout=zv.Layout(**lay),
        ),
        **kw,
    )
    r = np.random.default_rng(seed)
    pos = low + r.random((N, ndim)) * (high - low)
    ids = np.arange(N)
    attrs = {"i": ids, "v": r.random((N, 3)).astype("f4")}
    edges = np.c_[np.arange(1, N), np.arange(N - 1)]
    if kind == "point_cloud":
        ds.add_points(pos, attributes=attrs)
    elif kind == "line":
        ds.add_lines(pos.reshape(-1, 2, ndim))
    elif kind in ("streamline", "polyline"):
        ds.add_polylines(
            np.split(pos, 4), streamlines=kind == "streamline",
            attributes={k: np.split(v, 4) for k, v in attrs.items()},
        )
    elif kind == "mesh":
        ds.add_mesh(pos, np.c_[edges[:-1], np.arange(2, N)], attributes=attrs)
    else:
        ds.add_graph(
            pos, edges, attributes=attrs, tree=kind == "skeleton",
            edge_attributes={"w": np.arange(N - 1.0)},
        )
    return pos


def _sorted(rows):
    rows = np.asarray(rows)
    return rows[np.lexsort(rows.T[::-1])]


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "mesh"])
def test_one_dimensional_store_reads_and_validates(tmp_path, kind):
    path = str(tmp_path / "s.zv")
    pos = _store(path, kind, ndim=1)
    ds = zv.open(path)
    assert np.array_equal(_sorted(ds.read().positions), _sorted(pos))
    box = ds.read(bbox=([10.0], [30.0]))
    assert box.positions.ndim == 2 and box.positions.shape[1] == 1
    if kind in ("point_cloud", "graph", "skeleton"):
        inside = pos[(pos[:, 0] >= 10) & (pos[:, 0] <= 30)]
        assert np.array_equal(_sorted(box.positions), _sorted(inside))
    report = validate(path, level=5)
    assert report.ok, report.errors


@pytest.mark.parametrize("kind", KINDS)
def test_empty_selection_has_the_columns_of_a_full_one(tmp_path, kind):
    path = str(tmp_path / "s.zv")
    _store(path, kind)
    ds = zv.open(path)
    full = ds.read()
    for empty in (
        ds.read(bbox=([80.0] * 3, [90.0] * 3)),   # chunks nobody wrote
        ds.read(bbox=([5.0001] * 3, [5.0002] * 3)) if kind == "mesh" else None,
    ):
        if empty is None:
            continue
        assert empty.vertex_count == 0
        assert empty.positions.shape == (0, 3)
        assert empty.positions.dtype == full.positions.dtype
        assert set(empty.attributes) == set(full.attributes)
        for name, column in full.attributes.items():
            assert empty.attributes[name].dtype == column.dtype
            assert empty.attributes[name].shape == (0, *column.shape[1:])
        if kind in ("graph", "skeleton"):
            w = empty.edge_attributes["w"]
            assert w.shape == (0,) and w.dtype == np.float64


@pytest.mark.parametrize("shard_cells", [None, 2])
@pytest.mark.parametrize("kind", ["point_cloud", "polyline", "graph", "mesh"])
@pytest.mark.parametrize("low", [5.0, 55.0])
def test_vertex_moves_anywhere_inside_the_declared_bounds(tmp_path, kind, shard_cells, low):
    """The data fills one corner of the bounds; the grid covers all of them."""
    path = str(tmp_path / "s.zv")
    pos = _store(path, kind, low=low, high=low + 30, layout={"shard_cells": shard_cells})
    ends = {0: [99.0, 1.0, 99.0], 7: [1.0, 1.0, 1.0], 12: [99.0, 99.0, 99.0]}
    with zv.open(path, mode="r+").editing() as edit:
        for i, to in ends.items():
            edit.move_vertex(at=pos[i].tolist(), to=to)
            pos[i] = to
    out = zv.open(path).read()
    order = np.argsort(out.attributes["i"])
    assert np.array_equal(out.positions[order], pos)
    report = validate(path, level=5)
    assert report.ok, report.errors


def test_every_array_of_a_level_has_the_declared_grid(tmp_path):
    path = str(tmp_path / "s.zv")
    _store(path, "graph", low=55.0, high=80.0)
    level = get_resolution_level(zv.open(path).store, 0)
    grids = {
        name: tuple(level.zarr_group[name].shape)
        for name in ("vertices", "vertex_fragments", "vertex_attributes/i")
    }
    assert set(grids.values()) == {(5, 5, 5)}, grids


def test_edit_applies_the_grid_origin(tmp_path):
    """Chunk coordinates are absolute; a grid need not start at zero."""
    path = str(tmp_path / "s.zv")
    pos = _store(path, "point_cloud", bounds=([50.0] * 3, [150.0] * 3), low=60.0, high=140.0)
    with zv.open(path, mode="r+").editing() as edit:
        edit.move_vertex(at=pos[0].tolist(), to=[149.0, 149.0, 149.0])
    assert [149.0] * 3 in zv.open(path).read().positions.tolist()
    with (
        pytest.raises(EditError, match="outside the store's chunk grid"),
        zv.open(path, mode="r+").editing() as edit,
    ):
        edit.move_vertex(at=pos[1].tolist(), to=[10.0, 10.0, 10.0])


def test_vacuum_takes_a_path(tmp_path):
    path = str(tmp_path / "s.zv")
    _store(path, "polyline")
    with zv.open(path, mode="r+").editing() as edit:
        edit.remove_object(0)
    assert vacuum(path).oid_remap
    assert len(zv.open(path).level(0).objects.ids()) == 3


# ----------------------------------------------------------------- icechunk

@pytest.mark.parametrize("kind", ["point_cloud", "polyline", "line"])
def test_octree_shards_on_icechunk(tmp_path, kind):
    """The shard index is read with a suffix longer than a small shard."""
    pytest.importorskip("icechunk")
    pytest.importorskip("zarr_octree")
    opts = zv.StorageOptions(backend="icechunk")
    path = str(tmp_path / "s.ice")
    ds = zv.create(
        path,
        schema=zv.Schema(
            ndim=3, bounds=([0.0] * 3, [100.0] * 3), kind=kind, position_dtype="float64",
            layout=zv.Layout(cells=[4, 4, 4], shard_cells=2, octree=True),
        ),
        storage=opts,
    )
    pos = np.random.default_rng(0).random((N, 3)) * 90
    if kind == "point_cloud":
        ds.add_points(pos)
    elif kind == "line":
        ds.add_lines(pos.reshape(-1, 2, 3))
    else:
        ds.add_polylines(np.split(pos, 4))
    assert np.array_equal(_sorted(ds.read().positions), _sorted(pos))


def test_icechunk_byte_ranges_follow_the_usual_rule():
    icechunk = pytest.importorskip("icechunk")
    from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
    from zarr.core.buffer import cpu, default_buffer_prototype

    from zarr_vectors.core.backends.icechunk_backend import tolerant_store

    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    session = repo.writable_session("main")
    store = tolerant_store(session.store)
    assert tolerant_store(store) is store
    body = bytes(range(100))

    async def run():
        import json

        meta = {
            "zarr_format": 3, "node_type": "array", "shape": [100], "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [100]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes"}], "fill_value": 0, "attributes": {},
        }
        await store.set("zarr.json", cpu.Buffer.from_bytes(json.dumps(meta).encode()))
        await store.set("c/0", cpu.Buffer.from_bytes(body))
        proto = default_buffer_prototype()

        async def get(request, key="c/0"):
            got = await store.get(key, proto, request)
            return None if got is None else got.to_bytes()

        assert await get(SuffixByteRequest(4096)) == body
        assert await get(SuffixByteRequest(10)) == body[-10:]
        assert await get(RangeByteRequest(90, 4096)) == body[90:]
        assert await get(RangeByteRequest(5, 9)) == body[5:9]
        assert await get(OffsetByteRequest(40)) == body[40:]
        with pytest.raises(Exception, match="out of bounds"):
            await get(RangeByteRequest(200, 300))

    asyncio.run(run())
    assert type(store.with_read_only(True)) is type(store)
    session.commit("x")
    reader = tolerant_store(repo.readonly_session("main").store)
    assert type(pickle.loads(pickle.dumps(reader))) is type(store)


def test_a_pyramid_over_positions_on_a_bound_that_float32_rounds_out(tmp_path):
    low = -0.1
    assert float(np.float32(low)) < low
    path = tmp_path / "s.zv"
    ds = zv.create(path, schema=zv.Schema(
        ndim=3, bounds=([low] * 3, [-low] * 3), kind="point_cloud",
        position_dtype="float64", layout=zv.Layout(cells=[2, 2, 2])))
    ds.add_points(np.array([[low] * 3, [0.05] * 3]))
    zv.open(path, mode="r+").build_pyramid(factors=[(2.0, 1.0)])
    coarse = zv.open(path).level(1).read()
    np.testing.assert_allclose(np.sort(coarse.positions[:, 0]), [low, 0.05], atol=1e-6)
    assert validate(path, level=5).ok


def test_deriving_the_presence_of_a_link_segment_lists_only_its_own_chunks(tmp_path):
    path = tmp_path / "s.zv"
    ds = zv.create(path, schema=zv.Schema(
        ndim=1, bounds=([0.0], [40.0]), kind="graph", layout=zv.Layout(cells=[4])))
    # Chunk 0 holds a link within itself, chunk 1 one to chunk 2.
    ds.add_graph(np.array([[1.0], [2.0], [15.0], [25.0]]), np.array([[0, 1], [2, 3]]))
    level = get_resolution_level(open_store(path, mode="r+"), 0)
    segments = level.link_segments("links/0")
    assert list(segments) == sorted(segments) and len(segments) == 2
    for segment in segments:
        name = f"links/0/{segment}"
        listed = level.list_chunks(name)
        assert len(listed) == 1
        assert level.derive_nonempty_chunks(name) == listed
