"""What a read asks the store for."""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.types.points import write_points
from zarr_vectors.types.polylines import write_polylines

from _counting import CountingStore

BOX = ([1.0, 1.0, 1.0], [20.0, 20.0, 20.0])


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """64 cells each of points (with object ids) and streamlines."""
    root = tmp_path_factory.mktemp("requests")
    rng = np.random.default_rng(0)
    pts = (rng.random((6400, 3)) * 100).astype(np.float32)
    write_points(
        str(root / "points"), pts, chunk_shape=(25.0,) * 3,
        bounds=([0, 0, 0], [100, 100, 100]),
        vertex_attributes={"a": rng.random(6400)}, object_ids=np.arange(6400) // 4,
    )
    walks = [
        np.clip(s + np.cumsum(rng.normal(0, 3, (50, 3)), axis=0), 0, 99).astype(np.float32)
        for s in rng.random((200, 3)) * 100
    ]
    write_polylines(
        str(root / "lines"), walks, chunk_shape=(25.0,) * 3,
        bounds=([0, 0, 0], [100, 100, 100]),
    )
    return root


def _read(path, **kw):
    store = CountingStore.open(path)
    dataset = zv.open(store)
    store.clear()
    result = dataset.read(**kw)
    return store, result


@pytest.mark.parametrize(("kind", "most"), [("points", 8), ("lines", 60)])
def test_limit_reads_only_the_first_cells(stores, kind, most):
    store, result = _read(stores / kind, limit=10)
    assert result.vertex_count == 10
    total, _ = _read(stores / kind)
    assert len(store.data_gets()) <= most
    assert len(store.data_gets()) < len(total.data_gets()) / 2


@pytest.mark.parametrize("kw", [{"bbox": BOX}, {}], ids=["box", "whole"])
def test_point_reads_leave_the_object_manifests_alone(stores, kw):
    store, result = _read(stores / "points", **kw)
    assert result.vertex_count
    assert store.data_gets("object_index") == []


def test_one_cell_box_request_count(stores):
    store, _ = _read(stores / "points", bbox=BOX)
    # vertices, vertex_fragments and the attribute of one cell
    assert len(store.data_gets()) == 3


def test_a_read_only_handle_keeps_metadata_and_shard_indexes(tmp_path):
    pts = (np.random.default_rng(1).random((4000, 3)) * 100).astype(np.float32)
    write_points(
        str(tmp_path / "s"), pts, chunk_shape=(12.5,) * 3,
        bounds=([0, 0, 0], [100, 100, 100]), compressor="zstd", shard_shape=4,
    )
    store = CountingStore.open(tmp_path / "s")
    dataset = zv.open(store)
    first = dataset.read(bbox=BOX)
    cold = len(store.log)
    store.clear()
    again = dataset.read(bbox=BOX)
    np.testing.assert_array_equal(again.positions, first.positions)
    # Only the cells' own ranges are read again.
    assert [k for k, _ in store.log if k.endswith("zarr.json")] == []
    assert len(store.log) < cold / 2
    store.clear()
    dataset.refresh()
    dataset.read(bbox=BOX)
    assert len(store.log) >= cold - 1


def test_refresh_shows_what_another_writer_added(tmp_path):
    kw = {"chunk_shape": (25.0,) * 3, "bounds": ([0, 0, 0], [100, 100, 100])}
    path = str(tmp_path / "s")
    write_points(path, np.full((10, 3), 5.0, dtype=np.float32), **kw)
    reader = zv.open(path)
    assert reader.read().vertex_count == 10
    write_points(path, np.full((30, 3), 80.0, dtype=np.float32), **kw)
    reader.refresh()
    assert reader.read().vertex_count == zv.open(path).read().vertex_count


def test_a_writable_handle_keeps_nothing(tmp_path):
    path = str(tmp_path / "s")
    write_points(path, np.full((10, 3), 5.0, dtype=np.float32), chunk_shape=(25.0,) * 3)
    dataset = zv.open(path, mode="r+")
    dataset.read()
    assert not dataset._cache.nodes and not dataset._cache.listings


@pytest.mark.parametrize("kind", ["mesh", "graph"])
def test_link_arrays_are_opened_together(tmp_path, kind):
    rng = np.random.default_rng(2)
    pts = (rng.random((600, 3)) * 100).astype(np.float32)
    ds = zv.create(str(tmp_path / "s"), schema=zv.Schema(
        bounds=([0, 0, 0], [100] * 3), kind=kind, layout=zv.Layout(cells=4),
    ))
    if kind == "mesh":
        ds.add_mesh(pts, rng.integers(0, 600, (900, 3)))
    else:
        ds.add_graph(pts, rng.integers(0, 600, (900, 2)))
    store = CountingStore.open(tmp_path / "s")
    dataset = zv.open(store)
    store.clear()
    dataset.read(bbox=BOX)
    metadata = [k for k, _ in store.log if k.endswith("zarr.json") and "/links/0/" in k]
    assert len(metadata) == len(set(metadata))


def test_reads_without_links_open_no_link_arrays(stores):
    store, _ = _read(stores / "lines", bbox=BOX)
    assert not [k for k, _ in store.log if "/links/" in k]


def test_requests_in_flight_are_bounded(stores, monkeypatch):
    monkeypatch.setenv("ZARR_VECTORS_CONCURRENCY", "4")
    store, result = _read(stores / "points")
    assert result.vertex_count == 6400
    assert 1 < store.stats["peak"] <= 4
