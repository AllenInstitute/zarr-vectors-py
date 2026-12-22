"""Writing after consolidation gives what writing without it gives."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import zarr

import zarr_vectors as zv
from zarr_vectors.building import (
    consolidate,
    create_store,
    get_resolution_level,
    write_chunk_vertices,
)
from zarr_vectors.types.polylines import write_polylines

LINES = [
    np.linspace(1, 99, 30).reshape(-1, 1).repeat(3, axis=1).astype(np.float32) * f
    for f in (1.0, 0.9, 0.8, 0.7)
]


def _consolidated(path) -> bool:
    return zarr.open_group(str(path), mode="r").metadata.consolidated_metadata is not None


def _cells(path, maybe):
    root = create_store(path, bounds=([0.0] * 3, [128.0] * 3), chunk_shape=(32.0,) * 3)
    write_chunk_vertices(get_resolution_level(root, 0), (0, 0, 0), [LINES[0][:3]])
    maybe(path)
    for cell in [(1, 1, 1), (2, 2, 2)]:
        ds = zv.open(path, mode="r+")
        write_chunk_vertices(
            get_resolution_level(ds.store, 0), cell, [LINES[0][:3]])
    return zv.open(path).store["0"].list_chunks("vertices")


def _pipeline(path, maybe):
    ds = zv.create(path, schema=zv.Schema(
        bounds=((0.0,) * 3, (100.0,) * 3), kind="polyline",
        layout=zv.Layout(cells=4)))
    maybe(path)
    ds = zv.open(path, mode="r+")
    ds.add_polylines(LINES)
    maybe(path)
    ds = zv.open(path, mode="r+")
    ds.build_pyramid(factors=[(2.0, 1.0)])
    maybe(path)
    with zv.open(path, mode="r+").editing() as edit:
        edit.move_vertex(object=0, index=0, to=(2.0, 2.0, 2.0))
    ds = zv.open(path)
    out = [(level, ds.level(level).vertex_count,
            ds.level(level).read().vertex_count) for level in ds.levels]
    return out, ds.validate(level=4).ok


def _rewrite(path, maybe):
    write_polylines(path, LINES, chunk_shape=(25.0,) * 3)
    maybe(path)
    write_polylines(path, LINES[:2], chunk_shape=(25.0,) * 3, overwrite=True)
    maybe(path)
    out = zv.open(path).read()
    return out.vertex_count


@pytest.mark.parametrize("run", [_cells, _pipeline, _rewrite])
def test_consolidated_store_matches_control(tmp_path, run):
    control = run(tmp_path / "control.zv", lambda p: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert run(tmp_path / "consolidated.zv", consolidate) == control


def test_write_removes_and_read_keeps_the_block(tmp_path):
    path = tmp_path / "s.zv"
    write_polylines(path, LINES, chunk_shape=(25.0,) * 3)
    consolidate(path)
    zv.open(path).read()
    assert _consolidated(path)
    handle = zv.open(path, mode="r+")
    handle.store.attrs.update({"note": 1})
    assert not _consolidated(path)
    consolidate(handle.store)
    assert _consolidated(path)
    handle.store.attrs.update({"note": 2})
    assert not _consolidated(path)
