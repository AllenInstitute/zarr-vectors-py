"""A chunk whose cells disagree raises instead of losing a column."""

from __future__ import annotations

import shutil
import warnings

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.exceptions import DamagedDataError
from zarr_vectors.types.lines import write_lines
from zarr_vectors.types.points import write_points
from zarr_vectors.types.polylines import write_polylines

KW = {"chunk_shape": (50.0,) * 3, "bounds": ([0, 0, 0], [100, 100, 100])}


def _points(path):
    pts = (np.random.default_rng(0).random((200, 3)) * 100).astype(np.float32)
    write_points(path, pts, vertex_attributes={"a": np.arange(200.0)},
                 object_ids=np.arange(200) % 5, **KW)


def _lines(path):
    ends = (np.random.default_rng(1).random((50, 2, 3)) * 100).astype(np.float32)
    write_lines(path, ends, vertex_attributes={"a": np.arange(100.0).reshape(50, 2)}, **KW)


def _polylines(path):
    rng = np.random.default_rng(2)
    paths = [(rng.random((9, 3)) * 100).astype(np.float32) for _ in range(20)]
    write_polylines(path, paths, vertex_attributes={"a": [np.arange(9.0)] * 20}, **KW)


SELECTIONS = {
    "whole": {},
    "box": {"bbox": ([0, 0, 0], [99, 99, 99])},
    "by_id": {"objects": [0, 1, 2, 3, 4]},
}


def _shorten(path, array):
    """Drop the last row of one cell of ``array``; return its key."""
    level = get_resolution_level(open_store(path, mode="r+"), 0)
    key = sorted(level.list_chunks(array))[0]
    width = 8 if array != "vertices" else 12
    level.write_bytes(array, key, level.read_bytes(array, key)[:-width])
    return key


@pytest.mark.parametrize("write", [_points, _lines, _polylines])
@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("array", ["vertex_attributes/a", "vertices"])
def test_disagreeing_cells_raise(tmp_path, write, selection, array):
    path = str(tmp_path / "s")
    write(path)
    key = _shorten(path, array)
    with pytest.raises(DamagedDataError, match=rf"level 0: .*chunk {key}"):
        zv.open(path).read(**SELECTIONS[selection], attributes=["a"])


@pytest.mark.parametrize("selection", SELECTIONS)
def test_a_level_that_lost_its_vertices_raises(tmp_path, selection):
    path = tmp_path / "s"
    _points(str(path))
    shutil.rmtree(path / "0" / "vertices")
    with pytest.raises(DamagedDataError, match="level 0: .*no vertices array"):
        zv.open(str(path)).read(**SELECTIONS[selection])


def test_a_cell_claiming_many_items_is_refused_before_decoding(tmp_path):
    path = tmp_path / "s"
    pts = np.full((10, 3), 5.0, dtype=np.float32)
    write_points(str(path), pts, compressor=None, **KW)
    [cell] = [f for f in (path / "0" / "vertices" / "c").rglob("*") if f.is_file()]
    # A million items, not the four billion 0xff would claim.
    cell.write_bytes((1_000_000).to_bytes(4, "little") + cell.read_bytes()[4:])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(DamagedDataError, match="not one vlen item"):
            zv.open(str(path)).read()
