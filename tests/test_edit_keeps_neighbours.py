"""Editing one vertex must leave every other vertex and attribute alone.

The other edit tests use objects with one vertex per fragment, where
replacing the whole fragment and replacing the vertex look the same.
These use several vertices per fragment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.types.graphs import write_graph
from zarr_vectors.types.polylines import write_polylines

LINE = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=np.float32)
OTHER = np.array([[5, 5, 5], [6, 6, 6]], dtype=np.float32)
SAME_CHUNK = [2.0, 3.0, 2.0]
NEXT_CHUNK = [15.0, 2.0, 2.0]


@pytest.fixture
def path(tmp_path: Path) -> str:
    out = str(tmp_path / "lines.zv")
    write_polylines(
        out, [LINE, OTHER],
        chunk_shape=(10.0,) * 3, bounds=([0.0] * 3, [40.0] * 3),
        vertex_attributes={
            "w": [np.array([1, 2, 3], "f4"), np.array([4, 5], "f4")],
        },
    )
    return out


def _points(ds: zv.Dataset, object_id: int) -> np.ndarray:
    lines = ds[0].objects[object_id].polylines
    return np.concatenate(lines) if len(lines) else np.zeros((0, 3), "f4")


@pytest.mark.parametrize("to", [SAME_CHUNK, NEXT_CHUNK], ids=["same", "next"])
@pytest.mark.parametrize("in_place", [False, True], ids=["copy", "in_place"])
def test_move_keeps_the_other_vertices(path, in_place, to) -> None:
    with zv.EditPlan(zv.open(path, mode="r+"), in_place=in_place) as edit:
        edit.move_vertex(object=0, index=1, to=to)
    want = LINE.copy()
    want[1] = to
    got = _points(zv.open(path, mode="r"), edit.new_id_of(0))
    np.testing.assert_array_equal(got, want)


def test_remove_vertex_keeps_the_other_vertices(path) -> None:
    with zv.EditPlan(zv.open(path, mode="r+")) as edit:
        edit.remove_vertex(object=0, index=1)
    got = _points(zv.open(path, mode="r"), edit.new_id_of(0))
    np.testing.assert_array_equal(got, LINE[[0, 2]])


@pytest.mark.parametrize("to", [SAME_CHUNK, NEXT_CHUNK], ids=["same", "next"])
def test_move_keeps_attributes_of_other_objects(path, to) -> None:
    with zv.EditPlan(zv.open(path, mode="r+")) as edit:
        edit.move_vertex(object=0, index=1, to=to)
    other = zv.open(path, mode="r")[0].objects[1]
    assert "w" in other.attributes
    np.testing.assert_array_equal(other.attributes["w"], [4, 5])


def test_add_vertex_keeps_attributes(path) -> None:
    ds = zv.open(path, mode="r+")
    with zv.EditPlan(ds) as edit:
        edit.session.add_vertex(level=0, pos=[7, 7, 7], attrs={"w": 9.0})
    other = zv.open(path, mode="r")[0].objects[1]
    np.testing.assert_array_equal(other.attributes["w"], [4, 5])


def test_move_keeps_edges_of_other_objects(tmp_path) -> None:
    path = str(tmp_path / "graph.zv")
    write_graph(
        path, np.concatenate([LINE, LINE + 4]),
        np.array([[0, 1], [1, 2], [3, 4], [4, 5]]),
        object_ids=np.array([0, 0, 0, 1, 1, 1]),
        chunk_shape=(10.0,) * 3, bounds=([0.0] * 3, [40.0] * 3),
    )
    with zv.EditPlan(zv.open(path, mode="r+"), in_place=True) as edit:
        edit.move_vertex(object=0, index=1, to=NEXT_CHUNK)
    other = zv.open(path, mode="r")[0].objects[1]
    np.testing.assert_array_equal(other.edges, [[0, 1], [1, 2]])


def test_editing_passes_in_place_on(path) -> None:
    with zv.open(path, mode="r+").editing(in_place=True) as edit:
        edit.remove_object(0)
    assert zv.open(path, mode="r")[0].objects.ids().tolist() == [1]
