"""Row-level edit behaviour: attributes, ids, removal and refusals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.core.arrays import (
    read_all_groupings,
    read_links,
    read_object_attributes,
)
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.exceptions import EditError
from zarr_vectors.ops import EditSession
from zarr_vectors.types.meshes import read_mesh, write_mesh
from zarr_vectors.types.points import read_points, write_points
from zarr_vectors.types.polylines import read_polylines, write_polylines
from zarr_vectors.validate import validate

BOUNDS = ([0.0, 0.0, 0.0], [40.0, 40.0, 40.0])


def _lines(path: Path) -> str:
    lines = [
        np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [12, 3, 3]], np.float32) + [0, 12 * i, 0]
        for i in range(3)
    ]
    write_polylines(
        str(path), lines, chunk_shape=(10.0,) * 3, bounds=BOUNDS,
        vertex_attributes={"v": [np.arange(4, dtype=np.float32) + 10 * i for i in range(3)]},
    )
    return str(path)


def _line(path: str, oid: int) -> np.ndarray:
    return np.concatenate(read_polylines(path, object_ids=[oid])["polylines"][0])


def test_remove_vertex_keeps_neighbours_values(tmp_path: Path) -> None:
    path = _lines(tmp_path / "a.zv")
    with zv.open(path, mode="r+").editing() as edit:
        edit.remove_vertex(object=0, index=1)
    session = EditSession(open_store(path, mode="r+"))
    values = []
    for oid, n in ((0, 3), (1, 4), (2, 4)):
        refs = [session.vertex_ref(level=0, object_id=oid, vertex_index=i) for i in range(n)]
        values.append([
            float(session._builder(0, r.chunk).attr_groups["v"][r.fragment][r.local])
            for r in refs
        ])
    assert values == [[0, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]]
    assert validate(path, level=5).ok


def test_editing_is_in_place_by_default(tmp_path: Path) -> None:
    path = _lines(tmp_path / "a.zv")
    with zv.open(path, mode="r+").editing() as edit:
        edit.move_vertex(object=1, index=0, to=[5, 5, 5])
    assert edit.renamed() == {}
    assert read_polylines(path)["polyline_count"] == 3
    np.testing.assert_array_equal(_line(path, 1)[0], [5, 5, 5])


def test_copy_on_write_keeps_the_original(tmp_path: Path) -> None:
    path = _lines(tmp_path / "a.zv")
    before = _line(path, 1)
    with zv.open(path, mode="r+").editing(in_place=False) as edit:
        edit.move_vertex(object=1, index=0, to=[5, 5, 5])
        edit.move_vertex(object=1, index=1, to=[6, 6, 6])
    new = edit.new_id_of(1)
    assert edit.renamed() == {1: new} and new != 1
    np.testing.assert_array_equal(_line(path, 1), before)
    np.testing.assert_array_equal(_line(path, new)[:2], [[5, 5, 5], [6, 6, 6]])


@pytest.mark.parametrize("in_place", [True, False])
def test_remove_object_leaves_no_trace(tmp_path: Path, in_place: bool) -> None:
    path = _lines(tmp_path / "a.zv")
    ds = zv.open(path, mode="r+")
    ds.build_pyramid(factors=[(2.0, 1.0)])
    with ds.editing(in_place=in_place) as edit:
        edit.remove_object(1)
    for level in (0, 1):
        result = read_polylines(path, level=level)
        assert result["polyline_count"] == 2, level
        box = (np.array([0.0, 12.0, 0.0]), np.array([20.0, 16.0, 10.0]))
        assert read_polylines(path, level=level, bbox=box)["polyline_count"] == 0
    assert zv.open(path).level(0).vertex_count == 8
    assert validate(path, level=5).ok


def _binned(path: Path) -> tuple[str, np.ndarray]:
    pts = np.random.default_rng(0).uniform(0.5, 19.5, (60, 3)).astype(np.float32)
    write_points(
        str(path), pts, chunk_shape=(10.0,) * 3, bin_shape=(5.0,) * 3,
        bounds=BOUNDS, vertex_attributes={"v": pts[:, 0].copy()},
    )
    return str(path), pts


def test_binned_points_stay_in_their_bins(tmp_path: Path) -> None:
    path, pts = _binned(tmp_path / "p.zv")
    root = open_store(path, mode="r+")
    with EditSession(root, atomic=False) as ed:
        ed.edit_vertex(
            ed.vertex_at(level=0, pos=pts[0]), new_pos=[31, 31, 31],
            new_attrs={"v": 31.0},
        )
        ed.edit_vertex(
            ed.vertex_at(level=0, pos=pts[1]), new_pos=[1, 1, 1],
            new_attrs={"v": 1.0},
        )
        ed.remove_vertex(ed.vertex_at(level=0, pos=pts[2]))
        ed.add_vertex(level=0, pos=[38, 1, 1], attrs={"v": 38.0})
    result = read_points(path, attribute_names=["v"])
    assert result["vertex_count"] == 60
    np.testing.assert_array_equal(result["vertex_attributes"]["v"], result["positions"][:, 0])
    for target in ([31, 31, 31], [1, 1, 1], [38, 1, 1]):
        box = (np.array(target) - 0.1, np.array(target) + 0.1)
        assert read_points(path, bbox=box)["vertex_count"] == 1, target
    assert validate(path, level=5).ok


@pytest.mark.parametrize("call", [
    lambda e: e.edit_vertex(e.vertex_ref(level=0, object_id=0, vertex_index=0),
                            new_pos=[51.0, 1, 1]),
    lambda e: e.add_vertex(level=0, pos=[-1.0, 1, 1]),
    lambda e: e.add_vertex(level=0, pos=[1.0, 1, 1], attrs={"nope": 1}),
    lambda e: e.vertex_ref(level=0, object_id=0, vertex_index=-1),
])
def test_bad_edits_are_refused_and_write_nothing(tmp_path: Path, call) -> None:
    path = _lines(tmp_path / "a.zv")
    before = read_polylines(path)["vertex_count"]
    with pytest.raises(EditError):
        with EditSession(open_store(path, mode="r+"), atomic=False) as ed:
            call(ed)
    assert read_polylines(path)["vertex_count"] == before
    assert validate(path, level=5).ok


def test_session_stays_usable_after_flush(tmp_path: Path) -> None:
    path = _lines(tmp_path / "a.zv")
    with zv.open(path, mode="r+").editing() as edit:
        edit.move_vertex(object=0, index=0, to=[5, 5, 5])
        edit.flush()
        edit.move_vertex(object=0, index=1, to=[6, 6, 6])
    np.testing.assert_array_equal(_line(path, 0)[:2], [[5, 5, 5], [6, 6, 6]])


def test_mesh_faces_follow_their_vertices(tmp_path: Path) -> None:
    path = str(tmp_path / "m.zv")
    n = 6
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    vertices = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], axis=1) * 4.0 + 1.0
    faces = np.array([
        f for i in range(n - 1) for j in range(n - 1)
        for a in [i * n + j]
        for f in ((a, a + n, a + 1), (a + 1, a + n, a + n + 1))
    ])
    write_mesh(
        path, vertices.astype(np.float32), faces,
        chunk_shape=(10.0,) * 3, bounds=BOUNDS,
    )

    def triangles() -> list:
        mesh = read_mesh(path)
        return sorted(
            tuple(sorted(tuple(mesh["vertices"][v]) for v in face))
            for face in mesh["faces"]
        )

    moved, removed, target = vertices[7], vertices[14], np.array([35.0, 35.0, 5.0])
    want = []
    for face in faces:
        points = [vertices[v] for v in face]
        if any((p == removed).all() for p in points):
            continue
        points = [target if (p == moved).all() else p for p in points]
        want.append(tuple(sorted(tuple(np.float32(p)) for p in points)))

    with EditSession(open_store(path, mode="r+"), atomic=False) as ed:
        ed.edit_vertex(ed.vertex_at(level=0, pos=moved), new_pos=target)
        ed.remove_vertex(ed.vertex_at(level=0, pos=removed))
    assert triangles() == sorted(want)
    assert validate(path, level=5).ok


def test_copy_takes_the_originals_place_in_its_groups(tmp_path: Path) -> None:
    path = str(tmp_path / "g.zv")
    lines = [np.array([[1, 1 + 12 * i, 1], [2, 2 + 12 * i, 2]], np.float32) for i in range(2)]
    write_polylines(
        path, lines, chunk_shape=(10.0,) * 3, bounds=BOUNDS,
        groups={0: [0, 1]}, object_attributes={"len": np.array([5.0, 7.0])},
    )
    with zv.open(path, mode="r+").editing(in_place=False) as edit:
        edit.move_vertex(object=0, index=0, to=[5, 5, 5])
    new = edit.new_id_of(0)
    level = get_resolution_level(open_store(path), 0)
    assert read_all_groupings(level) == [[new, 1]]
    assert read_object_attributes(level, "len")[new] == 5.0


def test_an_added_line_is_linked_across_chunks(tmp_path: Path) -> None:
    path = _lines(tmp_path / "a.zv")
    level = get_resolution_level(open_store(path), 0)
    before = len(read_links(level))
    with EditSession(open_store(path, mode="r+"), atomic=False) as ed:
        ref = ed.add_object(
            level=0, vertices=np.array([[5, 5, 5], [15, 5, 5], [25, 5, 5]], np.float32),
        )
    level = get_resolution_level(open_store(path), 0)
    assert len(read_links(level)) == before + 2
    np.testing.assert_array_equal(_line(path, ref.object_id)[:, 0], [5, 15, 25])
    assert validate(path, level=5).ok
