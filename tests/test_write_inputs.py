"""Writers name the bad argument, and accept a write of nothing."""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.exceptions import ArrayError
from zarr_vectors.types.graphs import read_graph, write_graph
from zarr_vectors.types.lines import write_lines
from zarr_vectors.types.meshes import write_mesh
from zarr_vectors.types.points import read_points, write_points
from zarr_vectors.types.polylines import read_polylines, write_polylines
from zarr_vectors.validate import validate

P = np.arange(15, dtype=np.float32).reshape(5, 3)
CS = (100.0,) * 3
B = ([0.0] * 3, [100.0] * 3)


def _inf():
    out = P.copy()
    out[2, 1] = np.inf
    return out


@pytest.mark.parametrize("call, match", [
    (lambda s: write_graph(s, P, [[0, 1], [0, -1]], chunk_shape=CS), r"edges row 1 is \[0, -1\]"),
    (lambda s: write_graph(s, P, [[0, 5]], chunk_shape=CS), r"in \[0, 5\)"),
    (lambda s: write_graph(s, P, [[0.7, 3.9]], chunk_shape=CS), "edges must have an integer"),
    (lambda s: write_graph(s, P, [[0, 7]], chunk_shape=CS, kind="skeleton"), "edges row 0"),
    (lambda s: write_mesh(s, P, [[0, 1, -1]], chunk_shape=CS), "faces row 0"),
    (lambda s: write_mesh(s, P, [[0.9, 1.9, 2.9]], chunk_shape=CS), "faces must have an integer"),
    (lambda s: write_mesh(s, P, [[0, 1]], chunk_shape=CS), "faces must have shape"),
    (lambda s: write_points(s, P, object_ids=np.arange(5) + 0.5), "object_ids must have an int"),
    (lambda s: write_points(s, P, object_ids=np.arange(5) - 1), "object_ids must not be neg"),
    (lambda s: write_points(s, P, groups={0: [9]}), "names object 9"),
    (lambda s: write_points(s, P, groups={-1: [0]}), "keys must not be negative"),
    (lambda s: write_points(s, P.ravel()), r"positions must have shape \(N, D\)"),
    (lambda s: write_points(s, _inf()), "positions must be finite; row 2"),
    (lambda s: write_lines(s, _inf()[:4].reshape(2, 2, 3), chunk_shape=CS), "finite"),
    (lambda s: write_polylines(s, [P, P[:, :2]], chunk_shape=CS), r"polylines\[1\]"),
    (lambda s: write_polylines(s, [P], chunk_shape=CS, groups={0: [1]}), "names object 1"),
    (lambda s: write_points(s, np.zeros((0, 3))), "needs bounds"),
])
def test_bad_input_is_named_and_nothing_is_created(tmp_path, call, match):
    with pytest.raises(ArrayError, match=match):
        call(tmp_path / "s.zv")
    assert not (tmp_path / "s.zv").exists()


def test_wrong_dimension_for_the_store(tmp_path):
    ds = zv.create(tmp_path / "s.zv", schema=zv.Schema(bounds=B))
    with pytest.raises(ArrayError, match=r"shape \(N, 3\)"):
        ds.add_points(P[:, :2])
    with pytest.raises(ArrayError, match="faces row 0"):
        ds.add_mesh(P, [[0, 1, -1]])


def test_skeleton_root_row_is_still_accepted(tmp_path):
    write_graph(tmp_path / "s.zv", P[:2], [[0, -1], [1, 0]], chunk_shape=CS, kind="skeleton")
    assert read_graph(tmp_path / "s.zv")["edge_count"] == 1


@pytest.mark.parametrize("write, read", [
    (lambda s: write_points(s, np.zeros((0, 3)), bounds=B), read_points),
    (lambda s: write_points(s, np.zeros((0, 3)), bounds=B, chunk_shape=CS), read_points),
    (lambda s: write_points(s, np.zeros((0, 3)), bounds=B, object_ids=np.zeros(0, int)),
     read_points),
    (lambda s: write_graph(s, np.zeros((0, 3)), [], chunk_shape=CS, bounds=B), read_graph),
    (lambda s: write_polylines(s, [], chunk_shape=CS, bounds=B), read_polylines),
    (lambda s: write_polylines(s, [np.zeros((0, 3))], chunk_shape=CS, bounds=B),
     read_polylines),
])
def test_empty_write(tmp_path, write, read):
    path = tmp_path / "s.zv"
    write(path)
    out = read(path)
    assert out.get("vertex_count", out.get("node_count")) == 0
    assert zv.open(path).read().vertex_count == 0
    assert validate(path, level=4).ok


def test_empty_write_into_a_created_store(tmp_path):
    ds = zv.create(tmp_path / "s.zv", schema=zv.Schema(bounds=B))
    ds.add_points(np.zeros((0, 3)))
    assert ds.read().vertex_count == 0


def test_empty_lines_and_mesh(tmp_path):
    write_lines(tmp_path / "l.zv", np.zeros((0, 2, 3)), chunk_shape=CS, bounds=B)
    write_mesh(tmp_path / "m.zv", np.zeros((0, 3)), [], chunk_shape=CS, bounds=B)
    for name in ("l.zv", "m.zv"):
        assert zv.open(tmp_path / name).read().vertex_count == 0
