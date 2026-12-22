"""Draco meshes keep vertex order, so links and attributes still line up."""

from __future__ import annotations

import numpy as np
import pytest
import zarr

import zarr_vectors as zv
from zarr_vectors.building import get_resolution_level, open_store
from zarr_vectors.core.arrays import read_chunk_attributes, read_chunk_vertices
from zarr_vectors.exceptions import ArrayError
from zarr_vectors.types.meshes import read_draco_chunk, read_mesh, write_mesh
from zarr_vectors.validate import validate

pytest.importorskip("DracoPy")


def _grid(n=20):
    u, v = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    verts = np.c_[u.ravel() * 5.0 + 1, v.ravel() * 5.0 + 1, (u * v).ravel() % 7 + 1.0]
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, i * n + j + 1, (i + 1) * n + j + 1
            faces += [(a, b, c), (c, b, d)]
    return verts.astype(np.float32), np.array(faces)


def _triangles(vertices, faces):
    """Faces as sorted tuples of the grid cell each corner sits on."""
    corners = np.rint((vertices[:, :2] - 1) / 5).astype(int)
    names = corners[:, 0] * 1000 + corners[:, 1]
    return sorted(tuple(sorted(f)) for f in names[faces].tolist())


@pytest.fixture
def mesh(tmp_path):
    verts, faces = _grid()
    path = tmp_path / "m.zv"
    write_mesh(path, verts, faces, chunk_shape=(50.0,) * 3, encoding="draco",
               vertex_attributes={"x": verts[:, 0].copy()},
               draco_quantization_bits=16)
    return path, verts, faces


def test_round_trip_with_cross_chunk_faces(mesh):
    path, verts, faces = mesh
    for out in (read_mesh(path), zv.open(path).read()):
        v = np.asarray(out["vertices"] if isinstance(out, dict) else out.positions)
        f = np.asarray(out["faces"] if isinstance(out, dict) else out.faces)
        assert len(v) == len(verts)
        assert _triangles(v, f) == _triangles(verts, faces)
    level = get_resolution_level(open_store(path), 0)
    for chunk in level.list_chunk_coords("vertices"):
        positions, _ = read_draco_chunk(level, chunk)
        x = np.concatenate(read_chunk_attributes(level, "x", chunk))
        np.testing.assert_allclose(positions[:, 0], x, atol=0.01)
    assert validate(path, level=5).ok


def test_box_query(mesh):
    path, verts, faces = mesh
    out = read_mesh(path, bbox=(np.zeros(3), np.array([40.0, 40.0, 10.0])))
    inside = (verts[:, 0] <= 40) & (verts[:, 1] <= 40)
    assert out["vertex_count"] == inside.sum()
    assert out["face_count"] == inside[faces].all(axis=1).sum()


def test_row_readers_say_draco(mesh):
    level = get_resolution_level(open_store(mesh[0]), 0)
    with pytest.raises(ArrayError, match="Draco"):
        read_chunk_vertices(level, level.list_chunk_coords("vertices")[0])


def test_unstamped_store_warns(mesh):
    path = mesh[0]
    array = zarr.open_array(str(path / "0" / "vertices"), mode="r+")
    meta = dict(array.attrs)
    assert "preserved" in str(meta)
    for key, value in list(meta.items()):
        if isinstance(value, dict):
            value.pop("vertex_order", None)
    meta.pop("vertex_order", None)
    array.attrs.put(meta)
    with pytest.warns(UserWarning, match="vertex order"):
        read_mesh(path)
