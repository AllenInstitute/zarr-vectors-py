"""write_parametric_objects appends to what the store already holds."""

from __future__ import annotations

import numpy as np
import pytest

from zarr_vectors.building import open_store
from zarr_vectors.core.store import get_parametric_group
from zarr_vectors.exceptions import ArrayError
from zarr_vectors.types.parametric import read_parametric_objects, write_parametric_objects


def _plane(name):
    return {"type": "plane", "coefficients": [1, 0, 0, 0], "name": name}


def test_second_write_appends(tmp_path):
    path = str(tmp_path / "s.zv")
    write_parametric_objects(
        path, [_plane("a"), _plane("b")], create_new_store=True,
        object_attributes={"w": np.array([1.0, 2.0])},
        groups={0: [1]}, group_attributes={"g": np.array([5])},
    )
    write_parametric_objects(
        path, [{"type": np.int64(2), "coefficients": [1, 2, 3, 4], "name": "c"}],
        object_attributes={"w": np.array([3.0])},
        groups={0: [0], 1: [0]}, group_attributes={"g": np.array([6])},
    )
    assert [o["name"] for o in read_parametric_objects(path)] == ["a", "b", "c"]
    assert read_parametric_objects(path)[2]["coefficients"] == [1.0, 2.0, 3.0, 4.0]
    para = get_parametric_group(open_store(path))
    np.testing.assert_array_equal(para.read_array("object_attributes/w"), [1, 2, 3])
    np.testing.assert_array_equal(para.read_array("group_attributes/g"), [5, 6])
    members = [np.frombuffer(b, np.int64).tolist() for b in para.read_vlen_array("groups")]
    assert members == [[1, 2], [2]]


def test_mismatch_writes_nothing(tmp_path):
    path = str(tmp_path / "s.zv")
    write_parametric_objects(
        path, [_plane("a")], create_new_store=True,
        object_attributes={"w": np.array([1.0])},
    )
    with pytest.raises(ArrayError, match="object attributes"):
        write_parametric_objects(path, [_plane("b")])
    assert [o["name"] for o in read_parametric_objects(path)] == ["a"]
