"""Attribute dtypes survive a round trip, absent rows included (issue #49).

What a lossless TRX round trip needs: float16 positions and integer
attributes as written, boolean object and group attributes read back as
booleans, and group attributes that can mark a group as having no value.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.building import (
    read_group_attribute_present_mask,
    read_groupings_attributes,
    read_object_attribute_present_mask,
    read_object_attributes,
    write_groupings_attributes,
    write_object_attributes,
    write_polylines,
)
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.exceptions import ArrayError

INT_AND_FLOAT = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
                 "uint64", "float16", "float32", "float64"]


def _lines(n=6, k=5, dtype="float32"):
    rng = np.random.default_rng(0)
    return [(rng.random((k, 3)) * 50).astype(dtype) for _ in range(n)]


def _level(path):
    return get_resolution_level(open_store(path, mode="r+"), 0)


@pytest.mark.parametrize("positions", ["float16", "float32", "float64"])
def test_positions_and_attributes_keep_their_dtypes(tmp_path, positions):
    lines = _lines(dtype=positions)
    vertex = {dt: [np.arange(5).astype(dt) for _ in lines] for dt in INT_AND_FLOAT}
    vertex["bit"] = [np.array([True, False, True, True, False]) for _ in lines]
    objects = {dt: np.arange(6).astype(dt) for dt in INT_AND_FLOAT}
    path = tmp_path / "s.zarrvectors"
    write_polylines(path, lines, chunk_shape=(25.0, 25.0, 25.0), dtype=positions,
                    vertex_attributes=vertex, object_attributes=objects)
    ds = zv.open(path)
    for level in (1, 2, 3, 4):
        assert not ds.validate(level=level).errors
    result = ds.level(0).read(attributes="all")
    assert result.positions.dtype == np.dtype(positions)
    for name, parts in vertex.items():
        assert result.attributes[name].dtype == parts[0].dtype
    lg = _level(path)
    for name, column in objects.items():
        got = read_object_attributes(lg, name)
        assert got.dtype == column.dtype
        np.testing.assert_array_equal(got, column)


def test_boolean_object_attribute(tmp_path):
    path = tmp_path / "s.zarrvectors"
    flags = np.array([True, False, True, True, False, True])
    write_polylines(path, _lines(), chunk_shape=(25.0,) * 3,
                    object_attributes={"flag": flags})
    lg = _level(path)
    got = read_object_attributes(lg, "flag")
    assert got.dtype == np.bool_
    np.testing.assert_array_equal(got, flags)
    assert read_object_attribute_present_mask(lg, "flag") is None

    write_object_attributes(lg, "flag", flags, present_mask=[1, 1, 0, 1, 1, 1])
    mask = read_object_attribute_present_mask(lg, "flag")
    np.testing.assert_array_equal(mask, [1, 1, 0, 1, 1, 1])
    # An absent row reads False; the mask, not the value, says it is absent.
    assert not read_object_attributes(lg, "flag")[2]

    write_object_attributes(lg, "flag", np.array([True]), mode="append")
    np.testing.assert_array_equal(read_object_attributes(lg, "flag")[-1:], [True])
    meta = json.loads((path / "0" / "object_attributes" / "flag" / "zarr.json").read_text())
    assert meta["data_type"] == "int8" and meta["fill_value"] == -1
    assert meta["attributes"]["zarr_vectors"]["original_dtype"] == "bool"


@pytest.mark.parametrize("fill", [0, 1, False, True])
def test_boolean_sentinel_must_not_be_a_value(tmp_path, fill):
    path = tmp_path / "s.zarrvectors"
    write_polylines(path, _lines(), chunk_shape=(25.0,) * 3)
    with pytest.raises(ArrayError, match="cannot mark absent"):
        write_object_attributes(_level(path), "b", np.ones(6, bool), fill_value=fill)


def test_group_attribute_present_mask(tmp_path):
    path = tmp_path / "s.zarrvectors"
    write_polylines(
        path, _lines(), chunk_shape=(25.0,) * 3,
        groups={0: [0, 1], 1: [2], 2: [3, 4, 5]},
        group_attributes={
            "plain": np.array([0, 2, 3], "i2"),
            "w": np.ma.masked_array(np.array([1.5, 2.5, 3.5], "f4"), mask=[False, True, False]),
            "b": np.ma.masked_array([True, False, True], mask=[False, False, True]),
        },
    )
    lg = _level(path)
    # Written without a mask: every row present, even a value equal to
    # the array's fill value.
    assert read_group_attribute_present_mask(lg, "plain") is None
    np.testing.assert_array_equal(read_groupings_attributes(lg, "plain"), [0, 2, 3])
    np.testing.assert_array_equal(read_group_attribute_present_mask(lg, "w"), [1, 0, 1])
    assert np.isnan(read_groupings_attributes(lg, "w")[1])
    np.testing.assert_array_equal(read_group_attribute_present_mask(lg, "b"), [1, 1, 0])
    np.testing.assert_array_equal(read_groupings_attributes(lg, "b"), [True, False, False])

    write_groupings_attributes(lg, "i", np.array([7, 8, 9], "u2"), present_mask=[0, 1, 1])
    np.testing.assert_array_equal(read_groupings_attributes(lg, "i"), [65535, 8, 9])
    with pytest.raises(ArrayError, match="present_mask length"):
        write_groupings_attributes(lg, "i", np.array([7, 8, 9], "u2"), present_mask=[1, 1])


def test_group_attribute_without_mask_is_unchanged(tmp_path):
    """No mask, no boolean: the array is written exactly as before."""
    path = tmp_path / "s.zarrvectors"
    write_polylines(path, _lines(), chunk_shape=(25.0,) * 3, groups={0: [0]},
                    group_attributes={"x": np.array([3.0], "f4")})
    meta = json.loads((path / "0" / "group_attributes" / "x" / "zarr.json").read_text())
    assert "fill_sentinel_meaning" not in meta["attributes"]["zarr_vectors"]
    assert "original_dtype" not in meta["attributes"]["zarr_vectors"]
