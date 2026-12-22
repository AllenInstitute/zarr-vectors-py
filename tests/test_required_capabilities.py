"""A store requiring a feature this build lacks is neither read nor written."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
import zarr

import zarr_vectors as zv
from zarr_vectors.building import open_store
from zarr_vectors.core.aio import open_store_async
from zarr_vectors.exceptions import UnsupportedFormatVersionError
from zarr_vectors.types.points import read_points, write_points
from zarr_vectors.validate import validate


def test_unknown_required_capability_is_refused_everywhere(tmp_path):
    path = tmp_path / "s.zv"
    pts = np.ones((3, 3), dtype=np.float32)
    write_points(path, pts, chunk_shape=(10.0,) * 3)
    root = zarr.open_group(str(path), mode="r+")
    block = dict(root.attrs["zarr_vectors"])
    block["required_capabilities"] = ["vertices_are_delta_encoded"]
    root.attrs["zarr_vectors"] = block

    calls = [
        lambda: read_points(path),
        lambda: zv.open(path),
        lambda: zv.open(path, mode="r+"),
        lambda: open_store(path, mode="r+"),
        lambda: write_points(path, pts, chunk_shape=(10.0,) * 3),
    ]
    for call in calls:
        with pytest.raises(UnsupportedFormatVersionError, match="vertices_are_delta_encoded"):
            call()
    with pytest.raises(UnsupportedFormatVersionError):
        asyncio.run(open_store_async(path))
    assert not validate(path).ok
