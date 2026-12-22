"""A pyramid refresh rebuilds the pyramid that was there."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.core.store import (
    get_resolution_level,
    list_resolution_levels,
    open_store,
)
from zarr_vectors.exceptions import EditError
from zarr_vectors.types.points import write_points
from zarr_vectors.validate import validate


def _pyramid(path: Path, **build) -> str:
    pts = np.random.default_rng(0).uniform(0.5, 399.5, (4000, 3)).astype(np.float32)
    write_points(
        str(path), pts, chunk_shape=(100.0,) * 3, bin_shape=(25.0,) * 3,
        bounds=([0.0] * 3, [400.0] * 3), vertex_attributes={"v": pts[:, 0]},
    )
    zv.open(str(path), mode="r+").build_pyramid(
        factors=[(2.0, 1.0), (2.0, 1.0)], **build,
    )
    return str(path)


def _levels(path: str) -> list:
    ds = zv.open(path)
    return [(lv, ds.level(lv).vertex_count) for lv in ds.levels]


@pytest.mark.parametrize("storage", ["none", "explicit"])
def test_refresh_keeps_every_level(tmp_path: Path, storage: str) -> None:
    path = _pyramid(tmp_path / "p.zv", cross_level_storage=storage)
    before = _levels(path)
    with zv.open(path, mode="r+").editing(refresh_pyramid="batch") as edit:
        edit.session._mark_edit(0)
    assert _levels(path) == before
    assert validate(path, level=5).ok


def test_refresh_refuses_an_unknown_method_and_removes_nothing(
    tmp_path: Path,
) -> None:
    path = _pyramid(tmp_path / "p.zv")
    level = get_resolution_level(open_store(path, mode="r+"), 2)
    block = level.attrs.to_dict()["zarr_vectors"]
    block.pop("coarsen_request", None)
    block["coarsening_method"] = "something_else"
    level.attrs.update({"zarr_vectors": block})
    with pytest.raises(EditError, match="something_else"):
        with zv.open(path, mode="r+").editing(refresh_pyramid="batch") as edit:
            edit.session._mark_edit(0)
    assert list_resolution_levels(open_store(path)) == [0, 1, 2]
