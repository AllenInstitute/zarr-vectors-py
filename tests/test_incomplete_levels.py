"""A level whose write never finished is refused, not read as finished."""

from __future__ import annotations

import pytest

from zarr_vectors.core.store import (
    check_complete,
    clear_incomplete,
    create_store,
    get_resolution_level,
    mark_incomplete,
)
from zarr_vectors.exceptions import StoreError


def test_marked_level_is_refused_until_cleared(tmp_path):
    root = create_store(tmp_path / "s.zv")
    level = get_resolution_level(root, 0)
    mark_incomplete(level, "write_points")
    with pytest.raises(StoreError, match="write_points did not finish"):
        get_resolution_level(root, 0)
    held = get_resolution_level(root, 0, allow_incomplete=True)
    clear_incomplete(held)
    check_complete(get_resolution_level(root, 0))
