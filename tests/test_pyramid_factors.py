"""Pyramid factors below 1 or not finite are refused before anything is written."""

from __future__ import annotations

import numpy as np
import pytest

from zarr_vectors.core.store import list_resolution_levels, open_store
from zarr_vectors.multiresolution.coarsen import build_pyramid, coarsen_level
from zarr_vectors.types.points import write_points


def _store(path: str) -> str:
    rng = np.random.default_rng(0)
    write_points(
        path, rng.uniform(0, 100, (200, 3)).astype(np.float32),
        chunk_shape=(50.0,) * 3,
    )
    return path


@pytest.mark.parametrize("factor", [0.5, 0.0, -2.0, float("nan"), float("inf")])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_factor_below_one_or_not_finite_is_refused(tmp_path, factor, axis):
    path = _store(str(tmp_path / "s.zv"))
    pair = [2.0, 1.0]
    pair[axis] = factor
    with pytest.raises(ValueError, match="finite number >= 1"):
        build_pyramid(path, factors=[(2.0, 1.0), tuple(pair)])
    with pytest.raises(ValueError, match="finite number >= 1"):
        coarsen_level(
            path, 0, 1, **{("coarsen_factor", "sparsity_factor")[axis]: factor},
        )
    assert list_resolution_levels(open_store(path)) == [0]
