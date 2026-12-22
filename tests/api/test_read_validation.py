"""Queries that cannot mean what was typed raise instead of answering."""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.exceptions import ZVError


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("v") / "s")
    created = zv.create(path, schema=zv.Schema(
        bounds=([0] * 3, [100] * 3), kind="polyline", layout=zv.Layout(cells=2),
    ))
    rng = np.random.default_rng(0)
    created.add_polylines(
        [rng.random((5, 3)) * 100 for _ in range(4)],
        attributes={"a": [np.arange(5.0)] * 4},
    )
    return zv.open(path)


@pytest.mark.parametrize(("selection", "message"), [
    ({"bbox": ([5, 5, 5], [1, 9, 9])}, "reversed"),
    ({"bbox": ([0, 0], [1, 1])}, "3 coordinates"),
    ({"near": ([0, 0, 0], -1)}, "radius"),
    ({"limit": -1}, "limit"),
    ({"objects": [4]}, r"no object id \[4\]"),
    ({"objects": [-1]}, r"no object id \[-1\]"),
    ({"attributes": ["nope"]}, r"\['nope'\].*\['a'\]"),
    ({"attributes": "nope"}, "nope"),
])
def test_bad_query_raises(ds, selection, message):
    with pytest.raises(ZVError, match=message):
        ds.read(**selection)
    with pytest.raises(ZVError, match=message):
        ds.level(0).read(**selection)


def test_disjoint_boxes_read_empty(ds):
    query = ds.select(bbox=([0] * 3, [1] * 3)).select(bbox=([5] * 3, [9] * 3))
    assert query.read().vertex_count == 0


def test_an_id_dropped_by_sparsity_reads_empty(tmp_path):
    path = str(tmp_path / "s")
    created = zv.create(path, schema=zv.Schema(bounds=([0] * 3, [100] * 3), kind="polyline"))
    rng = np.random.default_rng(1)
    created.add_polylines([rng.random((5, 3)) * 100 for _ in range(20)])
    zv.open(path, mode="r+").build_pyramid(factors=[(1, 4)])
    level = zv.open(path).level(1)
    dropped = sorted(set(range(20)) - set(level.objects.ids().tolist()))
    assert dropped
    assert level.read(objects=dropped[:1]).vertex_count == 0


def test_near_returns_whole_lines(ds):
    whole = ds.read(objects=[2]).positions
    got = ds.read(near=(whole[0].tolist(), 0.5))
    assert any(np.array_equal(part, whole) for part in got.polylines)
