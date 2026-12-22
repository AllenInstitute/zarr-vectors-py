"""Automatic layouts keep sharding_indexed shards small for linked kinds."""

from __future__ import annotations

import pytest

import zarr_vectors as zv

B = ([0.0] * 3, [3200.0] * 3)


def _shard(kind, **layout):
    schema = zv.Schema(
        kind=kind, bounds=B, expected=zv.SizeHints(n_vertices=1000),
        layout=zv.Layout(cells=32, pack=True, **layout),
    )
    return schema.layout.resolve(schema).shard_shape


@pytest.mark.parametrize("kind", ["mesh", "graph", "skeleton"])
def test_linked_kinds_are_capped(kind):
    assert _shard(kind) == (8, 8, 8)


def test_points_octree_and_explicit_shards_are_not():
    assert _shard("point_cloud") == (32, 32, 32)
    assert _shard("mesh", octree=True) == (32, 32, 32)
    assert _shard("mesh", shard_cells=16) in (16, (16, 16, 16))
