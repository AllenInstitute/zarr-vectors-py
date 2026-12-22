"""On a level with deferred presence, a shard has one writer.

Writing a cell of a sharded array rewrites its shard, so two workers sharing a
shard lose cells with no error.  Such writes are refused outside
``shard_transaction`` unless the level was declared ``whole_shards``, and
``Grid.partition`` deals out whole shards.
"""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors import building as zb
from zarr_vectors.exceptions import StoreError

BOUNDS = ([-100.0] * 3, [300.0] * 3)
CHUNK = (50.0,) * 3
CELL = (0, 0, 0)


def _level(path, *, shard_shape=4, **defer):
    root = zb.create_store(str(path), bounds=BOUNDS, chunk_shape=CHUNK,
                           shard_shape=shard_shape, geometry_types=["point_cloud"])
    level = zb.create_resolution_level(root, 0, zb.LevelMetadata(
        level=0, vertex_count=0, arrays_present=["vertices"]))
    with zb.open_write_session(level, bounds=BOUNDS, chunk_shape=CHUNK):
        zb.create_vertices_array(level, dtype="float32")
    zb.defer_presence(level, **defer)
    return level


def _write(level, cell=CELL):
    pts = (np.asarray(cell, dtype="float32") + 0.5) * 50.0
    zb.write_chunk_vertices(level, cell, [pts[None]], record_presence=False)


def test_an_unowned_write_to_a_sharded_level_is_refused(tmp_path):
    level = _level(tmp_path / "s.zv")
    with pytest.raises(StoreError, match="shard_transaction"):
        _write(level)
    with pytest.raises(StoreError, match="shard_transaction"):
        with level.batched_writes():
            _write(level)
    with zb.shard_transaction(level, zb.shard_of(level, CELL)):
        _write(level)
    assert level.list_chunks("vertices") == ["0.0.0"]


@pytest.mark.parametrize("kwargs", [
    {"whole_shards": True}, {"shard_shape": None}, {"shard_shape": 1},
], ids=["declared", "unsharded", "one-cell-shards"])
def test_owned_or_unsharded_writes_are_allowed(tmp_path, kwargs):
    level = _level(tmp_path / "s.zv", **kwargs)
    _write(level)
    assert level.list_chunks("vertices") == ["0.0.0"]


def test_ending_the_deferral_drops_the_ownership_declaration(tmp_path):
    level = _level(tmp_path / "s.zv", whole_shards=True)
    _write(level)
    zb.rebuild_presence(level)
    assert "shard_writers" not in level.attrs["zarr_vectors"]
    _write(level, (1, 0, 0))  # one coordinator, stamping as it goes
    zb.defer_presence(level)
    with pytest.raises(StoreError, match="whole_shards"):
        _write(level)


def test_partition_gives_every_shard_to_one_task(tmp_path):
    level = _level(tmp_path / "s.zv", shard_shape=3, whole_shards=True)
    grid = zv.Grid.plan(bounds=BOUNDS, cell_size=CHUNK)
    parts = [grid.partition(t, 5, block_shape=3) for t in range(5)]
    assert sorted(c for part in parts for c in part) == sorted(grid)
    owned = [{zb.shard_of(level, c.coords) for c in part} for part in parts]
    assert sum(map(len, owned)) == len(set().union(*owned))
    with pytest.raises(ValueError):
        grid.partition(5, 5)
