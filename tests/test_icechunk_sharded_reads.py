"""Sharded reads on icechunk: the batched and serial paths agree."""

from __future__ import annotations

import numpy as np
import pytest

from zarr_vectors.core import _batch_reader
from zarr_vectors.types.points import read_points, write_points

icechunk = pytest.importorskip("icechunk")

POINTS = (np.random.default_rng(0).random((4000, 3)) * 100).astype(np.float32)


def _session():
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    session = repo.writable_session("main")
    write_points(
        session.store, POINTS, chunk_shape=(12.5,) * 3,
        bounds=([0] * 3, [100] * 3), compressor="zstd", shard_shape=4,
    )
    return repo, session


def _both(store, monkeypatch):
    shipped = read_points(store)["positions"]
    with monkeypatch.context() as patch:
        patch.setattr(_batch_reader, "_needs_serial_reads", lambda s: True)
        serial = read_points(store)["positions"]
    return shipped, serial


def test_uncommitted_writes_are_read_serially_and_agree(monkeypatch):
    _, session = _session()
    assert session.has_uncommitted_changes
    assert _batch_reader._needs_serial_reads(session.store)
    shipped, serial = _both(session.store, monkeypatch)
    np.testing.assert_array_equal(shipped, serial)
    with monkeypatch.context() as patch:  # the gather sees staged cells too
        patch.setattr(_batch_reader, "_needs_serial_reads", lambda s: False)
        np.testing.assert_array_equal(read_points(session.store)["positions"], serial)
    assert len(serial) == len(POINTS)


def test_clean_session_reads_each_shard_index_once(monkeypatch):
    from icechunk.store import IcechunkStore

    repo, session = _session()
    session.commit("w")
    store = repo.readonly_session("main").store
    assert not _batch_reader._needs_serial_reads(store)
    shipped, serial = _both(store, monkeypatch)
    np.testing.assert_array_equal(shipped, serial)

    keys: list[str] = []
    original = IcechunkStore.get

    async def get(self, key, prototype=None, byte_range=None):
        keys.append(key)
        return await original(self, key, prototype, byte_range)

    monkeypatch.setattr(IcechunkStore, "get", get)
    read_points(store)
    cells = [k for k in keys if "/c/" in k]
    # 512 cells in 8 shards: one index and a few ranges a shard.
    assert len(cells) <= 40
