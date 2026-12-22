"""How the wanted cells of a shard are joined into reads."""

from __future__ import annotations

import numpy as np
import pytest

from zarr_vectors.core import _cells_on_disk as disk


def _layout(seed: int):
    """Cells of three shards: offsets, sizes and the run of each."""
    rng = np.random.default_rng(seed)
    shard, off, size, run = [], [], [], []
    for s in range(3):
        at, r = 0, 0
        for _ in range(40):
            if rng.random() < 0.4:  # a new run, sometimes far from the last
                r += 1
                at += int(rng.choice([10, 70_000, 2_000]))
            n = int(rng.choice([100, 5_000, 300_000]))
            shard.append(s)
            off.append(at)
            size.append(n)
            run.append(r)
            at += n
    return (np.asarray(a, dtype=np.int64) for a in (shard, off, size, run))


@pytest.mark.parametrize("mode", ["auto", "runs", "none", "gap:1000:400000"])
@pytest.mark.parametrize("seed", range(5))
def test_both_forms_group_alike(monkeypatch, mode, seed):
    monkeypatch.setenv("ZARR_VECTORS_COALESCE", mode)
    shard, off, size, run = _layout(seed)
    how = disk._coalescing(None)
    spans = disk._spans([
        (i, int(shard[i]), int(off[i]), int(size[i]), int(run[i]), how)
        for i in range(len(off))
    ])
    starts = disk._span_starts(None, shard, off, off + size, run)
    assert [m[0] for _, _, m in spans] == np.flatnonzero(starts).tolist()


def test_auto_joins_neighbouring_runs_and_keeps_each_run_whole(monkeypatch):
    monkeypatch.delenv("ZARR_VECTORS_COALESCE", raising=False)
    shard = np.zeros(6, dtype=np.int64)
    #             run 0 (longer than the span)  run 1        far run 2
    off = np.array([0, 600_000, 1_200_000, 1_300_000, 1_400_000, 9_000_000])
    size = np.array([600_000, 600_000, 100, 100, 100, 100])
    run = np.array([0, 0, 1, 1, 1, 2])
    assert disk._span_starts(None, shard, off, off + size, run).tolist() == [
        True, False, True, False, False, True,
    ]
    small = np.array([100] * 6)
    off = np.array([0, 100, 200, 300, 400, 9_000_000])
    assert disk._span_starts(None, shard, off, off + small, run).tolist() == [
        True, False, False, False, False, True,
    ]


def test_first_read_of_an_octree_index_is_capped():
    pytest.importorskip("zarr_octree")
    assert disk._octree_index_guess((32, 32, 32)) == 16 << 10
    assert disk._octree_index_guess((2, 2, 2)) <= 16 << 10
