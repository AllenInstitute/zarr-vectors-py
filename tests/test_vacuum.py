"""Tests for the OID-compaction pass of ``vacuum``."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.core import arrays
from zarr_vectors.core.arrays import (
    read_all_groupings,
    read_object_attributes,
    read_object_manifest,
)
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.ops import (
    vacuum,
)
from zarr_vectors.types.points import write_points
from zarr_vectors.types.polylines import read_polylines, write_polylines
from zarr_vectors.validate import validate


@pytest.fixture
def baseline(tmp_path: Path) -> tuple[str, np.ndarray]:
    path = tmp_path / "store.zv"
    positions = np.array(
        [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0], [30.0, 30.0, 30.0]],
        dtype=np.float32,
    )
    label = np.array([100, 200, 300], dtype=np.int64)
    write_points(
        str(path), positions,
        chunk_shape=(200.0, 200.0, 200.0),
        bounds=([0.0, 0.0, 0.0], [200.0, 200.0, 200.0]),
        object_ids=np.arange(3, dtype=np.int64),
        object_attributes={"label": label},
    )
    return str(path), label


class TestCompactOids:

    def test_compact_after_atomic_edits(
        self, baseline: tuple[str, np.ndarray],
    ) -> None:
        path, label = baseline
        root = open_store(path, mode="r+")
        # Run a few atomic vertex edits — each appends a new OID and
        # leaves the old one orphaned only if the manifest is later
        # cleared.  We orphan OID 1 by replacing its manifest with [].
        from zarr_vectors.ops import edit_object
        edit_object(root, 1, level=0, new_manifest=[], atomic=False)

        report = vacuum(root, compact_oids=True)
        # OID 1's slot was orphaned → 3 OIDs collapse to 2 live ones.
        assert 0 in report.oid_remap
        assert 2 in report.oid_remap
        # OID 1 should no longer be in the live set.
        new_oid_2 = report.oid_remap[2]
        # The compacted manifests should resolve correctly.
        m_new = read_object_manifest(root["0"], new_oid_2)
        # The original OID 2 had a one-fragment manifest; after compaction
        # the same manifest is at new_oid_2.
        assert len(m_new) >= 1

    def test_object_attributes_compacted(
        self, baseline: tuple[str, np.ndarray],
    ) -> None:
        path, label = baseline
        root = open_store(path, mode="r+")
        from zarr_vectors.ops import edit_object
        edit_object(root, 0, level=0, new_manifest=[], atomic=False)

        vacuum(root, compact_oids=True)
        arr = read_object_attributes(root["0"], "label")
        # Two live OIDs survive — the dropped one was OID 0 which had
        # label=100; the remaining values are [200, 300].
        assert arr.shape == (2,)
        np.testing.assert_array_equal(arr, [200, 300])

    def test_already_dense_is_noop_on_disk(
        self, baseline: tuple[str, np.ndarray],
    ) -> None:
        path, _ = baseline
        root = open_store(path, mode="r+")
        report = vacuum(root, compact_oids=True)
        # Identity remap when there are no empty manifests.
        for oid in (0, 1, 2):
            assert report.oid_remap.get(oid, oid) == oid


class TestDeferredPasses:

    def test_drop_empty_fragments_reports_rather_than_raising(
        self, baseline: tuple[str, np.ndarray],
    ) -> None:
        """The pass was deferred for want of a reverse index.

        With the fragment-owner column it can answer "does anything
        reference this fragment", so it reports the dead ones. It does
        not remove them: dropping a fragment renumbers every later one
        in its chunk, which invalidates every manifest entry and every
        chunk-local link index pointing past it.
        """
        path, _ = baseline
        root = open_store(path, mode="r+")
        report = vacuum(root, drop_empty_fragments=True)
        # Every fragment of a freshly written store has an owner.
        assert report.dropped_fragments_per_chunk == {}

    def test_drop_empty_fragments_finds_an_unreferenced_fragment(
        self, baseline: tuple[str, np.ndarray],
    ) -> None:
        from zarr_vectors.core.arrays import (
            patch_object_manifests,
            read_object_manifest_rows,
        )
        from zarr_vectors.core.store import get_resolution_level

        path, _ = baseline
        root = open_store(path, mode="r+")
        level = get_resolution_level(root, 0)
        ids, manifests = read_object_manifest_rows(level)
        # Orphan one object's fragments by blanking its manifest.
        victim = next(
            int(o) for o, m in zip(ids.tolist(), manifests) if m
        )
        patch_object_manifests(level, {victim: []}, 3)

        report = vacuum(open_store(path, mode="r+"), drop_empty_fragments=True)
        assert report.dropped_fragments_per_chunk, (
            "an orphaned fragment should be reported"
        )

    def test_dedup_parallel_rows_raises(
        self, baseline: tuple[str, np.ndarray],
    ) -> None:
        path, _ = baseline
        root = open_store(path, mode="r+")
        with pytest.raises(NotImplementedError):
            vacuum(root, dedup_parallel_rows=True)


class TestDryRun:

    def test_dry_run_returns_remap_without_writing(
        self, baseline: tuple[str, np.ndarray],
    ) -> None:
        path, _ = baseline
        root = open_store(path, mode="r+")
        from zarr_vectors.ops import edit_object
        edit_object(root, 1, level=0, new_manifest=[], atomic=False)

        before_arr = read_object_attributes(root["0"], "label")
        report = vacuum(root, compact_oids=True, dry_run=True)
        after_arr = read_object_attributes(root["0"], "label")
        # Disk untouched.
        np.testing.assert_array_equal(before_arr, after_arr)
        # Remap still computed.
        assert report.oid_remap


def _grouped_pyramid(tmp_path: Path) -> str:
    path = str(tmp_path / "lines.zv")
    lines = [
        np.array([[1, 1 + 4 * i, 1], [2, 2 + 4 * i, 2]], np.float32) for i in range(8)
    ]
    write_polylines(
        path, lines, chunk_shape=(10.0,) * 3, bounds=([0.0] * 3, [40.0] * 3),
        groups={0: [0, 1, 2], 1: [5, 6, 7]},
        object_attributes={"label": np.arange(8) * 10},
    )
    zv.open(path, mode="r+").build_pyramid(factors=[(2.0, 2.0)])
    return path


def _state(path: str) -> list:
    """Per level: each object's first vertex and label, and the groups."""
    out = []
    for level in (0, 1):
        group = get_resolution_level(open_store(path), level)
        result = read_polylines(path, level=level)
        labels = read_object_attributes(group, "label")
        names = {}
        for oid, pieces in zip(result["object_ids"], result["polylines"]):
            names[int(oid)] = (int(labels[oid]), float(pieces[0][0][1]))
        members = [
            sorted(int(labels[m]) for m in g) for g in read_all_groupings(group)
        ] if level == 0 else None
        out.append((names, members))
    return out


def test_one_remap_covers_every_level_and_the_groups(tmp_path: Path) -> None:
    path = _grouped_pyramid(tmp_path)
    with zv.open(path, mode="r+").editing() as edit:
        edit.remove_object(1)
        edit.remove_object(6)
    before = _state(path)

    remap = vacuum(open_store(path, mode="r+")).oid_remap

    assert sorted(remap) == [0, 2, 3, 4, 5, 7]
    after = _state(path)
    for (names, members), (new_names, new_members) in zip(before, after):
        assert new_names == {remap[oid]: v for oid, v in names.items()}
        assert new_members == members
    assert validate(path, level=5).ok


def test_a_sparsified_level_alone_renumbers_nothing(tmp_path: Path) -> None:
    path = _grouped_pyramid(tmp_path)
    before = _state(path)
    vacuum(open_store(path, mode="r+"))
    assert _state(path) == before


@pytest.mark.parametrize("dies_in", [
    "write_object_attributes", "write_object_index_csr", "write_groupings",
])
def test_an_interrupted_vacuum_finishes_on_rerun(
    tmp_path: Path, monkeypatch, dies_in: str,
) -> None:
    path = _grouped_pyramid(tmp_path / "a")
    with zv.open(path, mode="r+").editing() as edit:
        edit.remove_object(1)
    shutil.copytree(path, tmp_path / "whole.zv")
    vacuum(open_store(str(tmp_path / "whole.zv"), mode="r+"))

    real = getattr(arrays, dies_in)

    def die(*args, **kwargs):
        real(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(arrays, dies_in, die)
        with pytest.raises(KeyboardInterrupt):
            vacuum(open_store(path, mode="r+"))

    with pytest.warns(UserWarning, match="vacuum of this store was interrupted"):
        root = open_store(path, mode="r+")
    remap = vacuum(root).oid_remap
    assert remap[2] == 1
    assert _state(path) == _state(str(tmp_path / "whole.zv"))
    assert validate(path, level=5).ok
