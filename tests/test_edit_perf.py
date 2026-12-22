"""Fragment ownership stays correct through a session's edits.

A vertex edit asks which objects reference a fragment.  The answer is
looked up one chunk at a time and patched by every staged manifest; after
any sequence of edits it must equal a scan of the current manifests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from zarr_vectors.core.store import open_store
from zarr_vectors.ops import EditSession, VertexRef
from zarr_vectors.types.points import write_points


def _assert_owners_match(session, level: int = 0) -> None:
    """Every looked-up chunk agrees with a scan of the current manifests."""
    ids = set(range(3)) | {
        oid for lv, oid in session._manifest_ops if lv == level
    }
    expected: dict[tuple, list[int]] = {}
    for oid in sorted(ids):
        for cc, fragment in session._get_manifest(level, oid):
            expected.setdefault((cc, fragment), []).append(oid)
    for cc in {cc for cc, _f in expected}:
        for fragment in range(len(session._builder(level, cc).vertex_groups)):
            assert sorted(session._oids_referencing(level, cc, fragment)) == (
                expected.get((cc, fragment), [])
            )


@pytest.fixture
def three_object_store(tmp_path: Path) -> str:
    """3 points in distinct chunks — each becomes its own fragment +
    its own OID — giving us a non-trivial manifest table to index.
    """
    path = tmp_path / "store.zv"
    positions = np.array(
        [
            [10.0, 10.0, 10.0],
            [60.0, 10.0, 10.0],
            [10.0, 60.0, 10.0],
        ],
        dtype=np.float32,
    )
    write_points(
        str(path), positions,
        chunk_shape=(50.0, 50.0, 50.0),
        bounds=([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
        object_ids=np.arange(3, dtype=np.int64),
    )
    return str(path)


class TestFragmentOwnersSurgicalUpdate:

    def test_index_built_lazily_on_first_lookup(
        self, three_object_store: str,
    ) -> None:
        root = open_store(three_object_store, mode="r+")
        with EditSession(root, atomic=True) as ed:
            assert ed._fragment_owners == {}
            assert ed._oids_referencing(0, (0, 0, 0), 0) == [0]
            # Only the chunk asked about was read.
            assert {k[1] for k in ed._fragment_owners} == {(0, 0, 0)}
            _assert_owners_match(ed)

    def test_atomic_edit_preserves_invariant(
        self, three_object_store: str,
    ) -> None:
        root = open_store(three_object_store, mode="r+")
        with EditSession(root, atomic=True) as ed:
            # Warm the index.
            ed._oids_referencing(0, (0, 0, 0), 0)
            # Atomic edit on OID 0: allocates a new OID with the
            # rewritten manifest; index should pick up the new OID.
            ref = VertexRef.from_object(
                root, level=0, object_id=0, vertex_index=0,
            )
            ed.edit_vertex(ref, new_pos=[5.0, 5.0, 5.0], atomic=True)
            _assert_owners_match(ed)

    def test_nonatomic_edit_preserves_invariant(
        self, three_object_store: str,
    ) -> None:
        root = open_store(three_object_store, mode="r+")
        with EditSession(root, atomic=False) as ed:
            ed._oids_referencing(0, (0, 0, 0), 0)
            ref = VertexRef.from_object(
                root, level=0, object_id=0, vertex_index=0,
            )
            ed.edit_vertex(ref, new_pos=[5.0, 5.0, 5.0], atomic=False)
            # atomic=False in-chunk edit doesn't change manifests, so
            # the index should be unchanged.
            _assert_owners_match(ed)

    def test_mixed_session_preserves_invariant(
        self, three_object_store: str,
    ) -> None:
        """Sequence of atomic + non-atomic + atomic edits over different
        OIDs.  After each, the index must equal a from-scratch rebuild.
        """
        root = open_store(three_object_store, mode="r+")
        with EditSession(root, atomic=True) as ed:
            ed._oids_referencing(0, (0, 0, 0), 0)
            # 1. Atomic edit on OID 0 (new fragment in chunk (0,0,0)).
            ed.edit_vertex(
                VertexRef.from_object(root, level=0, object_id=0, vertex_index=0),
                new_pos=[5.0, 5.0, 5.0], atomic=True,
            )
            # 2. Atomic remove on OID 1 (a copy without that vertex).
            ed.remove_vertex(
                VertexRef.from_object(root, level=0, object_id=1, vertex_index=0),
                atomic=True,
            )
            # 3. Non-atomic add_vertex for OID 2 (existing manifest grows).
            ed.add_vertex(
                level=0, pos=[55.0, 55.0, 55.0], object_id=2,
            )
            _assert_owners_match(ed)


def test_a_vertex_edit_decodes_no_manifest_but_the_objects_own(
    three_object_store: str, monkeypatch,
) -> None:
    from zarr_vectors.core import arrays

    def refuse(*args, **kwargs):
        raise AssertionError("every manifest was decoded")

    monkeypatch.setattr(arrays, "read_all_object_manifests", refuse)
    root = open_store(three_object_store, mode="r+")
    with EditSession(root, atomic=False) as ed:
        ref = VertexRef.from_object(root, level=0, object_id=0, vertex_index=0)
        ed.edit_vertex(ref, new_pos=[60.0, 60.0, 10.0])
