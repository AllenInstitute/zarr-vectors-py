"""Fragment-level edits: add / edit / remove a fragment within a chunk.

A *fragment* is one row group inside a chunk's ``vertices/<chunk>``
array.  These operations are coarse — they touch every row of one
fragment at once — and are usually invoked by higher-level code rather
than end-user UIs.

Semantics:

- ``add_fragment`` always appends a new fragment to the named chunk
  (the new index is ``len(vertex_groups)`` for that chunk).  Returns
  the resulting :class:`FragmentRef`.
- ``edit_fragment(ref, new_vertices=...)`` replaces every row of the
  named fragment.  Under ``atomic=True`` a new fragment is appended
  with ``new_vertices`` and every referring object's manifest is
  rewritten to point at the new fragment under a fresh OID; under
  ``atomic=False`` the rows are replaced in place.
- ``remove_fragment(ref, atomic=True)`` is a **tombstone** — the
  fragment's row list is set to empty but the fragment index stays in
  the chunk's sidecar so downstream fragment indices don't shift.
  Vacuum's tombstone-GC pass (deferred) can later drop empty
  fragments and shift indices.  ``atomic=False`` is rejected for the
  same reason ``remove_vertex(atomic=False)`` is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from zarr_vectors.exceptions import EditError
from zarr_vectors.ops import _rows
from zarr_vectors.ops.change_set import link_cell
from zarr_vectors.ops.refs import FragmentRef
from zarr_vectors.typing import ChunkCoords

if TYPE_CHECKING:
    from zarr_vectors.ops.edit import EditSession, PropagateTo


def add_fragment_in_session(
    session: EditSession,
    *,
    level: int,
    chunk: ChunkCoords,
    vertices: npt.ArrayLike,
    attrs: dict[str, npt.ArrayLike] | None = None,
) -> FragmentRef:
    """Append a new fragment to ``chunk`` at ``level``.

    Returns the new :class:`FragmentRef`.  The caller is responsible
    for wiring object manifests if the fragment should be reachable
    via an OID — ``add_fragment`` itself only touches chunk-level data.
    """
    rows = np.atleast_2d(np.asarray(vertices, dtype=np.float64))
    if rows.size == 0:
        raise EditError("add_fragment: vertices must be non-empty")
    builder = session._builder(level, chunk)
    attrs_dict: dict[str, npt.NDArray] | None = None
    if attrs:
        attrs_dict = {
            k: np.atleast_1d(np.asarray(v)) for k, v in attrs.items()
        }
    new_idx = builder.append_fragment(rows, attrs=attrs_dict)
    session._mark_edit(level)
    return FragmentRef(
        level=level, chunk=tuple(int(c) for c in chunk),
        fragment=int(new_idx),
    )


def edit_fragment_in_session(
    session: EditSession,
    ref: FragmentRef,
    *,
    new_vertices: npt.ArrayLike,
    new_attrs: dict[str, npt.ArrayLike] | None,
    atomic: bool,
    propagate: PropagateTo,
) -> None:
    """Replace every row of ``ref``'s fragment.

    Atomic: append a new fragment with ``new_vertices`` and rewrite
    referring object manifests to point at it (under fresh OIDs).

    Minimal: overwrite the fragment's row group in place (object
    manifests stay because the fragment index is unchanged).
    """
    rows = np.atleast_2d(np.asarray(new_vertices, dtype=np.float64))
    if rows.size == 0:
        raise EditError(
            "edit_fragment: new_vertices is empty; use remove_fragment "
            "to clear a fragment instead."
        )

    builder = session._builder(ref.level, ref.chunk)
    if ref.fragment < 0 or ref.fragment >= len(builder.vertex_groups):
        raise EditError(
            f"edit_fragment: fragment {ref.fragment} out of range "
            f"for chunk {ref.chunk} "
            f"(has {len(builder.vertex_groups)} fragments)"
        )

    attrs_dict: dict[str, npt.NDArray] | None = None
    if new_attrs:
        attrs_dict = {
            k: np.atleast_1d(np.asarray(v)) for k, v in new_attrs.items()
        }

    builder.require_tiled()
    if not atomic:
        # In-place replace.  The first rows keep their identity, so links
        # to them hold; links to rows past the new length are dropped.
        chunk_t = tuple(int(c) for c in ref.chunk)
        affected = session._oids_referencing(ref.level, chunk_t, ref.fragment)
        with _rows.relinking(session, ref.level, affected):
            with _rows.rows_changing(session, ref.level, {chunk_t}):
                _old, values, ids = builder.rows(ref.fragment, slice(None))
                n, n_old = len(rows), len(ids)
                for name in values:
                    if attrs_dict and name in attrs_dict:
                        values[name] = builder.attribute_rows(name, attrs_dict[name], n)
                    else:
                        fill = builder._fill(
                            max(n - n_old, 0), builder.attr_dtype[name],
                            builder.attr_ncols[name],
                        )
                        values[name] = np.concatenate([values[name][:n], fill])
                ids = np.concatenate([ids[:n], builder._ids(max(n - n_old, 0))])
                builder.set_fragment(ref.fragment, rows, values, ids)
        session._mark_edit(ref.level)
        return

    # Atomic: append a new fragment with the new rows, then redirect
    # every referring object's manifest entry from ref.fragment to
    # new_idx.
    new_idx = builder.append_fragment(rows, attrs=attrs_dict)
    affected = session._oids_referencing(ref.level, ref.chunk, ref.fragment)
    targets = session._select_targets(affected, propagate)
    chunk_t = tuple(ref.chunk)
    for oid in targets:
        manifest = session._get_manifest(ref.level, oid)
        new_manifest = [
            (chunk_t, int(new_idx)) if (
                tuple(cc) == chunk_t and fi == ref.fragment
            ) else (cc, fi)
            for (cc, fi) in manifest
        ]
        session._stage_manifest(ref.level, oid, new_manifest, atomic=True)
    session._mark_edit(ref.level)


def split_fragment_in_session(
    session: EditSession,
    ref: FragmentRef,
    *,
    row_partition: list[npt.NDArray] | npt.NDArray,
    atomic: bool,
    propagate: PropagateTo,
) -> list[FragmentRef]:
    """Physically slice one fragment into N new fragments.

    Delegates the chunk-level rewrite to :func:`partition_fragment_rows`
    in this module, then handles manifest updates for every referring
    OID (filtered by ``propagate``).
    """
    new_fragment_idxs = partition_fragment_rows(
        session,
        level=ref.level,
        chunk=tuple(int(c) for c in ref.chunk),
        fragment=ref.fragment,
        row_partition=row_partition,
        atomic=atomic,
    )
    new_refs = [
        FragmentRef(
            level=ref.level,
            chunk=tuple(int(c) for c in ref.chunk),
            fragment=int(idx),
        )
        for idx in new_fragment_idxs
    ]
    # If the partition collapsed to a single slice the worker returned
    # ``[ref.fragment]`` — nothing else to do.
    if len(new_fragment_idxs) <= 1:
        session._mark_edit(ref.level)
        return new_refs

    # Update referring object manifests.  For every OID listed by
    # ``propagate`` whose manifest references ``(chunk, ref.fragment)``,
    # replace that single entry with the list of new fragment indices
    # (preserves manifest order).
    affected = session._oids_referencing(ref.level, ref.chunk, ref.fragment)
    targets = session._select_targets(affected, propagate)
    chunk_t = tuple(int(c) for c in ref.chunk)
    for oid in targets:
        manifest = session._get_manifest(ref.level, oid)
        new_manifest: list[tuple[ChunkCoords, int]] = []
        for cc, fi in manifest:
            if tuple(cc) == chunk_t and fi == ref.fragment:
                for new_idx in new_fragment_idxs:
                    new_manifest.append((chunk_t, int(new_idx)))
            else:
                new_manifest.append((cc, fi))
        session._stage_manifest(ref.level, oid, new_manifest, atomic=atomic)
    session._mark_edit(ref.level)
    return new_refs


def remove_fragment_in_session(
    session: EditSession,
    ref: FragmentRef,
    *,
    atomic: bool,
    propagate: PropagateTo,
) -> None:
    """Tombstone a fragment: empty its row list, keep its index.

    Under ``atomic=True``: referring object manifests are rewritten
    under fresh OIDs that drop the ``(chunk, ref.fragment)`` block;
    the original OIDs continue to point at the (now empty) fragment
    so the read path stays consistent for old readers.

    Under ``atomic=False``: refused (consistent with
    ``remove_vertex(atomic=False)``).  Use the atomic path and run
    ``vacuum`` later to physically compact.
    """
    if not atomic:
        raise EditError(
            "remove_fragment(atomic=False) would require physical "
            "fragment-index compaction; not supported in this iteration. "
            "Use atomic=True (tombstone) and run vacuum() later."
        )
    builder = session._builder(ref.level, ref.chunk)
    if ref.fragment < 0 or ref.fragment >= len(builder.vertex_groups):
        raise EditError(
            f"remove_fragment: fragment {ref.fragment} out of range "
            f"for chunk {ref.chunk}"
        )

    affected = session._oids_referencing(ref.level, ref.chunk, ref.fragment)
    targets = session._select_targets(affected, propagate)
    # Empty the fragment: its rows, their attributes and their links.
    _rows.clear_fragments(
        session, ref.level, [(tuple(int(c) for c in ref.chunk), ref.fragment)],
    )

    # Drop the fragment from every referring manifest (under fresh OIDs).
    chunk_t = tuple(ref.chunk)
    for oid in targets:
        manifest = session._get_manifest(ref.level, oid)
        new_manifest = [
            (cc, fi) for (cc, fi) in manifest
            if not (tuple(cc) == chunk_t and fi == ref.fragment)
        ]
        session._stage_manifest(ref.level, oid, new_manifest, atomic=True)
    session._mark_edit(ref.level)


# ---------------------------------------------------------------------
# partition_fragment_rows: the chunk-rewrite worker
# ---------------------------------------------------------------------

def partition_fragment_rows(
    session: EditSession,
    *,
    level: int,
    chunk: ChunkCoords,
    fragment: int,
    row_partition: list[npt.NDArray] | npt.NDArray,
    atomic: bool,
) -> list[int]:
    """Physically slice one fragment of a chunk into N new fragments.

    Returns the list of new fragment indices in slice order (``[f1, f2,
    ..., fN]``).

    Atomic semantics:

    - ``atomic=True``: the original fragment is left intact; N new
      fragments hold copies of its rows.  Callers decide which OIDs get
      re-pointed at the new fragments and which stay on the original.
    - ``atomic=False``: the rows move to the new fragments and the
      original is left empty at its index.  Callers overwrite referring
      manifests in place.

    Vertex attributes, fragment attributes and links follow the rows.
    Intra-chunk links that would join two different slices are dropped
    from the new fragments.
    """
    builder = session._builder(level, chunk)
    builder.require_tiled()
    builder._check_fragment(fragment)
    slices = _normalise_row_partition(row_partition, len(builder.vertex_groups[fragment]))
    if len(slices) < 2:
        return [fragment]  # nothing to do -- partition has one bucket

    _rows._load_linked(session, level, chunk)
    slice_of: dict[int, int] = {}  # row id -> slice
    new_fragments: list[int] = []
    if atomic:
        for k, which in enumerate(slices):
            entry = _rows.copy_fragments(session, level, [(chunk, fragment)])
            new = entry[(chunk, fragment)][1]
            with _rows.rows_changing(session, level, {chunk}):
                builder.set_fragment(new, *builder.rows(new, which))
            new_fragments.append(new)
            slice_of.update(dict.fromkeys(builder.row_ids[new].tolist(), k))
    else:
        with _rows.rows_changing(session, level, {chunk}):
            for k, which in enumerate(slices):
                rows, attrs, ids = builder.rows(fragment, which)
                new_fragments.append(builder.append_fragment(
                    rows, attrs=attrs, ids=ids, source_fragment=fragment,
                ))
                slice_of.update(dict.fromkeys(ids.tolist(), k))
            builder.set_fragment(fragment, *builder.rows(fragment, slice(0, 0)))

    flat = builder.flat_ids()
    cell = link_cell(0)
    for src_level, src, key in list(session._link_index.get((level, chunk), ())):
        if (src_level, src, key) != (level, chunk, cell):
            continue
        for g, rows in enumerate(list(builder.link_groups[cell])):
            if not len(rows):
                continue
            keep = np.ones(len(rows), dtype=bool)
            for r, row in enumerate(rows):
                sides = {slice_of.get(int(flat[v])) for v in row}
                keep[r] = None in sides or len(sides) == 1
            if not keep.all():
                builder.keep_link_rows(cell, g, keep)
    return new_fragments


def _normalise_row_partition(
    row_partition: list[npt.NDArray] | npt.NDArray,
    n_rows: int,
) -> list[npt.NDArray]:
    """Coerce ``row_partition`` to a list of disjoint row-index arrays.

    Accepts either the list-of-arrays form or a single 1-D label array.
    Validates that every row appears in exactly one slice and that no
    index is out of range.
    """
    if isinstance(row_partition, list):
        slices = [np.asarray(s, dtype=np.int64) for s in row_partition]
        seen = np.zeros(n_rows, dtype=bool)
        for k, s in enumerate(slices):
            if s.ndim != 1:
                raise EditError(
                    f"row_partition slice {k} must be 1-D, got shape {s.shape}"
                )
            if s.size == 0:
                continue
            if int(s.min()) < 0 or int(s.max()) >= n_rows:
                raise EditError(
                    f"row_partition slice {k} contains out-of-range row "
                    f"index (n_rows={n_rows})"
                )
            if seen[s].any():
                raise EditError(
                    f"row_partition slice {k} overlaps with an earlier slice"
                )
            seen[s] = True
        if not seen.all():
            missing = np.flatnonzero(~seen)
            raise EditError(
                f"row_partition does not cover every row; missing "
                f"{missing.tolist()}"
            )
        return slices

    labels = np.asarray(row_partition, dtype=np.int64).reshape(-1)
    if labels.shape[0] != n_rows:
        raise EditError(
            f"row_partition label array length {labels.shape[0]} != "
            f"fragment row count {n_rows}"
        )
    if labels.size == 0:
        return [np.empty(0, dtype=np.int64)]
    n_slices = int(labels.max()) + 1
    if int(labels.min()) < 0:
        raise EditError("row_partition label values must be >= 0")
    return [np.flatnonzero(labels == si) for si in range(n_slices)]
