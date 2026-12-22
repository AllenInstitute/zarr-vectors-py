"""High-level edit API: :class:`EditSession` and free functions.

This module provides the two surfaces approved in the plan:

1. **Free functions** (``edit_vertex``, ``add_vertex``, ``remove_vertex``,
   ``edit_link``, ``edit_attribute``, ``edit_object``, ...) — apply
   immediately, no pyramid refresh, ``atomic=True`` by default.  Each
   call commits in one transaction when the store is icechunk-backed.

2. :class:`EditSession` — a context manager that buffers edits into a
   change set keyed by ``(level, chunk_coords)``, coalesces multiple
   edits to the same chunk into a single read-modify-write, optionally
   refreshes the pyramid on exit, and commits once on flush.

Both surfaces share the same underlying ``_apply_*`` helpers so
behaviour is consistent.

Edit semantics (atomic vs minimal, source-row retention, propagate-to-
objects, refresh policy) are documented in the approved plan at
``.claude/plans/i-need-to-consider-zany-wand.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from zarr_vectors.exceptions import EditError
from zarr_vectors.ops import _rows
from zarr_vectors.ops.change_set import (
    ChunkChangeBuilder,
    EditReport,
    ManifestOp,
    OidPrefix,
)
from zarr_vectors.ops.refs import (
    AttributeRef,
    FragmentRef,
    LinkRef,
    ObjectRef,
    VertexRef,
)
from zarr_vectors.typing import ChunkCoords, ObjectManifest

if TYPE_CHECKING:
    from zarr_vectors.core.group import Group


RefreshPolicy = Literal[True, False, "batch"]
"""Allowed values for ``EditSession.refresh_pyramid``."""

PropagateTo = Literal["all"] | list[int]
"""Either the sentinel ``"all"`` or an explicit list of OIDs."""

class EditSession:
    """Transactional edit handle for one ZV store.

    Acquire with ``with EditSession(root, atomic=True, refresh_pyramid=
    "batch") as ed: ...``.  Inside the block every ``ed.edit_*`` /
    ``ed.add_*`` / ``ed.remove_*`` call accumulates an edit in the
    in-memory change set.  On ``__exit__`` (clean) the session:

    1. Flushes every dirty chunk via ``Group.batched_writes()``, with every
       vertex attribute and link attribute aligned to the new rows.
    2. Applies pending cross-chunk-link and object-manifest ops.
    3. Runs ``rebuild_pyramid_from_level`` if ``refresh_pyramid``
       requires it.
    4. Calls ``commit(root, message)`` once on icechunk-backed stores.

    Exceptions inside the block trigger a discard: the change set is
    dropped and ``discard_changes`` is called on the icechunk session
    so no partial state leaks to the next snapshot.
    """

    def __init__(
        self,
        root: Group,
        *,
        atomic: bool = True,
        refresh_pyramid: RefreshPolicy = False,
        propagate_to_objects: PropagateTo = "all",
        message: str = "zarr-vectors edit session",
        concurrent_writers: bool = False,
        oid_prefix: OidPrefix | tuple[str, int] | tuple[int, int] | None = None,
        auto_materialise_links: bool = True,
    ) -> None:
        if refresh_pyramid not in (True, False, "batch"):
            raise EditError(
                f"refresh_pyramid must be one of True / False / 'batch'; "
                f"got {refresh_pyramid!r}"
            )
        self.root = root
        self.atomic = bool(atomic)
        self.refresh_pyramid: RefreshPolicy = refresh_pyramid
        self.propagate_to_objects: PropagateTo = propagate_to_objects
        self.message = message
        self.concurrent_writers = bool(concurrent_writers)
        self.oid_prefix: OidPrefix | None = _coerce_oid_prefix(oid_prefix)
        # When True (the default), a link edit that needs an explicit
        # convention (e.g. add_link / remove_link / split-at-link on
        # an ``implicit_sequential*`` store) auto-runs
        # ``materialise_object_links_explicit`` for every object at the
        # affected level and flips ``links_convention`` to ``"explicit"``
        # in-place, then proceeds with the edit and emits one
        # UserWarning to make the conversion visible.  Set to False
        # for fail-fast (raises EditError) behaviour.
        self.auto_materialise_links = bool(auto_materialise_links)

        self._report = EditReport(oid_prefix=self.oid_prefix)
        # Ids of objects this session created, and where its copy-on-write
        # copies came from and went.  These outlive a flush.
        self._fresh: set[tuple[int, int]] = set()
        self._clones: dict[tuple[int, int], int] = {}
        self._clone_source: dict[tuple[int, int], int] = {}
        # (level, source oid) -> {row id: row id in the copy}.
        self._twins: dict[tuple[int, int], dict[int, int]] = {}
        self._next_row_id = 0
        self._flushed = False
        self._reset()

    def _reset(self) -> None:
        """Forget everything that only describes unflushed state."""
        # Per-(level, chunk) builders, lazily filled.  Link edits -- intra
        # and cross-chunk alike -- stage into the builder of their record's
        # source chunk, so there is no separate pending-link queue.
        self._builders: dict[tuple[int, ChunkCoords], ChunkChangeBuilder] = {}
        # Per-level pending manifest ops, keyed by (level, oid).
        self._manifest_ops: dict[tuple[int, int], ManifestOp] = {}
        # Stored manifests of the objects looked at, by (level, oid).
        self._manifest_cache: dict[tuple[int, int], ObjectManifest] = {}
        # Chunks named by any manifest staged, before or after.
        self._manifest_chunks: set[tuple[int, ChunkCoords]] = set()
        # Per-level flat manifest table, built only without an owner column.
        self._csr: dict[int, tuple] = {}
        # (level, chunk, fragment) -> object ids, for the chunks in
        # ``_owned_chunks``.
        self._fragment_owners: dict[tuple[int, ChunkCoords, int], list[int]] = {}
        self._owned_chunks: set[tuple[int, ChunkCoords]] = set()
        # Chunks whose referencing link cells are all loaded, and the
        # loaded cells naming each chunk as (level, source chunk, cell).
        self._linked: set[tuple[int, ChunkCoords]] = set()
        self._link_index: dict[tuple[int, ChunkCoords], set] = {}
        # The link cells on disk, by (level, delta).
        self._stored_links: dict[tuple[int, int], list] = {}
        # Stored row count of each loaded link cell, by (level, chunk, cell).
        self._link_rows: dict[tuple, int] = {}
        self._bins: dict[int, tuple[int, ...] | None] = {}
        self._next_oid: dict[int, int] = {}
        # Objects removed, and ids superseded by a copy, per level.
        self._removed: dict[int, set[int]] = {}
        self._replaced: dict[int, dict[int, int]] = {}
        # (level, attribute) -> {oid: value} of per-object attribute edits.
        self._object_values: dict[tuple[int, str], dict[int, np.ndarray]] = {}
        self._meta_cache: Any = None
        self._new_points: list[npt.NDArray] = []

        self._touched_levels: set[int] = set()
        # Levels checked not to have octree chunks (see _check_level).
        self._checked_levels: set[int] = set()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> EditSession:
        from zarr_vectors.core.store import session_for
        if (
            self.concurrent_writers
            and session_for(self.root) is None
        ):
            from zarr_vectors.exceptions import ConcurrentEditError
            raise ConcurrentEditError(
                "concurrent_writers=True requires an icechunk-backed "
                "store; non-transactional backends are single-writer "
                "only."
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            self._discard()
            return
        try:
            self.flush()
        except Exception:
            self._discard()
            raise

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def report(self) -> EditReport:
        """Cumulative :class:`EditReport` for this session."""
        return self._report

    def change_set(self) -> dict[str, Any]:
        """Return a serialisable snapshot of the pending diff.

        Useful for review / queueing pipelines that want to inspect the
        edits before flush.  Mutating the returned dict does *not*
        affect the session.
        """
        return {
            "dirty_chunks": [
                {
                    "level": lv,
                    "chunk": list(cc),
                    "appended_fragments": list(b.appended_fragments),
                    "link_cells": [
                        {"delta": delta, "offsets": (
                            None if offsets is None
                            else [list(o) for o in offsets]
                        )}
                        for (delta, offsets), dirty
                        in sorted(b.links_dirty.items(), key=repr)
                        if dirty
                    ],
                }
                for (lv, cc), b in self._builders.items()
                if b.is_dirty()
            ],
            "manifest_ops": [
                {
                    "level": op.level,
                    "object_id": op.object_id,
                    "new_oid": op.new_oid,
                    "deleted": op.new_manifest is None,
                }
                for op in self._manifest_ops.values()
            ],
            "atomic": self.atomic,
            "refresh_pyramid": self.refresh_pyramid,
        }

    # ------------------------------------------------------------------
    # Vertex edits
    # ------------------------------------------------------------------

    def edit_vertex(
        self,
        ref: VertexRef,
        *,
        new_pos: npt.ArrayLike | None = None,
        new_attrs: dict[str, npt.ArrayLike] | None = None,
        atomic: bool | None = None,
        propagate_to_objects: PropagateTo | None = None,
    ) -> None:
        """Edit one vertex.

        Args:
            ref: Physical :class:`VertexRef` (use ``VertexRef.from_object``
                / ``VertexRef.from_position`` if you don't have one).
            new_pos: New position.  When ``None``, only attributes change.
            new_attrs: ``{attr_name: new_value}`` to update alongside
                the position.
            atomic: Override the session default for this edit.
            propagate_to_objects: Override the session default.
        """
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        prop_eff = (
            self.propagate_to_objects
            if propagate_to_objects is None
            else propagate_to_objects
        )

        if new_pos is None and not new_attrs:
            return  # noop

        builder = self._builder(ref.level, ref.chunk)
        builder._check_row(ref.fragment, ref.local)
        values = {k: np.asarray(v) for k, v in (new_attrs or {}).items()}
        for name, value in values.items():
            builder.attribute_rows(name, value, 1)  # name and shape check

        if new_pos is None:
            # Pure attribute edit on the existing row; no fragment churn,
            # no manifest changes regardless of atomic flag.
            builder.require_tiled()
            for name, value in values.items():
                builder.attr_groups[name][ref.fragment][ref.local] = (
                    builder.attribute_rows(name, value, 1)[0]
                )
                builder.attrs_dirty[name] = True
            self._mark_edit(ref.level)
            return

        new_pos_arr = self._position(new_pos)
        self._chunk_of(ref.level, new_pos_arr, like=ref.chunk)  # in the grid?
        for cc, fragment, local in _rows.rows_to_edit(
            self, ref.level, ref.chunk, ref.fragment, ref.local,
            atomic=atomic_eff, propagate=prop_eff,
        ):
            _rows.move_row(
                self, ref.level, cc, fragment, local, new_pos_arr, values,
            )
        self._new_points.append(new_pos_arr)
        self._mark_edit(ref.level)

    def remove_vertex(
        self,
        ref: VertexRef,
        *,
        atomic: bool | None = None,
        propagate_to_objects: PropagateTo | None = None,
    ) -> None:
        """Remove one vertex row, its attributes and the links that name it.

        Later rows of the chunk shift down and every link record is
        re-pointed to match.  A polyline, streamline or line stays
        connected across the gap; a graph, skeleton or mesh loses the
        edges or faces of the removed vertex.

        Under ``atomic=True`` the objects holding the vertex are first
        copied to new ids (see ``EditReport.oid_remap``) and the vertex is
        removed from the copies only.  A vertex no object references is
        removed where it is.
        """
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        prop_eff = (
            self.propagate_to_objects
            if propagate_to_objects is None
            else propagate_to_objects
        )
        self._builder(ref.level, ref.chunk)._check_row(ref.fragment, ref.local)
        for cc, fragment, local in _rows.rows_to_edit(
            self, ref.level, ref.chunk, ref.fragment, ref.local,
            atomic=atomic_eff, propagate=prop_eff,
        ):
            _rows.remove_row(self, ref.level, cc, fragment, local)
        self._mark_edit(ref.level)

    def add_vertex(
        self,
        *,
        level: int,
        pos: npt.ArrayLike,
        attrs: dict[str, npt.ArrayLike] | None = None,
        object_id: int | None = None,
        manifest_position: int | None = None,
    ) -> VertexRef:
        """Add a new vertex at ``pos`` to ``level``.

        The vertex goes into the chunk that owns ``pos`` (per
        ``floor(pos / chunk_shape)``) as a new single-row fragment, or
        into its bin's fragment on a binned point cloud.  A vertex
        attribute that ``attrs`` does not name is filled: NaN for floats,
        the minimum for signed integers, the maximum for unsigned ones.

        When ``object_id`` is given, the new fragment is appended to
        that object's manifest by default.  Pass ``manifest_position=K``
        to splice the fragment at index ``K`` of the manifest instead --
        under ``links_convention="implicit_sequential*"`` this is the
        right way to insert a new vertex into the middle of a sequence
        (e.g. inserting H between C and D in ``[A,B,C,D,E,F]`` so the
        reader reconstructs ``A->B->C->H->D->E->F``).
        """
        pos_arr = self._position(pos)
        cc, fragment, local = _rows.add_row(
            self, level, pos_arr, attrs, object_id, manifest_position,
        )
        self._new_points.append(pos_arr)
        self._mark_edit(level)
        return VertexRef(level=level, chunk=cc, fragment=fragment, local=local)

    def vertex_ref(self, *, level: int, object_id: int, vertex_index: int) -> VertexRef:
        """Vertex ``vertex_index`` of an object, as this session now has it.

        :meth:`VertexRef.from_object` reads the stored object, which stops
        matching once the session has moved or removed rows.
        """
        if vertex_index < 0:
            raise EditError(f"vertex_index must be >= 0, got {vertex_index}")
        cursor = 0
        for cc, fragment in _rows.get_manifest(self, level, object_id):
            groups = self._builder(level, cc).vertex_groups
            if fragment >= len(groups):
                raise EditError(
                    f"object {object_id} names fragment {fragment} of chunk "
                    f"{cc}, which has {len(groups)}"
                )
            n = len(groups[fragment])
            if vertex_index < cursor + n:
                return VertexRef(
                    level=level, chunk=cc, fragment=fragment,
                    local=vertex_index - cursor,
                )
            cursor += n
        raise EditError(
            f"Object {object_id} has {cursor} vertices; vertex_index="
            f"{vertex_index} is out of range."
        )

    def vertex_at(
        self, *, level: int, pos: npt.ArrayLike, tolerance: float = 0.0,
    ) -> VertexRef:
        """The vertex nearest ``pos`` in its chunk, as this session has it."""
        point = self._position(pos)
        cc = self._chunk_of(level, point)
        best: tuple[float, int, int] | None = None
        for fragment, group in enumerate(self._builder(level, cc).vertex_groups):
            if not len(group):
                continue
            d2 = ((group.astype(np.float64) - point) ** 2).sum(axis=1)
            local = int(np.argmin(d2))
            if best is None or d2[local] < best[0]:
                best = (float(d2[local]), fragment, local)
        if best is None:
            raise EditError(f"no vertices in chunk {cc}")
        if tolerance > 0.0 and best[0] > tolerance * tolerance:
            raise EditError(
                f"nearest vertex is {best[0] ** 0.5:.6g} away, > tol={tolerance}"
            )
        return VertexRef(level=level, chunk=cc, fragment=best[1], local=best[2])

    def writable_refs(self, ref: VertexRef) -> list[VertexRef]:
        """The rows an edit of ``ref`` changes under this session's settings.

        Under copy-on-write this makes the copy; the refs point into it.
        """
        return [
            VertexRef(level=ref.level, chunk=cc, fragment=f, local=i)
            for cc, f, i in _rows.rows_to_edit(
                self, ref.level, ref.chunk, ref.fragment, ref.local,
                atomic=self.atomic, propagate=self.propagate_to_objects,
            )
        ]

    def writable_object(self, object_id: int, *, level: int = 0) -> int:
        """The id an edit of ``object_id`` applies to: itself, or its copy."""
        current = self.current_id(object_id, level=level)
        if not self.atomic or (level, current) in self._fresh:
            return current
        new = _rows.clone_object(self, level, current)
        self._mark_edit(level)
        return new

    def current_id(self, object_id: int, *, level: int = 0) -> int:
        """The id of the copy this session made of ``object_id``, or itself."""
        while (level, object_id) in self._clones:
            object_id = self._clones[(level, object_id)]
        return object_id

    # ------------------------------------------------------------------
    # Link edits
    # ------------------------------------------------------------------

    def edit_link(
        self,
        ref: LinkRef,
        *,
        new_endpoints: tuple[int, int] | None = None,
        new_attrs: dict[str, npt.ArrayLike] | None = None,
        atomic: bool | None = None,
        update_objects: bool = False,
    ) -> None:
        from zarr_vectors.ops.links import edit_link_in_session
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        edit_link_in_session(
            self, ref,
            new_endpoints=new_endpoints,
            new_attrs=new_attrs,
            atomic=atomic_eff,
            update_objects=update_objects,
        )

    def add_link(
        self,
        *,
        level: int,
        src: int | None = None,
        dst: int | None = None,
        chunk: ChunkCoords | None = None,
        endpoints: list[tuple[ChunkCoords, int]] | None = None,
        fragment: int | None = None,
        delta: int = 0,
        attrs: dict[str, npt.ArrayLike] | None = None,
        update_objects: bool = False,
    ) -> LinkRef:
        from zarr_vectors.ops.links import add_link_in_session
        return add_link_in_session(
            self,
            level=level, src=src, dst=dst,
            chunk=chunk, endpoints=endpoints, fragment=fragment,
            delta=delta, attrs=attrs,
            update_objects=update_objects,
        )

    def remove_link(
        self,
        ref: LinkRef,
        *,
        atomic: bool | None = None,
        update_objects: bool = False,
    ) -> None:
        from zarr_vectors.ops.links import remove_link_in_session
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        remove_link_in_session(
            self, ref, atomic=atomic_eff, update_objects=update_objects,
        )

    # Cross-chunk spellings.  ``add_link(endpoints=...)`` does the same
    # work — a link spanning chunks is not a different mechanism, only a
    # record whose endpoints carry different chunks.
    def edit_cross_chunk_link(
        self,
        ref: LinkRef,
        *,
        new_endpoints: list[tuple[ChunkCoords, int]],
        atomic: bool | None = None,
    ) -> LinkRef:
        from zarr_vectors.ops.links import edit_cross_chunk_link_in_session
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        return edit_cross_chunk_link_in_session(
            self, ref, new_endpoints=new_endpoints, atomic=atomic_eff,
        )

    def add_cross_chunk_link(
        self,
        *,
        level: int,
        endpoints: list[tuple[ChunkCoords, int]],
        delta: int = 0,
    ) -> LinkRef:
        from zarr_vectors.ops.links import add_cross_chunk_link_in_session
        return add_cross_chunk_link_in_session(
            self, level=level, endpoints=endpoints, delta=delta,
        )

    def remove_cross_chunk_link(
        self,
        ref: LinkRef,
    ) -> None:
        from zarr_vectors.ops.links import remove_cross_chunk_link_in_session
        remove_cross_chunk_link_in_session(self, ref)

    # ------------------------------------------------------------------
    # Attribute edits
    # ------------------------------------------------------------------

    def edit_attribute(self, ref: AttributeRef, value: npt.ArrayLike) -> None:
        from zarr_vectors.ops.attributes import edit_attribute_in_session
        edit_attribute_in_session(self, ref, value)

    def add_attribute(self, ref: AttributeRef, value: npt.ArrayLike) -> None:
        from zarr_vectors.ops.attributes import add_attribute_in_session
        add_attribute_in_session(self, ref, value)

    def remove_attribute(self, ref: AttributeRef) -> None:
        from zarr_vectors.ops.attributes import remove_attribute_in_session
        remove_attribute_in_session(self, ref)

    # ------------------------------------------------------------------
    # Object edits
    # ------------------------------------------------------------------

    def edit_object(
        self,
        oid: int,
        *,
        level: int = 0,
        new_manifest: list[tuple[ChunkCoords, int]] | None = None,
        atomic: bool | None = None,
    ) -> int | None:
        from zarr_vectors.ops.objects import edit_object_manifest_in_session
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        if new_manifest is None:
            raise EditError(
                "edit_object: new_manifest is required.  Per-object "
                "attribute edits go through edit_attribute(AttributeRef "
                "(scope='object', ...))."
            )
        return edit_object_manifest_in_session(
            self, oid=oid, level=level,
            new_manifest=new_manifest, atomic=atomic_eff,
        )

    def add_object(
        self,
        *,
        level: int,
        vertices: npt.ArrayLike,
        attrs: dict[str, npt.ArrayLike] | None = None,
    ) -> ObjectRef:
        from zarr_vectors.ops.objects import add_object_in_session
        return add_object_in_session(
            self, level=level, vertices=vertices, attrs=attrs,
        )

    def remove_object(
        self,
        oid: int,
        *,
        level: int = 0,
        atomic: bool | None = None,
    ) -> None:
        """Delete an object, here and at every coarser level.

        ``atomic`` is accepted for symmetry with the other edits and has no
        effect: there is nothing to copy.
        """
        from zarr_vectors.ops.objects import remove_object_in_session
        remove_object_in_session(self, oid=oid, level=level)

    # ------------------------------------------------------------------
    # Fragment edits
    # ------------------------------------------------------------------

    def edit_fragment(
        self,
        ref: FragmentRef,
        *,
        new_vertices: npt.ArrayLike,
        new_attrs: dict[str, npt.ArrayLike] | None = None,
        atomic: bool | None = None,
        propagate_to_objects: PropagateTo | None = None,
    ) -> None:
        from zarr_vectors.ops.fragments import edit_fragment_in_session
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        prop_eff = (
            self.propagate_to_objects
            if propagate_to_objects is None
            else propagate_to_objects
        )
        edit_fragment_in_session(
            self, ref,
            new_vertices=new_vertices, new_attrs=new_attrs,
            atomic=atomic_eff, propagate=prop_eff,
        )

    def add_fragment(
        self,
        *,
        level: int,
        chunk: ChunkCoords,
        vertices: npt.ArrayLike,
        attrs: dict[str, npt.ArrayLike] | None = None,
    ) -> FragmentRef:
        from zarr_vectors.ops.fragments import add_fragment_in_session
        return add_fragment_in_session(
            self, level=level, chunk=chunk, vertices=vertices, attrs=attrs,
        )

    def remove_fragment(
        self,
        ref: FragmentRef,
        *,
        atomic: bool | None = None,
        propagate_to_objects: PropagateTo | None = None,
    ) -> None:
        from zarr_vectors.ops.fragments import remove_fragment_in_session
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        prop_eff = (
            self.propagate_to_objects
            if propagate_to_objects is None
            else propagate_to_objects
        )
        remove_fragment_in_session(self, ref, atomic=atomic_eff, propagate=prop_eff)

    def split_fragment(
        self,
        ref: FragmentRef,
        *,
        row_partition,
        atomic: bool | None = None,
        propagate_to_objects: PropagateTo | None = None,
    ) -> list[FragmentRef]:
        """Physically slice ``ref`` into N fragments by row_partition.

        See [zarr_vectors/ops/fragments.py:split_fragment_in_session]
        and [zarr_vectors/ops/graph.py:partition_fragment_rows] for the
        full contract.  ``row_partition`` is either a list of N
        row-index arrays or a 1-D label array assigning each row to a
        slice.  Returns the new :class:`FragmentRef` list in slice
        order.
        """
        from zarr_vectors.ops.fragments import split_fragment_in_session
        atomic_eff = self.atomic if atomic is None else bool(atomic)
        prop_eff = (
            self.propagate_to_objects
            if propagate_to_objects is None
            else propagate_to_objects
        )
        return split_fragment_in_session(
            self, ref,
            row_partition=row_partition,
            atomic=atomic_eff, propagate=prop_eff,
        )

    # ------------------------------------------------------------------
    # Store facts
    # ------------------------------------------------------------------

    def _root_meta(self) -> Any:
        if self._meta_cache is None:
            from zarr_vectors.core.metadata import RootMetadata

            self._meta_cache = RootMetadata.from_dict(self.root.attrs.to_dict())
        return self._meta_cache

    def _chunk_shape(self, level: int) -> tuple[float, ...]:
        from zarr_vectors.core.metadata import get_level_chunk_shape
        from zarr_vectors.core.store import read_level_metadata

        return tuple(get_level_chunk_shape(
            self._root_meta(), read_level_metadata(self.root, level),
        ))

    def _position(self, pos: npt.ArrayLike) -> npt.NDArray[np.float64]:
        arr = np.asarray(pos, dtype=np.float64).reshape(-1)
        ndim = self._root_meta().sid_ndim
        if arr.size != ndim or not np.all(np.isfinite(arr)):
            raise EditError(f"a position is {ndim} finite numbers; got {arr.tolist()}")
        return arr

    def _chunk_of(
        self, level: int, pos: npt.NDArray, *, like: ChunkCoords | None = None,
    ) -> ChunkCoords:
        """The chunk key that owns ``pos``, refusing one outside the grid.

        ``like`` supplies the leading (attribute) axis of a level chunked
        by an attribute; without it such a level is refused.
        """
        from zarr_vectors.core.group import (
            _coord_to_index,
            _coords_in_bounds,
            _grid_origin,
        )
        from zarr_vectors.core.store import get_resolution_level
        from zarr_vectors.spatial.chunking import compute_chunk_coords

        shape = self._chunk_shape(level)
        cc = tuple(int(c) for c in compute_chunk_coords(pos, shape))
        node = get_resolution_level(self.root, level)._sharded_chunk_array("vertices")
        if node is not None and len(node.shape) > len(cc):
            if like is None:
                raise EditError(
                    f"level {level} is chunked by an attribute; a new vertex "
                    f"has no bin to go in"
                )
            cc = tuple(like[:len(node.shape) - len(cc)]) + cc
        if node is None:
            return cc
        origin = _grid_origin(node)
        if not _coords_in_bounds(_coord_to_index(cc, origin), node.shape):
            raise EditError(
                f"position {pos.tolist()} is in chunk {cc}, outside the "
                f"store's chunk grid (first chunk {origin or (0,) * len(cc)}, "
                f"shape {node.shape}); rewrite the store with larger bounds"
            )
        return cc

    # ------------------------------------------------------------------
    # Manifest / OID bookkeeping
    # ------------------------------------------------------------------

    def _get_manifest(self, level: int, oid: int) -> ObjectManifest:
        return _rows.get_manifest(self, level, oid)

    def _oids_referencing(
        self,
        level: int,
        chunk: ChunkCoords,
        fragment: int,
    ) -> list[int]:
        """Return the OIDs whose manifest references ``(chunk, fragment)``."""
        return _rows.owners_of(
            self, level, tuple(int(c) for c in chunk), int(fragment),
        )

    def _select_targets(
        self,
        affected_oids: list[int],
        propagate: PropagateTo,
    ) -> list[int]:
        if propagate == "all":
            return list(affected_oids)
        wanted = set(int(o) for o in propagate)
        return [oid for oid in affected_oids if oid in wanted]

    def _stage_manifest(
        self,
        level: int,
        oid: int,
        new_manifest: ObjectManifest | None,
        *,
        atomic: bool,
    ) -> None:
        """Schedule a manifest write.

        Under ``atomic=True`` allocate a new OID via the prefix-aware
        allocator and leave the original OID's manifest untouched;
        record the remap.  Under ``atomic=False`` overwrite the
        manifest at ``oid``.
        """
        new_mani: ObjectManifest = list(new_manifest or [])
        if atomic:
            new_oid = self._allocate_atomic_oid(level)
            _rows.set_manifest(self, level, new_oid, new_mani)
            self._fresh.add((level, new_oid))
            self._clone_source[(level, new_oid)] = int(oid)
            self._replaced.setdefault(level, {})[int(oid)] = new_oid
            self._report.oid_remap[int(oid)] = int(new_oid)
        else:
            _rows.set_manifest(self, level, oid, new_mani)

    def _allocate_atomic_oid(self, level: int) -> int:
        """Return the next atomic OID for ``level``.

        Without an ``oid_prefix`` this is one past the largest id and
        increments by 1 each call.  With an ``oid_prefix`` it skips to
        the next OID in the prefix's residue class so two cooperating
        sessions with disjoint prefixes never collide.
        """
        if level not in self._next_oid:
            from zarr_vectors.core.arrays import (
                object_row_count,
                read_object_id_table,
            )
            from zarr_vectors.core.store import get_resolution_level

            level_group = get_resolution_level(self.root, level)
            table = read_object_id_table(level_group)
            self._next_oid[level] = (
                int(table.max()) + 1 if table is not None and table.size
                else object_row_count(level_group)
            )
        new_oid = self._next_oid[level]
        if self.oid_prefix is not None:
            new_oid = self.oid_prefix.next_after(new_oid)
        # Sparse slots between the previous cursor and ``new_oid`` stay
        # empty (write_object_index fills them with empty manifests).
        self._next_oid[level] = new_oid + 1
        return new_oid

    # ------------------------------------------------------------------
    # Builders & touch tracking
    # ------------------------------------------------------------------

    def _check_level(self, level: int) -> None:
        """Refuse a level with octree chunks before anything is staged for it."""
        if level in self._checked_levels:
            return
        from zarr_vectors.octree_chunks.guard import refuse_octree_levels

        refuse_octree_levels(self.root, [level], "an edit")
        self._checked_levels.add(level)

    def _builder(self, level: int, chunk: ChunkCoords) -> ChunkChangeBuilder:
        key = (level, tuple(chunk))
        existing = self._builders.get(key)
        if existing is not None:
            return existing
        self._check_level(level)
        builder = ChunkChangeBuilder.from_disk(
            self.root, level, key[1], new_ids=self._row_ids,
        )
        builder.on_links_loaded = self._index_links
        self._builders[key] = builder
        return builder

    def _row_ids(self, n: int) -> npt.NDArray[np.int64]:
        start = self._next_row_id
        self._next_row_id += n
        return np.arange(start, start + n, dtype=np.int64)

    def _index_links(self, builder: ChunkChangeBuilder, cell: Any) -> None:
        handle = (builder.level, builder.chunk, cell)
        self._link_rows[handle] = sum(len(g) for g in builder.link_groups[cell])
        for level, chunk in _rows._cell_ends(self, builder, cell):
            self._link_index.setdefault((level, chunk), set()).add(handle)

    def _mark_edit(self, level: int) -> None:
        self._check_level(level)
        self._touched_levels.add(level)
        self._report.n_edits += 1
        if self.refresh_pyramid is True:
            self._write_pending()
            self._refresh_now(level)

    # ------------------------------------------------------------------
    # Flush / commit / discard
    # ------------------------------------------------------------------

    def flush(self) -> EditReport:
        """Write every pending edit to disk and (if applicable) commit.

        Returns the cumulative :class:`EditReport`.  Idempotent: calling
        ``flush`` a second time is a no-op once everything is clean.  The
        session stays usable, and later edits are written by the next
        flush.
        """
        if self._flushed and not (
            self._touched_levels or self._manifest_ops or self._object_values
            or any(b.is_dirty() for b in self._builders.values())
        ):
            return self._report

        from zarr_vectors.core.store import commit, list_resolution_levels

        touched = set(self._touched_levels)
        self._write_pending()

        # Pyramid refresh.
        if self.refresh_pyramid == "batch" and touched:
            self._refresh_now(min(touched))
        elif self.refresh_pyramid is False and touched:
            self._report.dirty_pyramid_levels = [
                lv for lv in list_resolution_levels(self.root) if lv > min(touched)
            ]

        # Commit (icechunk-only).
        self._report.snapshot_id = commit(self.root, self.message)
        self._flushed = True
        return self._report

    def _write_pending(self) -> None:
        """Write the change set to the store and start an empty one.

        A process that dies on the way leaves the store as it was, or with
        everything needed to complete the edit when it is next opened for
        writing; see :mod:`zarr_vectors.core._journal`.
        """
        from zarr_vectors.core._journal import all_or_nothing

        live = self.root
        with all_or_nothing(live) as self.root:
            try:
                self._write_changes()
            finally:
                self.root = live

        touched = self._touched_levels
        self._reset()
        self._touched_levels = touched if self.refresh_pyramid != True else set()  # noqa: E712

    def _write_changes(self) -> None:
        from contextlib import ExitStack

        from zarr_vectors.constants import FRAGMENT_ATTRIBUTES
        from zarr_vectors.core.arrays import (
            FRAGMENT_OWNER_ATTR,
            FRAGMENT_OWNER_NONE,
            FRAGMENT_OWNER_SHARED,
            create_link_attributes_array,
            create_links_array,
            write_chunk_attributes,
            write_chunk_fragment_attributes,
            write_chunk_link_attributes,
            write_chunk_links,
            write_chunk_vertices,
        )
        from zarr_vectors.core.paths import intra_offsets, link_attributes_path
        from zarr_vectors.core.store import get_resolution_level

        # Check every level about to be written before writing any.
        pending_levels = (
            {lv for lv, _ in self._builders}
            | {lv for lv, _ in self._manifest_ops}
            | self._touched_levels
        )
        for level in sorted(pending_levels):
            self._check_level(level)
        levels = {lv: get_resolution_level(self.root, lv) for lv in pending_levels}

        # The stored owner column, where a level has one, follows every
        # chunk whose fragments or manifests changed.
        owned = {
            lv for lv, group in levels.items()
            if group.array_exists(f"{FRAGMENT_ATTRIBUTES}/{FRAGMENT_OWNER_ATTR}")
        }
        stale = {k for k, b in self._builders.items() if b.vertices_dirty}
        for level, cc in sorted(stale | self._manifest_chunks):
            if level not in owned:
                continue
            builder = self._builder(level, cc)
            column = []
            for f in range(len(builder.vertex_groups)):
                held = self._oids_referencing(level, cc, f)
                column.append(
                    FRAGMENT_OWNER_NONE if not held
                    else held[0] if len(held) == 1 else FRAGMENT_OWNER_SHARED
                )
            builder.fragment_attrs[FRAGMENT_OWNER_ATTR] = np.asarray(column, np.int64)
            builder.fragment_attrs_dirty[FRAGMENT_OWNER_ATTR] = True

        # Link arrays first: a cell the family may never have held before
        # needs its array stamped with the family's policy, so the reader
        # decodes it at the right width.
        new_families: set[int] = set()
        for (level, cc), builder in self._builders.items():
            level_group = levels.get(level) or get_resolution_level(self.root, level)
            for cell in set(builder.links_dirty) | set(builder.link_attrs_dirty):
                delta, offsets = cell
                link_width, directed, store = builder.link_policy[cell]
                if offsets is None:
                    offsets = intra_offsets(len(cc), link_width)
                if not level_group.array_exists("links"):
                    new_families.add(level)
                create_links_array(
                    level_group, link_width, dtype="int64", delta=delta,
                    sid_ndim=len(cc), offsets=offsets, directed=directed,
                    store=store, exist_ok=True,
                )
                for name, groups in builder.link_attrs.get(cell, {}).items():
                    if level_group.array_exists(
                        link_attributes_path(name, delta, offsets)
                    ):
                        continue
                    create_link_attributes_array(
                        level_group, name, dtype=groups[0].dtype.name,
                        delta=delta, sid_ndim=len(cc), link_width=link_width,
                        offsets=offsets, row_shape=groups[0].shape[1:],
                    )

        # Change in each link family's row count; a record that only moves
        # or is re-pointed leaves the family's totals as they were.
        link_change: dict[tuple[int, int], int] = {}
        vertex_change: dict[int, int] = {}
        with ExitStack() as batches:
            # Fresh handles: the link arrays above may be new.
            writing = {}
            for level in sorted({lv for (lv, _), b in self._builders.items() if b.is_dirty()}):
                writing[level] = get_resolution_level(self.root, level)
                batches.enter_context(writing[level].batched_writes())
            for (level, cc), builder in self._builders.items():
                if not builder.is_dirty():
                    continue
                level_group = writing[level]
                if builder.vertices_dirty:
                    write_chunk_vertices(
                        level_group, cc, builder.vertex_groups,
                        dtype=builder.vertex_dtype,
                    )
                    vertex_change[level] = vertex_change.get(level, 0) + (
                        sum(len(g) for g in builder.vertex_groups)
                        - builder.disk_rows
                    )
                for cell in set(builder.links_dirty) | set(builder.link_attrs_dirty):
                    delta, offsets = cell
                    link_width = builder.link_policy[cell][0]
                    if builder.links_dirty.get(cell):
                        write_chunk_links(
                            level_group, cc, builder.link_groups[cell],
                            delta=delta, offsets=offsets, link_width=link_width,
                        )
                        link_change[(level, delta)] = (
                            link_change.get((level, delta), 0)
                            + sum(len(g) for g in builder.link_groups[cell])
                            - self._link_rows.get((level, cc, cell), 0)
                        )
                    for name, groups in builder.link_attrs.get(cell, {}).items():
                        write_chunk_link_attributes(
                            level_group, name, cc, groups, dtype=groups[0].dtype,
                            delta=delta, offsets=offsets, link_width=link_width,
                        )
                for name, dirty in builder.attrs_dirty.items():
                    if not dirty:
                        continue
                    write_chunk_attributes(
                        level_group, name, cc, builder.attr_groups[name],
                        dtype=builder.attr_dtype[name],
                    )
                for name, dirty in builder.fragment_attrs_dirty.items():
                    if dirty:
                        column = builder.fragment_attrs[name]
                        write_chunk_fragment_attributes(
                            level_group, name, cc, column, dtype=column.dtype,
                        )
                if (level, tuple(cc)) not in self._report.touched_chunks:
                    self._report.touched_chunks.append((level, tuple(cc)))

        # Keep each touched family's counts right.  Outside the batch so
        # a full recount sees every cell this flush wrote.
        for (level, delta), change in sorted(link_change.items()):
            if change or level in new_families:
                _count_links(get_resolution_level(self.root, level), delta, change)

        self._flush_manifest_ops()
        self._flush_object_tables()
        self._flush_level_facts(vertex_change, new_families)

    def _flush_manifest_ops(self) -> None:
        if not self._manifest_ops:
            return
        from zarr_vectors.core.arrays import patch_object_manifests
        from zarr_vectors.core.store import get_resolution_level

        sid_ndim = self._root_meta().sid_ndim

        # Group ops by level.
        from collections import defaultdict
        by_level: dict[int, dict[int, ObjectManifest]] = defaultdict(dict)
        for op in self._manifest_ops.values():
            by_level[op.level][int(op.object_id)] = list(op.new_manifest or [])

        for level, updates in by_level.items():
            level_group = get_resolution_level(self.root, level)
            # Only the rows this flush actually changed. Rebuilding the
            # whole index instead made a single-vertex edit cost the
            # object count: 3.3s and 414 MB on a 400,000-object store,
            # for one changed row.
            patch_object_manifests(level_group, updates, sid_ndim)

    def _flush_object_tables(self) -> None:
        """Object attributes and group memberships of new and removed ids."""
        from zarr_vectors.constants import GROUPS, OBJECT_ATTRIBUTES
        from zarr_vectors.core.arrays import (
            object_ids_for_rows,
            object_row_count,
            object_rows_for_ids,
            read_all_groupings,
            read_object_attribute_present_mask,
            read_object_attributes,
            write_groupings,
            write_object_attributes,
        )
        from zarr_vectors.core.store import get_resolution_level

        levels = (
            {lv for lv, _ in self._manifest_ops}
            | {lv for lv, _ in self._object_values}
            | set(self._removed)
        )
        for level in sorted(levels):
            level_group = get_resolution_level(self.root, level)
            names = (
                list(level_group[OBJECT_ATTRIBUTES].children())
                if level_group.array_exists(OBJECT_ATTRIBUTES) else []
            )
            n_rows = object_row_count(level_group)
            for name in names:
                node = level_group.zarr_group[f"{OBJECT_ATTRIBUTES}/{name}"]
                length = int(node.shape[0])
                if length < n_rows:
                    # A row for each appended object: its source's value
                    # for a copy, the column's fill otherwise.
                    block = np.full(
                        (n_rows - length, *node.shape[1:]), node.fill_value, node.dtype,
                    )
                    ids = object_ids_for_rows(level_group, range(length, n_rows))
                    for i, oid in enumerate(ids.tolist()):
                        source = self._clone_source.get((level, oid))
                        if source is None:
                            continue
                        _found, rows = object_rows_for_ids(level_group, [source])
                        if rows.size and rows[0] < length:
                            block[i] = node[int(rows[0])]
                    write_object_attributes(
                        level_group, name, block, mode="append", at=length,
                    )
                values = self._object_values.get((level, name))
                if values:
                    level_group = get_resolution_level(self.root, level)
                    arr = np.array(read_object_attributes(level_group, name))
                    mask = read_object_attribute_present_mask(level_group, name)
                    for oid, value in values.items():
                        _found, rows = object_rows_for_ids(level_group, [oid])
                        arr[rows[0]] = value
                        if mask is not None:
                            mask[rows[0]] = 1
                    write_object_attributes(level_group, name, arr, present_mask=mask)

            removed = self._removed.get(level, set())
            replaced = self._replaced.get(level, {})
            if (removed or replaced) and level_group.array_exists(GROUPS):
                groups = {}
                changed = False
                for gid, members in enumerate(read_all_groupings(level_group)):
                    hit = any(m in members for m in (*removed, *replaced))
                    changed |= hit
                    groups[gid] = [
                        replaced.get(m, m) for m in members if m not in removed
                    ] if hit else members
                if changed:
                    write_groupings(level_group, groups)

    def _flush_level_facts(
        self, vertex_change: dict[int, int], new_families: set[int],
    ) -> None:
        """Vertex counts, the store's bounds and each level's array list."""
        from zarr_vectors.core.store import (
            get_resolution_level,
            update_level_metadata,
        )

        for level, change in vertex_change.items():
            level_group = get_resolution_level(self.root, level)
            count = (level_group.attrs.to_dict().get("zarr_vectors") or {}).get(
                "vertex_count",
            )
            if change and count is not None and count + change >= 0:
                update_level_metadata(level_group, vertex_count=count + change)
        for level in new_families:
            from zarr_vectors.building import refresh_arrays_present

            refresh_arrays_present(get_resolution_level(self.root, level))
        if not self._new_points:
            return
        block = dict(self.root.attrs.to_dict().get("zarr_vectors", {}))
        bounds = block.get("bounds")
        if not bounds:
            return
        points = np.stack(self._new_points)
        low = np.minimum(bounds[0], points.min(axis=0)).tolist()
        high = np.maximum(bounds[1], points.max(axis=0)).tolist()
        if [low, high] != [list(bounds[0]), list(bounds[1])]:
            block["bounds"] = [low, high]
            self.root.attrs.update({"zarr_vectors": block})

    def _refresh_now(self, source_level: int) -> None:
        from zarr_vectors.ops.refresh import rebuild_pyramid_from_level
        rebuild_pyramid_from_level(self.root, source_level)

    def _discard(self) -> None:
        from zarr_vectors.core.store import discard_changes
        discard_changes(self.root)
        self._reset()
        self._flushed = True


# ======================================================================
# Free-function wrappers
# ======================================================================

def edit_vertex(
    root: Group,
    ref: VertexRef,
    *,
    new_pos: npt.ArrayLike | None = None,
    new_attrs: dict[str, npt.ArrayLike] | None = None,
    atomic: bool = True,
    propagate_to_objects: PropagateTo = "all",
    message: str = "edit_vertex",
) -> EditReport:
    """Edit one vertex; immediately flush and (if applicable) commit.

    No pyramid refresh — call :func:`zarr_vectors.ops.refresh.
    rebuild_pyramid_from_level` if you need the coarser levels to track.
    """
    with EditSession(
        root,
        atomic=atomic,
        refresh_pyramid=False,
        propagate_to_objects=propagate_to_objects,
        message=message,
    ) as ed:
        ed.edit_vertex(
            ref,
            new_pos=new_pos,
            new_attrs=new_attrs,
        )
    return ed.report


def add_vertex(
    root: Group,
    *,
    level: int,
    pos: npt.ArrayLike,
    attrs: dict[str, npt.ArrayLike] | None = None,
    object_id: int | None = None,
    message: str = "add_vertex",
) -> tuple[VertexRef, EditReport]:
    """Append a new single-row fragment containing ``pos``."""
    with EditSession(
        root, atomic=True, refresh_pyramid=False, message=message,
    ) as ed:
        ref = ed.add_vertex(
            level=level, pos=pos, attrs=attrs, object_id=object_id,
        )
    return ref, ed.report


def remove_vertex(
    root: Group,
    ref: VertexRef,
    *,
    atomic: bool = True,
    propagate_to_objects: PropagateTo = "all",
    message: str = "remove_vertex",
) -> EditReport:
    """Remove one vertex; see :meth:`EditSession.remove_vertex`."""
    with EditSession(
        root,
        atomic=atomic,
        refresh_pyramid=False,
        propagate_to_objects=propagate_to_objects,
        message=message,
    ) as ed:
        ed.remove_vertex(ref)
    return ed.report


def edit_link(
    root: Group,
    ref: LinkRef,
    *,
    new_endpoints: tuple[int, int] | None = None,
    new_attrs: dict[str, npt.ArrayLike] | None = None,
    atomic: bool = True,
    update_objects: bool = False,
    message: str = "edit_link",
) -> EditReport:
    with EditSession(root, atomic=atomic, refresh_pyramid=False, message=message) as ed:
        ed.edit_link(
            ref,
            new_endpoints=new_endpoints,
            new_attrs=new_attrs,
            update_objects=update_objects,
        )
    return ed.report


def add_link(
    root: Group,
    *,
    level: int,
    src: int | None = None,
    dst: int | None = None,
    chunk: ChunkCoords | None = None,
    endpoints: list[tuple[ChunkCoords, int]] | None = None,
    fragment: int | None = None,
    delta: int = 0,
    attrs: dict[str, npt.ArrayLike] | None = None,
    update_objects: bool = False,
    atomic: bool = True,
    message: str = "add_link",
) -> tuple[LinkRef, EditReport]:
    with EditSession(root, atomic=atomic, refresh_pyramid=False, message=message) as ed:
        ref = ed.add_link(
            level=level, src=src, dst=dst, chunk=chunk,
            endpoints=endpoints, fragment=fragment, delta=delta, attrs=attrs,
            update_objects=update_objects,
        )
    return ref, ed.report


def remove_link(
    root: Group,
    ref: LinkRef,
    *,
    atomic: bool = True,
    update_objects: bool = False,
    message: str = "remove_link",
) -> EditReport:
    with EditSession(root, atomic=atomic, refresh_pyramid=False, message=message) as ed:
        ed.remove_link(ref, update_objects=update_objects)
    return ed.report


def add_cross_chunk_link(
    root: Group,
    *,
    level: int,
    endpoints: list[tuple[ChunkCoords, int]],
    delta: int = 0,
    message: str = "add_cross_chunk_link",
) -> tuple[LinkRef, EditReport]:
    """Append a link from full ``(chunk, vertex_index)`` endpoints.

    Equivalent to ``add_link(endpoints=...)``: endpoints spanning chunks
    are not a separate storage path, they merely route to a non-zero
    offsets cell.
    """
    with EditSession(root, atomic=True, refresh_pyramid=False, message=message) as ed:
        ref = ed.add_cross_chunk_link(level=level, endpoints=endpoints, delta=delta)
    return ref, ed.report


def remove_cross_chunk_link(
    root: Group,
    ref: LinkRef,
    *,
    message: str = "remove_cross_chunk_link",
) -> EditReport:
    """Drop a link by ref.  Equivalent to ``remove_link``."""
    with EditSession(root, atomic=True, refresh_pyramid=False, message=message) as ed:
        ed.remove_cross_chunk_link(ref)
    return ed.report


def edit_attribute(
    root: Group,
    ref: AttributeRef,
    value: npt.ArrayLike,
    *,
    message: str = "edit_attribute",
) -> EditReport:
    with EditSession(root, atomic=True, refresh_pyramid=False, message=message) as ed:
        ed.edit_attribute(ref, value)
    return ed.report


def add_attribute(
    root: Group,
    ref: AttributeRef,
    value: npt.ArrayLike,
    *,
    message: str = "add_attribute",
) -> EditReport:
    with EditSession(root, atomic=True, refresh_pyramid=False, message=message) as ed:
        ed.add_attribute(ref, value)
    return ed.report


def remove_attribute(
    root: Group,
    ref: AttributeRef,
    *,
    message: str = "remove_attribute",
) -> EditReport:
    with EditSession(root, atomic=True, refresh_pyramid=False, message=message) as ed:
        ed.remove_attribute(ref)
    return ed.report


def edit_object(
    root: Group,
    oid: int,
    *,
    level: int = 0,
    new_manifest: list[tuple[ChunkCoords, int]] | None = None,
    atomic: bool = True,
    message: str = "edit_object",
) -> EditReport:
    with EditSession(root, atomic=atomic, refresh_pyramid=False, message=message) as ed:
        ed.edit_object(oid, level=level, new_manifest=new_manifest)
    return ed.report


def add_object(
    root: Group,
    *,
    level: int,
    vertices: npt.ArrayLike,
    attrs: dict[str, npt.ArrayLike] | None = None,
    message: str = "add_object",
) -> tuple[ObjectRef, EditReport]:
    with EditSession(root, atomic=True, refresh_pyramid=False, message=message) as ed:
        ref = ed.add_object(level=level, vertices=vertices, attrs=attrs)
    return ref, ed.report


def remove_object(
    root: Group,
    oid: int,
    *,
    level: int = 0,
    atomic: bool = True,
    message: str = "remove_object",
) -> EditReport:
    with EditSession(root, atomic=atomic, refresh_pyramid=False, message=message) as ed:
        ed.remove_object(oid, level=level)
    return ed.report


def edit_fragment(
    root: Group,
    ref: FragmentRef,
    *,
    new_vertices: npt.ArrayLike,
    new_attrs: dict[str, npt.ArrayLike] | None = None,
    atomic: bool = True,
    message: str = "edit_fragment",
) -> EditReport:
    with EditSession(root, atomic=atomic, refresh_pyramid=False, message=message) as ed:
        ed.edit_fragment(ref, new_vertices=new_vertices, new_attrs=new_attrs)
    return ed.report


def add_fragment(
    root: Group,
    *,
    level: int,
    chunk: ChunkCoords,
    vertices: npt.ArrayLike,
    attrs: dict[str, npt.ArrayLike] | None = None,
    message: str = "add_fragment",
) -> tuple[FragmentRef, EditReport]:
    with EditSession(root, atomic=True, refresh_pyramid=False, message=message) as ed:
        ref = ed.add_fragment(level=level, chunk=chunk, vertices=vertices, attrs=attrs)
    return ref, ed.report


def remove_fragment(
    root: Group,
    ref: FragmentRef,
    *,
    atomic: bool = True,
    message: str = "remove_fragment",
) -> EditReport:
    with EditSession(root, atomic=atomic, refresh_pyramid=False, message=message) as ed:
        ed.remove_fragment(ref)
    return ed.report


def split_fragment(
    root: Group,
    ref: FragmentRef,
    *,
    row_partition,
    atomic: bool = True,
    propagate_to_objects: PropagateTo = "all",
    message: str = "split_fragment",
) -> tuple[list[FragmentRef], EditReport]:
    """Physically slice ``ref`` into N fragments by ``row_partition``.

    See ``EditSession.split_fragment`` for the contract.  Returns
    ``(new_refs, report)`` where ``new_refs`` is the list of
    :class:`FragmentRef` objects in slice order.
    """
    with EditSession(
        root, atomic=atomic, refresh_pyramid=False,
        propagate_to_objects=propagate_to_objects, message=message,
    ) as ed:
        new_refs = ed.split_fragment(
            ref, row_partition=row_partition,
        )
    return new_refs, ed.report


# ======================================================================
# Internal helpers
# ======================================================================

def _count_links(level_group: Group, delta: int, change: int) -> None:
    """Add ``change`` records to a link family's recorded counts.

    Reading every cell to recount costs far more than the edit, so that is
    kept for a family that has no counts yet.  Edits refuse ``duplicate``
    families, so logical and physical counts move together.
    """
    from zarr_vectors.core.arrays import finalize_links
    from zarr_vectors.core.paths import links_group_path

    family = links_group_path(delta)
    meta = level_group.read_array_meta(family) or {}
    if "num_links" not in meta or "num_physical_records" not in meta:
        finalize_links(level_group, delta=delta)
        return
    meta["num_links"] = int(meta["num_links"]) + change
    meta["num_physical_records"] = int(meta["num_physical_records"]) + change
    level_group.write_array_meta(family, meta)


def _coerce_oid_prefix(
    spec: OidPrefix | tuple[str, int] | tuple[int, int] | None,
) -> OidPrefix | None:
    """Accept the three constructor shapes for ``oid_prefix=``."""
    if spec is None or isinstance(spec, OidPrefix):
        return spec
    if isinstance(spec, tuple) and len(spec) == 2:
        first, modulus = spec
        if isinstance(first, str):
            return OidPrefix.from_name(first, int(modulus))
        if isinstance(first, int):
            return OidPrefix(residue=int(first), modulus=int(modulus))
    raise EditError(
        f"oid_prefix must be OidPrefix, (name, k), (residue, k), or None; "
        f"got {spec!r}"
    )
