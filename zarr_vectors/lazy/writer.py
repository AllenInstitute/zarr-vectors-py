"""ZVWriter — lazy / async mutation handle for a single ``ZVLevel``.

Adds the write-back surface the algorithms package needs:

* :meth:`add_attribute` (Tier A) — write a per-vertex attribute array
  aligned with the level's existing vertices, without rewriting the
  vertex data.
* :meth:`add_node_attribute`, :meth:`add_face_attribute`,
  :meth:`add_object_attribute` — siblings for the analogous result
  types.
* :meth:`append_vertices` — true incremental append (Step 7).
* :meth:`commit` / :meth:`compact` — pending-sidecar lifecycle.

Each public method has both an async and a sync mirror.  The async
methods drive the zarr store's async I/O directly; the sync mirrors run
them to completion with zarr's :func:`~zarr.core.sync.sync`, on this
module's own background event loop (:func:`_writer_loop`), not zarr's.
``asyncio.run`` is deliberately *not* used: it raises when called from
inside a running event loop, which rules out every embedded/browser host.

Why not zarr's loop: the methods fan work out with
:func:`asyncio.to_thread`, which uses the running loop's default thread
pool, and every storage call inside that work is itself a zarr ``sync()``
that needs a thread from *zarr's* pool.  On zarr's loop those are one
pool, so once there are as many chunk keys as threads, every thread
waits on a storage call that no free thread can run: a permanent hang.
On a loop of our own the two pools differ, which is the same asymmetry
that keeps the async methods safe when a caller awaits them on theirs.

v1 is **single-writer-only**.  Concurrent writers against the same
level can race on object_index sidecar batch numbering; documented
loudly and not protected at runtime.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from zarr_vectors.constants import VERTEX_ATTRIBUTES, VERTEX_FRAGMENTS, VERTICES
from zarr_vectors.core._zarr_compat import sync
from zarr_vectors.core.arrays import (
    _chunk_key,
    _maybe_batched_reads,
    create_attribute_array,
    list_chunk_keys,
    object_count,
    patch_object_manifests,
    read_all_object_manifests,
    read_chunk_attributes,
    read_chunk_vertices,
    vertices_dtype,
    write_chunk_attributes,
    write_chunk_vertices,
)
from zarr_vectors.exceptions import ArrayError, DamagedDataError, ZVDeprecationWarning
from zarr_vectors.spatial.boundary import chunk_local_to_global_offsets
from zarr_vectors.spatial.chunking import assign_chunks
from zarr_vectors.typing import ChunkCoords, ObjectManifest

if TYPE_CHECKING:
    from zarr_vectors.lazy.level import ZVLevel


_LOOP: asyncio.AbstractEventLoop | None = None
_LOOP_LOCK = threading.Lock()


def _writer_loop() -> asyncio.AbstractEventLoop:
    """The event loop the ``*_sync`` mirrors run on, started on first use.

    Not zarr's: ``to_thread`` fan-out on zarr's loop can take every thread
    its nested ``sync()`` storage calls wait for, and hang.
    """
    global _LOOP
    if _LOOP is None:
        with _LOOP_LOCK:
            if _LOOP is None:
                loop = asyncio.new_event_loop()
                threading.Thread(
                    target=loop.run_forever, name="zv_writer_loop", daemon=True,
                ).start()
                _LOOP = loop
    return _LOOP


def _reset_writer_loop_after_fork() -> None:
    """A forked child inherits the loop object but not its thread."""
    global _LOOP, _LOOP_LOCK
    _LOOP = None
    _LOOP_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_writer_loop_after_fork)


def _run(coro):
    """Run ``coro`` to completion on :func:`_writer_loop`."""
    return sync(coro, loop=_writer_loop())


class ZVWriter:
    """Mutation handle for one :class:`ZVLevel`.

    Acquire one via ``zv[0].writer()``.  Holds a reference to the
    level's :class:`Group` so all mutations go through the same backend
    the reader uses.

    Usage::

        # Async — recommended for cloud stores
        async with zv[0].writer() as w:
            await w.add_attribute("normal", normals)

        # Sync — convenient for scripts
        with zv[0].writer() as w:
            w.add_attribute_sync("normal", normals)
    """

    def __init__(self, level: ZVLevel) -> None:
        import warnings

        warnings.warn(
            "ZVWriter is superseded by Dataset.add_* for creating geometry "
            "and Dataset.editing() for per-element edits. Note that "
            "add_node_attribute_sync / add_face_attribute_sync have NO "
            "replacement on Dataset -- a bulk per-vertex attribute column is "
            "not an edit -- so use "
            "zarr_vectors.building.write_chunk_attributes, chunk by chunk, "
            "for per-vertex columns and write_link_attributes for per-face ones.",
            ZVDeprecationWarning,
            stacklevel=2,
        )
        self._level = level
        self._group = level._group
        # Every mutation below addresses uniform cells, which an octree level lacks.
        from zarr_vectors.octree_chunks.guard import refuse_octree_write

        refuse_octree_write(self._group, "ZVWriter")
        self._committed = False
        # Manifests staged by ``append_vertices`` and flushed by
        # ``commit`` as a pending sidecar batch.
        self._pending_manifests: dict[int, ObjectManifest] = {}
        self._pending_sid_ndim: int | None = None

    # ---------------- context manager -----------------------------------

    async def __aenter__(self) -> ZVWriter:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if exc is None:
            await self.commit()

    def __enter__(self) -> ZVWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is None:
            self.commit_sync()

    # ---------------- Tier A: post-hoc attribute writes -----------------

    async def add_attribute(
        self,
        name: str,
        values: npt.NDArray,
        *,
        dtype: str | np.dtype | None = None,
    ) -> None:
        """Write a per-vertex attribute aligned with this level's vertices.

        Splits ``values`` by chunk using the existing vertex-count
        sidecars (Tier E) and writes one
        ``attributes/<name>/<chunk_key>`` per chunk.  No vertex data is
        re-encoded.

        Args:
            name: Attribute name.  Stored under ``attributes/<name>/``.
            values: ``(N,)`` or ``(N, C)`` array of length equal to the
                level's total vertex count.
            dtype: Override the on-disk dtype (default: ``values.dtype``).
        """
        await self._write_per_vertex_attribute(
            subpath="vertex_attributes", name=name, values=values, dtype=dtype,
        )

    async def add_node_attribute(
        self,
        name: str,
        values: npt.NDArray,
        *,
        dtype: str | np.dtype | None = None,
    ) -> None:
        """Per-node attribute on a graph / skeleton level.

        Identical semantics to :meth:`add_attribute` — nodes are the
        graph's vertices.  Provided as an ergonomic alias for code that
        reads more naturally with the graph terminology.
        """
        await self.add_attribute(name, values, dtype=dtype)

    async def add_face_attribute(
        self,
        name: str,
        values: npt.NDArray,
        *,
        dtype: str | np.dtype | None = None,
    ) -> None:
        """Per-face attribute on a mesh level.

        A face is a ``link_width=3`` record of the ``links/0/`` family, so
        its attribute is stored where every per-record attribute is, in
        ``link_attributes/<name>/0/<offsets>/`` -- the same layout
        :func:`~zarr_vectors.types.graphs.write_graph` writes for
        ``link_attributes=``.  Read it back with
        :func:`~zarr_vectors.core.arrays.read_link_attributes`.

        ``values`` holds one row per face (intra-chunk and cross-chunk
        alike), in the order :func:`~zarr_vectors.core.arrays.read_links`
        returns the records for ``delta=0``.  A ``store="duplicate"``
        family is refused (its rows cannot be aligned without the link
        writer's partition).
        """
        await self._write_per_face_attribute(
            name=name, values=values, dtype=dtype,
        )

    async def add_object_attribute(
        self,
        name: str,
        values: npt.NDArray,
        *,
        dtype: str | np.dtype | None = None,
    ) -> None:
        """Per-object attribute, length equal to ``num_objects``.

        Writes the dense ``(O,) | (O, C)`` array to
        ``object_attributes/<name>/data``.
        """
        from zarr_vectors.core.arrays import (
            create_object_attributes_array,
            write_object_attributes,
        )

        arr = np.asarray(values)
        if dtype is not None:
            arr = arr.astype(np.dtype(dtype), copy=False)
        await asyncio.to_thread(
            create_object_attributes_array, self._group, name,
        )
        await asyncio.to_thread(
            write_object_attributes, self._group, name, arr,
        )

    # ---------------- internal helpers ----------------------------------

    async def _write_per_vertex_attribute(
        self,
        *,
        subpath: str,
        name: str,
        values: npt.NDArray,
        dtype: str | np.dtype | None,
    ) -> None:
        arr = np.asarray(values)
        if dtype is not None:
            arr = arr.astype(np.dtype(dtype), copy=False)
        if arr.ndim < 1:
            raise ArrayError(
                f"attribute values must be at least 1D; got shape {arr.shape}"
            )

        ndim = self._level._root_meta.sid_ndim
        group = self._group

        def _layout():
            """The offset table and every chunk's fragment sizes.

            All the reading happens here, in one thread under one
            prefetch, before the fan-out below.  Reading inside the
            fan-out opened a one-cell prefetch per task, and those raced
            on the level's one prefetch slot.  The sizes are read at the
            dtype the level declares: a float64 cell read as float32
            decodes to twice its row count, and every attribute row after
            it lands against the wrong vertex.
            """
            keys = [_chunk_key(cc) for cc in list_chunk_keys(group, VERTICES)]
            vdtype = vertices_dtype(group)
            with _maybe_batched_reads(
                group, [(VERTICES, keys), (VERTEX_FRAGMENTS, keys)],
            ):
                offsets, chunk_keys, total = chunk_local_to_global_offsets(group)
                sizes = {
                    cc: [len(g) for g in read_chunk_vertices(group, cc, vdtype, ndim)]
                    for cc in chunk_keys
                }
            return offsets, chunk_keys, total, sizes

        offsets, chunk_keys, total, chunk_sizes = await asyncio.to_thread(_layout)
        if arr.shape[0] != total:
            raise ArrayError(
                f"add_attribute({name!r}): values length {arr.shape[0]} "
                f"!= level vertex count {total}"
            )

        def _write_all() -> None:
            # Allocated once, before the writes: the target is one
            # grid-shaped vlen array, and every cell write goes into it.
            path = f"{subpath}/{name}"
            if subpath == "vertex_attributes":
                ncols = 1 if arr.ndim == 1 else int(np.prod(arr.shape[1:]))
                want = (arr.dtype.name, [] if ncols == 1 else [ncols])
                meta = group.read_array_meta(path) if group.array_exists(path) else None
                if meta is not None and (meta.get("dtype"), meta.get("row_shape")) != want:
                    group.delete_subtree(path)  # every row is replaced below
                create_attribute_array(group, name, dtype=arr.dtype.name, ncols=ncols)
            else:
                _ensure_chunk_array(group, path)
            with _queued_writes(group):
                for cc in chunk_keys:
                    start = offsets[cc]
                    sizes = chunk_sizes[cc]
                    chunk_total = sum(sizes)
                    if chunk_total == 0:
                        continue
                    chunk_values = arr[start:start + chunk_total]
                    # Split into groups aligned with the chunk's fragments.
                    attr_groups: list[npt.NDArray] = []
                    cursor = 0
                    for s in sizes:
                        attr_groups.append(chunk_values[cursor:cursor + s])
                        cursor += s
                    # record_presence=False: the manifest is rebuilt once,
                    # below.  A non-default subpath (e.g. face attributes)
                    # has its own array name.
                    if subpath == "vertex_attributes":
                        write_chunk_attributes(
                            group, name, cc, attr_groups, arr.dtype,
                            record_presence=False,
                        )
                    else:
                        _write_custom_subpath(
                            group, subpath, name, cc, attr_groups, arr.dtype,
                        )

        await asyncio.to_thread(_write_all)

        # Rebuild the presence manifest the writes skipped, in one listing.
        await asyncio.to_thread(
            self._group.derive_nonempty_chunks, f"{subpath}/{name}",
        )

        # Make sure the level metadata advertises the new array.  The
        # FAMILY, not "<family>/<name>": every other writer in core records
        # the family and every reader gates on it, so the per-name entry
        # this used to add was read by nothing at all.
        await asyncio.to_thread(self._touch_arrays_present, subpath)

    async def _write_per_face_attribute(
        self,
        *,
        name: str,
        values: npt.NDArray,
        dtype: str | np.dtype | None,
    ) -> None:
        # A mesh face is a ``link_width=3`` record of the ``links/0/``
        # family, and per-record data lives in the parallel
        # ``link_attributes/<name>/0/<offsets>/`` arrays -- the layout
        # ``write_graph(link_attributes=...)`` writes and
        # ``read_link_attributes`` reads.  This used to write a
        # ``face_attributes/<name>`` tree instead: no reader knew it, and
        # it was created as a group, so the first cell write raised.
        from zarr_vectors.core.arrays import read_links, write_link_attributes
        from zarr_vectors.core.paths import links_group_path

        arr = np.asarray(values)
        if dtype is not None:
            arr = arr.astype(np.dtype(dtype), copy=False)
        if arr.ndim < 1:
            raise ArrayError(
                f"face attribute values must be at least 1D; got shape {arr.shape}"
            )
        group = self._group

        def _write() -> None:
            fam_meta = group.read_array_meta(links_group_path(0)) or {}
            if not fam_meta:
                raise ArrayError(
                    f"add_face_attribute({name!r}): level has no links/0 "
                    f"family (no faces to attach values to)"
                )
            num_links = fam_meta.get("num_links")
            if num_links is None:
                num_links = len(read_links(group, delta=0))
            num_links = int(num_links)
            if arr.shape[0] != num_links:
                raise ArrayError(
                    f"add_face_attribute({name!r}): values length "
                    f"{arr.shape[0]} != face count {num_links}"
                )
            write_link_attributes(group, name, arr, num_links=num_links, delta=0)

        await asyncio.to_thread(_write)
        await asyncio.to_thread(self._touch_arrays_present, "link_attributes")

    def _touch_arrays_present(self, entry: str) -> None:
        """Add ``entry`` to the level's ``arrays_present`` if missing."""
        attrs = self._group.attrs.to_dict()
        lv = dict(attrs.get("zarr_vectors", {}))
        lv.setdefault("kind", "level")
        ap = list(lv.get("arrays_present", []))
        if entry not in ap:
            ap.append(entry)
            lv["arrays_present"] = ap
            self._group.attrs.update({"zarr_vectors": lv})

    # ---------------- true append ---------------------------------------

    async def append_vertices(
        self,
        positions: npt.NDArray,
        *,
        object_ids: npt.NDArray | None = None,
        dtype: str | np.dtype | None = None,
        chunk_attribute: npt.ArrayLike | None = None,
        vertex_attributes: Mapping[str, npt.ArrayLike] | None = None,
    ) -> dict:
        """Append new vertices (and new objects) to this level.

        Routes each vertex to its spatial chunk, reads the existing
        chunk data, appends one fragment per new object, and
        rewrites the chunks in one batch (each shard is written once).

        Per-object manifest entries are staged in memory and flushed to
        a pending sidecar by :meth:`commit`.

        Args:
            positions: ``(N, D)`` array of new vertex positions.
            object_ids: ``(N,)`` integer object IDs for each new vertex.
                IDs must be ``>=`` the current ``num_objects`` (no
                conflict with existing objects).  Defaults to a
                contiguous range starting at the current count.
            dtype: Vertex dtype.  Defaults to the level's recorded dtype.
            chunk_attribute: ``(N,)`` per-vertex values of the level's
                ``chunk_attribute_name``.  Required on an attribute-chunked
                level (it picks each vertex's leading bin) and refused on
                any other.  Every value must already be one of the
                level's ``chunk_attribute_values``: a new value would need
                a new bin, which an append cannot add.
            vertex_attributes: ``{name: (N,) or (N, C)}`` values for the
                new vertices, one entry for **every** per-vertex attribute
                the level already has (no more, no fewer), so the
                attribute arrays stay aligned with ``vertices``.  Values
                are cast to each attribute's stored dtype; a cast that
                would change kind (e.g. float to int) raises.

        Returns:
            Summary dict with ``vertices_added``, ``new_objects``,
            ``chunks_touched``.
        """
        positions = np.asarray(positions)
        if positions.ndim != 2:
            raise ArrayError(
                f"positions must be (N, D), got shape {positions.shape}"
            )
        n_new, ndim = positions.shape
        if n_new == 0:
            return {"vertices_added": 0, "new_objects": 0, "chunks_touched": 0}

        root_meta = self._level._root_meta
        if ndim != root_meta.sid_ndim:
            raise ArrayError(
                f"position ndim {ndim} != store sid_ndim {root_meta.sid_ndim}"
            )
        if dtype is None:
            try:
                vmeta = self._group.read_array_meta("vertices")
                dtype = np.dtype(vmeta.get("dtype", "float32"))
            except DamagedDataError:
                raise
            except Exception:
                dtype = np.float32
        dtype = np.dtype(dtype)
        positions = positions.astype(dtype, copy=False)

        # Resolve object_ids; default = append after existing num_objects.
        existing_num = await asyncio.to_thread(self._current_num_objects)
        if object_ids is None:
            object_ids = np.arange(
                existing_num, existing_num + n_new, dtype=np.int64,
            )
        else:
            object_ids = np.asarray(object_ids, dtype=np.int64)
            if object_ids.shape != (n_new,):
                raise ArrayError(
                    f"object_ids shape {object_ids.shape} != (N,) = ({n_new},)"
                )
            if int(object_ids.min()) < existing_num:
                raise ArrayError(
                    f"object_ids overlap existing objects "
                    f"(min={int(object_ids.min())}, existing_num={existing_num})"
                )

        # Leading attribute bin per vertex, or None on a spatial level.
        # Resolved before anything is written so a bad call leaves the
        # level untouched.
        bins = self._append_bins(chunk_attribute, n_new, ndim)
        new_attrs = await asyncio.to_thread(
            self._append_attribute_values, vertex_attributes, n_new,
        )

        # Spatial assignment (per-vertex → chunk), on the LEVEL's grid
        # (a level may override the root chunk_shape).  On an
        # attribute-chunked level every key leads with the bin, as the
        # level's arrays do.
        chunk_shape = tuple(self._level.chunk_shape)
        if bins is None:
            chunk_assignments = await asyncio.to_thread(
                assign_chunks, positions, chunk_shape,
            )
        else:
            chunk_assignments = {}
            for b in np.unique(bins):
                sel = np.flatnonzero(bins == b)
                spatial = await asyncio.to_thread(
                    assign_chunks, positions[sel], chunk_shape,
                )
                for cc, idx in spatial.items():
                    chunk_assignments[(int(b), *cc)] = sel[idx]

        # Read every touched chunk's existing groups first, in one thread
        # under one prefetch (a new chunk reads as empty).  Reading inside
        # the fan-out below opened a one-cell prefetch per task, and those
        # raced on the level's one prefetch slot.
        def _read_existing() -> tuple[
            dict[ChunkCoords, list[npt.NDArray]],
            dict[str, dict[ChunkCoords, list[npt.NDArray]]],
        ]:
            keys = [_chunk_key(cc) for cc in chunk_assignments]
            plan = [(VERTICES, keys), (VERTEX_FRAGMENTS, keys)]
            plan += [(f"{VERTEX_ATTRIBUTES}/{n}", keys) for n in new_attrs]
            with _maybe_batched_reads(self._group, plan):
                verts = {
                    cc: _safe_read_chunk_vertices(self._group, cc, dtype, ndim)
                    for cc in chunk_assignments
                }
                attrs: dict[str, dict[ChunkCoords, list[npt.NDArray]]] = {}
                for name, (adtype, ncols, _vals) in new_attrs.items():
                    per_cc = attrs[name] = {}
                    for cc, groups in verts.items():
                        if not groups:
                            per_cc[cc] = []
                            continue
                        try:
                            got = read_chunk_attributes(
                                self._group, name, cc, adtype, ncols,
                            )
                        except ArrayError as e:
                            raise ArrayError(
                                f"append_vertices: cannot read existing "
                                f"attribute {name!r} in chunk {cc}: {e}"
                            ) from e
                        if [len(g) for g in got] != [len(g) for g in groups]:
                            raise ArrayError(
                                f"append_vertices: attribute {name!r} in "
                                f"chunk {cc} is not aligned with its vertices"
                            )
                        per_cc[cc] = got
            return verts, attrs

        # Every read (and every check) happens here, before any write.
        existing, existing_attrs = await asyncio.to_thread(_read_existing)

        # Rewrite each touched chunk.  Each chunk gets one new vertex
        # group per **unique** object id present in the chunk; an
        # object whose vertices span multiple chunks gets multiple
        # manifest entries.
        results: dict[ChunkCoords, dict[int, int]] = {}  # cc → {oid: fragment_idx_added}

        def _rmw_chunk(cc: ChunkCoords, indices) -> None:
            sub_positions = positions[indices]
            sub_oids = object_ids[indices]

            existing_groups = existing[cc]
            existing_count = len(existing_groups)

            # Append one new fragment per unique object in this chunk.
            chunk_assignments_per_oid: dict[int, int] = {}
            new_groups: list[npt.NDArray] = []
            new_attr_groups: dict[str, list[npt.NDArray]] = {
                n: [] for n in new_attrs
            }
            for new_oid in np.unique(sub_oids):
                mask = sub_oids == new_oid
                new_groups.append(sub_positions[mask])
                for n, (_dt, _nc, vals) in new_attrs.items():
                    new_attr_groups[n].append(vals[indices][mask])
                chunk_assignments_per_oid[int(new_oid)] = (
                    existing_count + len(new_groups) - 1
                )

            all_groups = existing_groups + new_groups
            # record_presence=False: the manifests are rebuilt once, below.
            write_chunk_vertices(
                self._group, cc, all_groups, dtype, record_presence=False,
            )
            # Same fragment order as the vertices: existing, then new.
            for n, (adtype, _nc, _vals) in new_attrs.items():
                write_chunk_attributes(
                    self._group, n, cc,
                    existing_attrs[n][cc] + new_attr_groups[n], adtype,
                    record_presence=False,
                )
            results[cc] = chunk_assignments_per_oid

        def _write_chunks() -> None:
            with _queued_writes(self._group):
                for cc, idxs in chunk_assignments.items():
                    _rmw_chunk(cc, idxs)

        await asyncio.to_thread(_write_chunks)

        for _arr in (
            VERTICES, VERTEX_FRAGMENTS,
            *(f"{VERTEX_ATTRIBUTES}/{n}" for n in new_attrs),
        ):
            await asyncio.to_thread(self._group.derive_nonempty_chunks, _arr)

        # Build manifest entries per new object id.
        new_oids = set()
        for cc, oid_to_vg in results.items():
            for oid, fragment_idx in oid_to_vg.items():
                self._pending_manifests.setdefault(oid, []).append((cc, fragment_idx))
                new_oids.add(oid)

        # sid_ndim for the index encoding: include the +1 for attribute
        # chunking when the level is so chunked, else just ndim.
        try:
            existing_meta = self._group.read_array_meta("object_index")
            self._pending_sid_ndim = int(existing_meta.get("sid_ndim", ndim))
        except DamagedDataError:
            raise
        except Exception:
            # No pre-existing object_index — fall back to chunk-key arity
            # discovered from results.
            if results:
                self._pending_sid_ndim = len(next(iter(results.keys())))
            else:
                self._pending_sid_ndim = ndim
        return {
            "vertices_added": n_new,
            "new_objects": len(new_oids),
            "chunks_touched": len(results),
        }

    def _append_attribute_values(
        self,
        vertex_attributes: Mapping[str, npt.ArrayLike] | None,
        n_new: int,
    ) -> dict[str, tuple[np.dtype, int, npt.NDArray]]:
        """Validate ``vertex_attributes`` against the level's attributes.

        Returns ``{name: (stored dtype, ncols, values cast to it)}``.  The
        level's per-vertex attributes are row-aligned with ``vertices``,
        so an append must extend every one of them: a missing or unknown
        name raises before anything is written.
        """
        from zarr_vectors.core.arrays import _resolve_attribute_layout

        group = self._group
        names: list[str] = []
        if group.array_exists(VERTEX_ATTRIBUTES):
            try:
                names = sorted(group[VERTEX_ATTRIBUTES].children())
            except DamagedDataError:
                raise
            except Exception:
                names = []
        given = dict(vertex_attributes or {})
        missing = [n for n in names if n not in given]
        unknown = [n for n in given if n not in names]
        if missing:
            raise ArrayError(
                f"append_vertices: the level has per-vertex attributes "
                f"{missing} that the new vertices need values for; pass "
                f"vertex_attributes={{name: values}} for every one of {names}"
            )
        if unknown:
            raise ArrayError(
                f"append_vertices: vertex_attributes names {unknown} are not "
                f"attributes of this level ({names}); add them with "
                f"add_attribute first"
            )
        out: dict[str, tuple[np.dtype, int, npt.NDArray]] = {}
        for name in names:
            adtype, ncols = _resolve_attribute_layout(
                group, f"{VERTEX_ATTRIBUTES}/{name}", None, None,
            )
            vals = np.asarray(given[name])
            want = (n_new,) if ncols == 1 else (n_new, ncols)
            if vals.shape != want and not (ncols == 1 and vals.shape == (n_new, 1)):
                raise ArrayError(
                    f"append_vertices: vertex_attributes[{name!r}] shape "
                    f"{vals.shape} != {want}"
                )
            if not np.can_cast(vals.dtype, adtype, casting="same_kind"):
                raise ArrayError(
                    f"append_vertices: vertex_attributes[{name!r}] dtype "
                    f"{vals.dtype} cannot be stored as {adtype}"
                )
            out[name] = (adtype, ncols, vals.reshape(want).astype(adtype, copy=False))
        return out

    def _append_bins(
        self, chunk_attribute: npt.ArrayLike | None, n_new: int, ndim: int,
    ) -> npt.NDArray[np.int64] | None:
        """Leading-bin index per appended vertex (``None``: spatial level)."""
        level = self._level
        attr_name = level.chunk_attribute_name
        dims = level.chunk_dims
        n_leading = (len(dims) - ndim) if dims else 0
        if attr_name is None:
            if n_leading:
                raise ArrayError(
                    f"append_vertices: level chunk keys carry {n_leading} "
                    f"non-spatial leading axes ({list(dims)[:n_leading]}) "
                    f"that are not an attribute bin; appending to it is "
                    f"not supported"
                )
            if chunk_attribute is not None:
                raise ArrayError(
                    "append_vertices: chunk_attribute= given but the level "
                    "is not attribute-chunked"
                )
            return None
        labels = level.attribute_values
        if n_leading != 1 or not labels:
            raise ArrayError(
                f"append_vertices: attribute-chunked level "
                f"({attr_name!r}) has inconsistent metadata "
                f"(chunk_dims={dims}, chunk_attribute_values={labels})"
            )
        if chunk_attribute is None:
            raise ArrayError(
                f"append_vertices: level is chunked by attribute "
                f"{attr_name!r}; pass chunk_attribute= with one value per "
                f"vertex to place the new vertices"
            )
        vals = np.asarray(chunk_attribute)
        if vals.shape != (n_new,):
            raise ArrayError(
                f"chunk_attribute shape {vals.shape} != (N,) = ({n_new},)"
            )
        lookup = {lab: i for i, lab in enumerate(labels)}
        bins = np.empty(n_new, dtype=np.int64)
        for i, v in enumerate(vals.tolist()):
            if isinstance(v, bytes):
                v = v.decode()
            try:
                bins[i] = lookup[v]
            except (KeyError, TypeError):
                raise ArrayError(
                    f"append_vertices: chunk_attribute value {v!r} is not "
                    f"one of the level's {attr_name!r} bins {labels}; an "
                    f"append cannot add a bin"
                ) from None
        return bins

    def _current_num_objects(self) -> int:
        """Inspect existing object_index for total count."""
        # The slot count is stamped on the index; decoding every
        # manifest to take len() of the list read the whole level to
        # learn a number already written down.
        try:
            n_existing = object_count(self._group)
        except DamagedDataError:
            raise
        except Exception:
            return 0
        existing_pending = self._pending_manifests
        if existing_pending:
            return max(
                n_existing,
                max(existing_pending.keys()) + 1,
            )
        return n_existing

    # ---------------- lifecycle -----------------------------------------

    async def commit(self) -> dict:
        """Flush pending appends into the main ``object_index/`` array.

        Reads the existing main index (if any), merges the staged
        manifests with last-write-wins on duplicate OIDs, and rewrites
        ``object_index/``.  Transactional backends (icechunk) make
        this cheap via copy-on-write; plain LocalStore rewrites the
        whole index on every commit.
        """
        out: dict[str, int] = {"committed": True}

        if not self._pending_manifests:
            self._committed = True
            return {**out, "objects_committed": 0}

        sid_ndim = self._pending_sid_ndim or self._level._root_meta.sid_ndim
        await asyncio.to_thread(self._merge_and_write_object_index, sid_ndim)

        # Update level vertex_count from the on-disk vertices blobs.
        await asyncio.to_thread(self._bump_level_vertex_count)

        committed = len(self._pending_manifests)
        self._pending_manifests = {}
        self._pending_sid_ndim = None
        self._committed = True
        return {
            **out,
            "objects_committed": committed,
        }

    async def compact(self) -> dict:
        """Compatibility shim: pending-sidecar staging was removed in
        0.6.0.  Calls :meth:`commit` (which now directly rewrites the
        main index) and reports the count for callers that used to
        rely on the explicit compaction step."""
        if self._pending_manifests:
            await self.commit()
        manifests = await asyncio.to_thread(
            read_all_object_manifests, self._group,
        )
        return {"compacted": True, "num_objects": len(manifests)}

    # ---------------- root-metadata mutators ----------------------------

    def _merge_and_write_object_index(self, sid_ndim: int) -> None:
        """Merge ``self._pending_manifests`` into the main ``object_index/``.

        Writes the staged OIDs over whatever those slots held, leaving
        every other row alone. Reading the whole index in order to write
        it back merged cost the object count on every flush, and an
        append-style writer flushes often; last-write-wins on the staged
        ids is the same outcome either way.
        """
        if not self._pending_manifests:
            return
        patch_object_manifests(
            self._group,
            {int(oid): list(m) for oid, m in self._pending_manifests.items()},
            sid_ndim,
        )

    def _bump_level_vertex_count(self) -> None:
        """Recompute the level's vertex_count from on-disk data."""
        offsets, _keys, total = chunk_local_to_global_offsets(self._group)
        attrs = self._group.attrs.to_dict()
        lv = dict(attrs.get("zarr_vectors", {}))
        lv.setdefault("kind", "level")
        lv["vertex_count"] = int(total)
        self._group.attrs.update({"zarr_vectors": lv})

    # ---------------- sync mirrors --------------------------------------

    def add_attribute_sync(
        self,
        name: str,
        values: npt.NDArray,
        *,
        dtype: str | np.dtype | None = None,
    ) -> None:
        _run(self.add_attribute(name, values, dtype=dtype))

    def add_node_attribute_sync(
        self,
        name: str,
        values: npt.NDArray,
        *,
        dtype: str | np.dtype | None = None,
    ) -> None:
        _run(self.add_node_attribute(name, values, dtype=dtype))

    def add_face_attribute_sync(
        self,
        name: str,
        values: npt.NDArray,
        *,
        dtype: str | np.dtype | None = None,
    ) -> None:
        _run(self.add_face_attribute(name, values, dtype=dtype))

    def add_object_attribute_sync(
        self,
        name: str,
        values: npt.NDArray,
        *,
        dtype: str | np.dtype | None = None,
    ) -> None:
        _run(self.add_object_attribute(name, values, dtype=dtype))

    def append_vertices_sync(
        self,
        positions: npt.NDArray,
        *,
        object_ids: npt.NDArray | None = None,
        dtype: str | np.dtype | None = None,
        chunk_attribute: npt.ArrayLike | None = None,
        vertex_attributes: Mapping[str, npt.ArrayLike] | None = None,
    ) -> dict:
        return _run(self.append_vertices(
            positions, object_ids=object_ids, dtype=dtype,
            chunk_attribute=chunk_attribute,
            vertex_attributes=vertex_attributes,
        ))

    def commit_sync(self) -> dict:
        return _run(self.commit())

    def compact_sync(self) -> dict:
        return _run(self.compact())


def _safe_read_chunk_vertices(
    level_group,
    cc: ChunkCoords,
    dtype: np.dtype,
    ndim: int,
) -> list[npt.NDArray]:
    """Read existing fragments; return ``[]`` if the chunk is missing."""
    if not level_group.chunk_exists("vertices", _chunk_key(cc)):
        return []
    try:
        return read_chunk_vertices(level_group, cc, dtype=dtype, ndim=ndim)
    except DamagedDataError:
        raise
    except Exception:
        return []


@contextmanager
def _queued_writes(group) -> Iterator[None]:
    """Write the block's cells in one batch, so each shard is written once.

    Cells of one shard written concurrently overwrite each other.  A caller
    already batching, staging or collecting presence keeps its own handling.
    """
    if (group._pending_writes is not None or group._pending_presence is not None
            or group._shard_txn is not None):
        yield
        return
    with group.batched_writes():
        yield


def _ensure_chunk_array(level_group, full_name: str) -> None:
    """Allocate a per-chunk array node if it is not there yet.

    Call once before fanning per-chunk writes out concurrently: the write
    path no longer creates the container implicitly, and allocating from
    inside the fan-out would race.
    """
    from zarr_vectors.core.arrays import _ensure_array_dir

    if not level_group.array_exists(full_name):
        _ensure_array_dir(level_group, full_name)


def _write_custom_subpath(
    level_group,
    subpath: str,
    name: str,
    chunk_coords: ChunkCoords,
    attr_groups: list[npt.NDArray],
    dtype,
) -> None:
    """Write attribute bytes to ``<subpath>/<name>/<chunk_key>``.

    Mirrors :func:`write_chunk_attributes` but with a configurable
    top-level subpath.  Per-group byte
    offsets are derived at read time from the parallel
    ``vertex_fragments`` table; no ``_offsets`` sibling is
    written.
    """
    from zarr_vectors.encoding.ragged import encode_ragged_floats

    dtype = np.dtype(dtype)
    key = _chunk_key(chunk_coords)
    full_name = f"{subpath}/{name}"
    # The array must already exist — see _ensure_chunk_array, which the
    # caller runs once before writing.
    raw_bytes, _ = encode_ragged_floats(attr_groups, dtype)
    level_group.write_bytes(full_name, key, raw_bytes)
