"""Backend-agnostic group abstraction wrapping a :class:`zarr.Group`.

This is the format seam: all ZV array I/O routes through this class.
The underlying Zarr store can be any :class:`zarr.abc.store.Store` —
``LocalStore``, ``MemoryStore``, ``FsspecStore``, ``ObjectStore``,
``IcechunkStore``.

Every per-spatial-chunk array is ONE multidim vlen-bytes Zarr array whose
shape is the level's chunk grid; a cell holds that chunk's byte blob:

    level/vertices                → vlen-bytes array, shape = chunk grid
    level/vertex_fragments        → likewise
    level/links/<delta>           → likewise (cell = the records' SOURCE chunk,
                                    packed by neighbour offset)

A path ``links/<delta>/<offsets>`` names one segment of a links cell
(:mod:`zarr_vectors.core.link_cells`), not a node; the per-cell methods
below accept it and read or replace just that segment.  In a format 0.10
store it is an array of its own, and the same calls read that.

Per-array metadata (the ``zv_array`` discriminator and friends) lives on
the array node's own ``attributes`` block.  Group nodes remain for the
containers above those arrays: attribute namespaces, ``object_index``.

Public surface mirrors the legacy :class:`FsGroup` for back-compat:

* ``attrs`` — dict-like access to this group's attributes
* ``create_group`` / ``require_group`` / ``__getitem__`` / ``__contains__``
  / ``__iter__`` — hierarchy navigation (sub-groups only)
* ``write_bytes`` / ``read_bytes`` / ``chunk_exists`` / ``list_chunks`` —
  per-chunk byte I/O
* ``write_array_meta`` / ``read_array_meta`` / ``array_exists`` —
  per-array metadata
* ``path`` — :class:`pathlib.Path` when the backing store is a Zarr
  ``LocalStore``, raises otherwise (use ``url`` instead)
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import zarr
from zarr.codecs import VLenBytesCodec
from zarr.storage import LocalStore

from zarr_vectors.constants import (
    LINK_FRAGMENTS as _LINK_FRAGMENTS_ARRAY,
)
from zarr_vectors.constants import (
    VERTEX_FRAGMENTS as _VERTEX_FRAGMENTS_ARRAY,
)
from zarr_vectors.constants import (
    VERTICES as _VERTICES_ARRAY,
)
from zarr_vectors.core import convention as _zvc
from zarr_vectors.core._consolidated import open_write_group
from zarr_vectors.core._damage import reading_cell, reading_metadata
from zarr_vectors.core._link_locks import META, exclusive, version
from zarr_vectors.core._local_meta import resolve_local_node
from zarr_vectors.core._vlen import (
    cell_region as _vlen_cell_region,
)
from zarr_vectors.core._vlen import (
    region_to_bytes as _vlen_region_to_bytes,
)
from zarr_vectors.core._zarr_compat import (
    UnstableSpecificationWarning,
    async_group,
    quiet_unstable_dtype,
)
from zarr_vectors.core.link_cells import (
    LINK_CELL_ENCODING,
    is_intra_segment,
    is_link_array_path,
    link_cell_spans,
    merge_link_cell,
    split_segment,
    without_segments,
)
from zarr_vectors.core.presence import decode_presence, presence_coords
from zarr_vectors.exceptions import (
    ArrayError,
    DamagedDataError,
    ShardedPresenceError,
    StoreError,
)

# Where ``LevelMetadata`` lives on a level group's attrs.  Duplicated
# rather than imported because ``core.metadata`` imports this module.
_LEVEL_META_KEY = "zarr_vectors"

# Node-cache sentinel for "this path was probed and is genuinely absent",
# as distinct from "this path was never prefetched".  Only the async
# primer in :mod:`zarr_vectors.core.aio` stores it; without it an offline
# lookup could not tell a legitimately missing array (``array_exists`` →
# False) from a hole in the prefetch plan, and would have to answer one
# of them wrongly.
_ABSENT = object()

# Miss tags the offline session writes for a *planned* cell and for one
# row of a standalone array.  ``_engine.plan.from_misses`` reads them
# back (it keeps its own copies of the literals: importing it here would
# be a cycle).  A planned cell is one a reader's prefetch plan named --
# it is fetched exactly, with no fan-out to the rest of its array,
# which is what lets an object read cost the object rather than the
# level.  A bare ``(array, key)`` pair stays the discovery form.
_MISS_CELL = "cell"
_MISS_ROW = "row"


def _shard_codec(ndim: int, compressors: list[Any], octree: dict[str, Any] | None) -> Any:
    """zarr-octree's ``octree_sharding`` codec (``zarr_octree_sharding`` before
    0.4) configured by the store's ``octree`` marker
    (:data:`zarr_vectors.constants.CAP_OCTREE_SHARDING`), or None for
    ``sharding_indexed`` (zarr-octree is then never imported)."""
    if octree is None:
        return None
    from zarr.codecs import VLenBytesCodec

    return _octree_codec_class()(
        chunk_shape=(1,) * ndim, codecs=[VLenBytesCodec(), *compressors], **dict(octree),
    )


def _shard(kwargs: dict[str, Any], ndim: int, shard_shape: Sequence[int], octree: Any) -> None:
    """Shard ``create_array`` ``kwargs``: ``shards=``, or :func:`_shard_codec`'s codec."""
    shard_codec = _shard_codec(ndim, kwargs["compressors"], octree)
    if shard_codec is None:
        kwargs["shards"] = tuple(shard_shape)
    else:  # same array, same inner cells and keys; another sharding codec
        kwargs.update(chunks=tuple(shard_shape), serializer=shard_codec, compressors=None)


def _octree_codec_class() -> Any:
    """zarr-octree's codec class; ValueError naming where to get it if it is missing."""
    from zarr.registry import get_codec_class

    from zarr_vectors.encoding.octree_marker import OCTREE_INSTALL, MissingOctreeCodec

    try:
        # Registered under this name by every zarr-octree release (0.4 writes "octree_sharding").
        codec_class = get_codec_class("zarr_octree_sharding")
    except (KeyError, ImportError) as exc:  # not registered, or its package is gone
        raise ValueError(OCTREE_INSTALL) from exc
    if codec_class is MissingOctreeCodec:
        raise ValueError(OCTREE_INSTALL)
    return codec_class


def check_octree_sharding(octree: Any, ndim: int) -> dict[str, Any]:
    """An octree marker (the ``octree_sharding`` codec's configuration, ``{}`` for its
    defaults), checked by building the codec once before anything is written.

    Raises:
        ValueError: zarr-octree is not installed (the message says where
            to get it).
        MetadataError: ``octree`` is not a mapping, not JSON, or a
            configuration the codec refuses.
    """
    import json
    from collections.abc import Mapping

    from zarr_vectors.exceptions import MetadataError

    if not isinstance(octree, Mapping):
        raise MetadataError(
            f"octree_sharding must be the octree_sharding codec's configuration "
            f"(a mapping, {{}} for its defaults), got {octree!r}"
        )
    config = dict(octree)
    try:
        json.dumps(config)
    except (TypeError, ValueError) as exc:
        raise MetadataError(f"octree_sharding {config!r} is not JSON: {exc}") from exc
    codec_class = _octree_codec_class()
    try:
        codec_class(chunk_shape=(1,) * ndim, **config)
    except (TypeError, ValueError) as exc:
        raise MetadataError(
            f"invalid octree_sharding {config!r}: {exc}"
        ) from exc
    return config


class _OfflineSession:
    """The snapshot an offline read is served from, shared by a Group and
    every Group derived from it.

    Sub-groups are built fresh by :meth:`Group._from_zarr` (a level group
    is not the root Group), so per-instance caches would not reach the
    handle that actually does the reading.  One session object, threaded
    down through :meth:`Group.__getitem__` and friends, keeps the whole
    tree served from the same snapshot.

    Keys are **root-relative** paths, so they mean the same thing from
    any Group in the tree.

    ``misses`` is the reason this is a mutable object rather than two
    plain dicts: a lookup that cannot be served records itself here
    *before* raising.  Several ``read_*`` paths wrap optional metadata
    reads in ``except Exception: pass``, which would swallow the raise
    and silently degrade the result; the recorded miss survives that, and
    is what lets :func:`zarr_vectors.core.aio.read_async` discover what
    to fetch next instead of trusting the exception to propagate.

    Four kinds of read are covered, because the readers make four kinds:
    ``nodes`` resolves a path, ``chunks`` holds one vlen *cell* of a
    chunk-grid array, ``arrays`` holds a whole standalone array read
    end-to-end (the ``object_index`` manifests, object attributes), and
    ``listings`` holds a group's child names.

    ``listings`` is the one a browser cannot always fill: a plain
    fetch-backed Store has no listing operation.  Readers that enumerate
    a family — the ``links/<delta>`` offsets segments — need it, so on
    such a store those reads stay out of reach and say so, rather than
    hanging.  Stores with a real listing API (S3, GCS, local) fill it
    like any other dimension.
    """

    __slots__ = ("nodes", "chunks", "arrays", "listings", "misses")

    def __init__(
        self,
        nodes: dict[str, Any] | None = None,
        chunks: dict[tuple[str, str], bytes] | None = None,
        arrays: dict[str, Any] | None = None,
        listings: dict[str, list[str]] | None = None,
    ) -> None:
        self.nodes = nodes if nodes is not None else {}
        self.chunks = chunks if chunks is not None else {}
        self.arrays = arrays if arrays is not None else {}
        self.listings = listings if listings is not None else {}
        self.misses: set[Any] = set()


class Group:
    """A ZV group wrapping an underlying :class:`zarr.Group`."""

    # Class-level defaults so callers that build a Group via ``__new__``
    # (see ``create_store`` / ``open_store``) start with batching off
    # without needing to remember to set the attributes.
    # Queued cell writes: (array_name, chunk_key, data, record_presence).
    _pending_writes: list[tuple[str, str, bytes, bool]] | None = None
    # An open :meth:`shard_transaction`: cell writes are staged in it, and
    # reads of the cells it owns see its view.
    _shard_txn: Any = None
    # Collected presence stamps: (array_name, chunk_key, present).  Set by
    # :meth:`collect_presence`; while it is set the two stamp sites append
    # here instead of writing ``nonempty_chunks``, and the PAYLOADS still
    # go out inline -- which is the whole difference from
    # ``_pending_writes``.  Deliberately NOT propagated to derived Groups:
    # a collecting token is per-worker state, and sharing it across
    # threads would reintroduce the interleaving this exists to remove.
    _pending_presence: list[tuple[str, str, bool]] | None = None
    _pending_array_metas: dict[str, dict[str, Any]] | None = None
    _prefetch_cache: dict[tuple[str, str], bytes] | None = None
    # ``{RangeRequest: bytes}`` while a :meth:`batched_range_reads` block
    # is open; see :meth:`read_cell_range`.
    _range_cache: dict[Any, bytes] | None = None
    # Active codec spec for chunk-array writes, set by
    # :meth:`batched_writes(compressor=...)`.  ``None`` means callers fall
    # back to zarr v3's default codec pipeline (``bytes`` + ``zstd``).
    # Consumed by :meth:`write_bytes` and the batched flush in
    # :mod:`zarr_vectors.core._batch_writer`.
    _active_codecs: list[dict[str, Any]] | None = None
    # Rows written into each ``vertices`` cell this session, keyed by
    # chunk key.  Written by ``write_chunk_vertices``, consumed by
    # ``stamp_fragments_tile``; see :meth:`note_vertex_rows`.
    _vertex_rows_written: dict[str, int] | None = None
    # object_index path -> (sorted ids, rows), built on first lookup.
    # Resolving an id to a row otherwise re-reads and re-sorts the id
    # table on every single-object read, which turns a point lookup into
    # a whole-index read.
    _object_id_lookup_cache: dict[str, Any] | None = None
    # Explicit grid config for per-chunk-array creation, overriding what
    # ``arrays._derive_native_config`` would read off the store's
    # metadata.  Set by
    # :meth:`native_sharded_arrays`; the dict holds ``grid_shape`` and
    # ``shard_shape`` (``None`` = unsharded, one storage object per chunk
    # — the default layout).  Used by ``arrays._ensure_array_dir`` and the
    # ``write_bytes`` / ``write_array_meta`` dispatch on this class.
    _native_sharded_config: dict[str, tuple[int, ...] | None] | None = None
    # Node-lookup cache.  Maps a path → the resolved node.  Active for
    # the duration of a :meth:`batched_writes` block (Array nodes only,
    # populated lazily) or of an :meth:`offline_reads` block (Arrays,
    # Groups and ``_ABSENT`` markers, populated up-front by the async
    # primer).  See :meth:`_lookup_node`.
    _node_cache: dict[str, Any] | None = None
    # True when ``_node_cache`` was opened by :meth:`cached_nodes` — a
    # read-only block, so Groups may be cached alongside Arrays and the
    # cache may be shared with derived handles.  False for the
    # :meth:`batched_writes` cache, which is Arrays-only and stays put.
    _node_cache_readonly: bool = False
    # Set once this handle has dealt with the level's
    # ``fragments_tile`` claim, so a bulk write of N chunks checks it
    # once rather than N times.  See :meth:`_clear_fragments_tile`.
    _tiling_claim_settled: bool = False
    # The same, for the level's ``link_fragments_aligned`` claim.  Kept
    # apart from the tiling flag because the two are broken by different
    # writes: a links edit must not cost a level its tiling claim.  See
    # :meth:`_clear_link_fragments_aligned`.
    _alignment_claim_settled: bool = False
    # Per-array presence manifests, cached for the same read-only session
    # as ``_node_cache`` and keyed the same way.  See
    # :meth:`_chunk_listing` and :class:`_ChunkListing`.
    _listing_cache: dict[str, _ChunkListing] | None = None
    # Per-array direct-read specs, for the same session and keyed the same
    # way, but apart from the listings: a spec depends only on the array's
    # metadata, and building a listing to hold one derives presence, which
    # on a deferred level reads every shard.  See :meth:`_direct_spec_cached`.
    _spec_cache: dict[str, Any] | None = None
    # ``chunk_exists`` membership sets, keyed by array path and tied to
    # the exact manifest list they were built from.  See
    # :meth:`_presence_contains`.
    _presence_sets: dict[str, tuple[Any, frozenset[str] | None]] | None = None
    # Active offline-read snapshot, or None for normal store-backed
    # reads.  When set, reads must not touch the store: a miss records
    # itself and raises rather than falling through to a synchronous GET.
    # Propagates to derived Groups — see :class:`_OfflineSession` and
    # :meth:`offline_reads`.  This is what makes a prefetch gap a loud
    # failure rather than a silent sync round-trip, which under Pyodide
    # is not merely slow but deadlocks the event loop.
    _offline: _OfflineSession | None = None
    # ``{links array path: whether its cells are packed}``, so resolving a
    # segment path costs one node lookup per array and handle.  See
    # :meth:`_split_segment`.
    _link_arrays: dict[str, bool] | None = None
    # Segment writes held by an open :meth:`segment_writes` block:
    # ``{array: {chunk_key: {segment: (data, record_presence)}}}``.
    _pending_segments: dict[str, dict[str, dict[str, tuple[bytes, bool]]]] | None = None
    # Links arrays created inside the open write block, whose cells are
    # therefore known to be empty.
    _new_link_arrays: set[str] | None = None
    # Metadata version (:mod:`zarr_vectors.core._link_locks`) this handle's
    # cached node of each links array is current with, and the cell version a
    # new one was created at.
    _link_versions: dict[str, tuple[int, int]] | None = None
    # Parsed directory of the last links cell read, with the cell itself.
    _last_spans: tuple[bytes, dict[str, tuple[int, int]]] | None = None

    def __init__(self, zarr_group: zarr.Group) -> None:
        self._zarr = zarr_group
        # Deferred-write queues activated by :meth:`batched_writes`.
        # When set, :meth:`write_bytes` appends to ``_pending_writes``
        # and :meth:`write_array_meta` appends to
        # ``_pending_array_metas``; both flush in one ``asyncio.gather``
        # against the underlying Store on context exit.
        self._pending_writes = None
        self._pending_array_metas = None
        self._pending_presence = None
        # Prefetch cache activated by :meth:`batched_reads`.  When set,
        # :meth:`read_bytes` looks here first before hitting the store.
        self._prefetch_cache = None
        # Range cache activated by :meth:`batched_range_reads`.
        self._range_cache = None
        self._active_codecs = None
        self._native_sharded_config = None
        self._node_cache = None
        self._node_cache_readonly = False
        self._listing_cache = None
        self._spec_cache = None
        self._tiling_claim_settled = False
        self._alignment_claim_settled = False
        self._vertex_rows_written = None
        self._object_id_lookup_cache = None
        # A composite level's source resolver (zarr_vectors.core.sources):
        # None until first asked, False for an ordinary group.
        self._chunk_sources_state = None

    @classmethod
    def _from_zarr(
        cls, zarr_group: zarr.Group, _parent: Group | None = None,
    ) -> Group:
        instance = cls.__new__(cls)
        instance._zarr = zarr_group
        instance._pending_writes = None
        instance._pending_array_metas = None
        instance._pending_presence = None
        instance._prefetch_cache = None
        instance._range_cache = None
        instance._active_codecs = None
        # An offline snapshot covers the whole tree, so a Group derived
        # from one stays offline; without this a level group would fall
        # back to the store and issue the very sync read the snapshot
        # exists to avoid.  Everything else stays per-instance.
        instance._offline = _parent._offline if _parent is not None else None
        # A read-only node cache covers the whole tree for the same
        # reason: a reader resolves the root, then the level, then each
        # array beneath it, and the lookups worth collapsing are spread
        # across all three handles.  Only the read-only variant
        # propagates -- a :meth:`batched_writes` cache stays on the Group
        # that opened it, because that block creates nodes as it goes and
        # a derived handle has no way to learn about an invalidation.
        share = (
            _parent is not None
            and _parent._node_cache is not None
            and _parent._node_cache_readonly
        )
        instance._node_cache = _parent._node_cache if share else None
        instance._node_cache_readonly = share
        instance._listing_cache = _parent._listing_cache if share else None
        instance._spec_cache = _parent._spec_cache if share else None
        return instance

    @classmethod
    def _from_backend(cls, store_or_shim: Any, prefix: str = "") -> Group:
        """Build a Group from a Zarr store (or a legacy ``_BackendShim``).

        Kept for back-compat with callers in :mod:`zarr_vectors.lazy`
        that resurrect a root-level Group from a stored backend handle.
        Always returns a write-capable handle — a read-only store
        reference (left over from an ``open_store(mode='r')`` flow) is
        unwrapped via ``store.with_read_only(False)``.
        """
        store = store_or_shim._store if isinstance(store_or_shim, _BackendShim) else store_or_shim
        if getattr(store, "read_only", False) and hasattr(store, "with_read_only"):
            store = store.with_read_only(False)
        path = "/" + prefix.strip("/") if prefix else "/"
        zg = open_write_group(store, path=path)
        return cls._from_zarr(zg)

    # ---------------- attributes ----------------

    @property
    def attrs(self) -> _Attrs:
        return _Attrs(self._zarr.attrs, self._zarr)

    # ---------------- sub-groups ----------------

    def create_group(self, name: str, **_kwargs: Any) -> Group:
        zg = self._zarr.require_group(name)
        return type(self)._from_zarr(zg, self)

    def require_group(self, name: str) -> Group:
        zg = self._zarr.require_group(name)
        return type(self)._from_zarr(zg, self)

    def _full_path(self, path: str) -> str:
        """``path`` made root-relative, the key form an offline snapshot
        uses so a lookup means the same thing from any Group in the tree.
        """
        base = self._zarr.path.strip("/")
        return f"{base}/{path}" if base else path

    def __getitem__(self, key: str) -> Group:
        # Via ``_lookup_node`` rather than ``self._zarr[key]`` so this
        # shares the node cache — which both collapses the repeated
        # ``zarr.json`` GETs a level lookup would otherwise pay and lets
        # the call be served offline.
        node = self._lookup_node(key)
        if node is None:
            raise StoreError(
                f"Group {key!r} not found under {self._zarr.path or '<root>'}"
            )
        if not isinstance(node, zarr.Group):
            raise StoreError(
                f"{key!r} under {self._zarr.path or '<root>'} is a "
                f"{type(node).__name__}, not a Group"
            )
        return type(self)._from_zarr(node, self)

    def __contains__(self, key: str) -> bool:
        return self._lookup_node(key) is not None

    def __iter__(self) -> Iterator[str]:
        yield from sorted(self._zarr.group_keys())

    def children(self) -> list[str]:
        """Return every immediate child name — both arrays and groups.

        Use this wherever a parent path's children may be arrays rather
        than groups: ``links/<delta>`` and ``link_attributes/<name>/
        <delta>`` hold one array per offsets segment, and object / group
        attributes are flat arrays.  ``__iter__`` yields sub-*groups*
        only, so it sees none of those.
        """
        offline = self._offline
        if offline is not None:
            own = self._zarr.path.strip("/")
            hit = offline.listings.get(own)
            if hit is not None:
                return list(hit)
            # Speculative empty, same contract as an unresolved node in
            # :meth:`_lookup_node`: the miss is recorded and only a
            # zero-miss pass is accepted, so an enumeration that came up
            # short is re-run once the listing is in the snapshot.
            offline.misses.add(("list", own))
            return []
        from zarr_vectors._query_nodes import listing

        known = listing(self._zarr.store, self._zarr.path)
        if known is not None:
            return list(known)
        try:
            with reading_metadata(f"a node in {self._zarr.path or 'the root'}"):
                return sorted(
                    set(self._zarr.group_keys()) | set(self._zarr.array_keys())
                )
        except DamagedDataError:
            for name in self._listed_names() or ():
                self._lookup_node(name)  # raises for the damaged one, by name
            raise

    def child_names(self) -> list[str]:
        """:meth:`children` from one store listing, reading no child's metadata.

        :meth:`children` resolves every child node to sort arrays from
        groups -- one ``zarr.json`` read per child, twice over -- and a
        caller that only wants the names pays for all of it.  The links
        family is that caller: a mesh at 10^6 vertices has ~170 offsets
        arrays, and listing them that way was 24 ms of a 34 ms one-object
        read.  Every directory under a node is a node in Zarr v3, so the
        listing is the answer.

        Falls back to :meth:`children` offline (the snapshot carries the
        listing, not the store) and on any store that cannot list.
        """
        names = None if self._offline is not None else self._listed_names()
        return self.children() if names is None else names

    def _listed_names(self) -> list[str] | None:
        """:meth:`child_names` from the store's listing; ``None`` if it has none."""
        from zarr_vectors._query_nodes import listing

        store_path = self._zarr.store_path
        known = listing(store_path.store, store_path.path)
        if known is not None:
            return list(known)
        if isinstance(store_path.store, LocalStore):
            try:
                names = os.listdir(
                    os.path.join(str(store_path.store.root), store_path.path)
                )
            except (FileNotFoundError, NotADirectoryError):
                return []
            return sorted(n for n in names if n != "zarr.json")
        from zarr_vectors.core._zarr_compat import sync

        prefix = f"{store_path.path}/" if store_path.path else ""

        async def _collect() -> list[str]:
            return [name async for name in store_path.store.list_dir(prefix)]

        try:
            names = sync(_collect())
        except Exception:
            return None
        return sorted({
            n.rstrip("/") for n in names
            if n.rstrip("/") and n.rstrip("/") != "zarr.json"
        })

    # ---------------- chunk I/O ------------------------------------------
    #
    # ``<array_name>`` is always a single multidim vlen-bytes Zarr array
    # whose shape is the level's chunk grid.  Unsharded, each cell is its
    # own object at ``<array>/c/i/j/k``; under the Zarr v3
    # ``sharding_indexed`` codec many cells pack into one object.  Created
    # via :meth:`create_sharded_chunk_array` (directly, or through
    # ``arrays._ensure_array_dir``).
    #
    # Every ZV per-chunk family maps onto this — including both link
    # families, whose cell is the record's source chunk and whose
    # endpoint relationship is factored into the ``<offsets>`` path
    # segment rather than the cell key.  So ``read_bytes`` /
    # ``write_bytes`` / ``chunk_exists`` / ``list_chunks`` have a single
    # layout to serve.

    def write_bytes(
        self,
        array_name: str,
        chunk_key: str,
        data: bytes,
        *,
        record_presence: bool = True,
    ) -> None:
        """Write one spatial chunk's payload into ``array_name``'s cell.

        A composite level (:mod:`zarr_vectors.core.sources`) writes only its
        own cells, source ``0``: a source is never written through it.

        ``array_name`` must already hold the multidim vlen-bytes Zarr
        array whose shape is the level's chunk grid — every ZV
        per-spatial-chunk array (vertices, fragments, ``links/<delta>/
        <offsets>``, attributes) is one, allocated by
        :func:`zarr_vectors.core.arrays._ensure_array_dir`.

        Args:
            record_presence: When False, skip the ``nonempty_chunks``
                update.  That manifest is ONE attribute shared by every
                cell of the array, so stamping it is a read-modify-write
                of state outside the cell being written: two workers
                writing *disjoint* cells concurrently still race, and the
                loser's key vanishes from the manifest even though its
                payload is on disk.  Decentralized writers therefore pass
                False and leave the manifest to a coordinator's
                :meth:`derive_nonempty_chunks` (see
                :func:`zarr_vectors.core.arrays.finalize_links`), which
                rebuilds it from the store listing after all workers
                finish.  Cell payloads themselves are independent objects
                and never race.
        """
        self._refuse_octree_write("writing", array_name)
        if self._source_cell(chunk_key) is not None:
            raise ArrayError(
                f"{array_name}/{chunk_key}: a composite level writes only its own "
                f"cells (source 0); a source is never written through it")
        if array_name in (_VERTICES_ARRAY, _VERTEX_FRAGMENTS_ARRAY):
            # Either write can break the tiling a level may be claiming:
            # the index directly, the buffer by changing its row count.
            self._clear_fragments_tile()
        if _breaks_link_alignment(array_name):
            self._clear_link_fragments_aligned()
        segment = self._split_segment(array_name)
        if segment is not None:
            self._write_segment(*segment, [(chunk_key, data)], record_presence)
            return
        sharded_arr = self._sharded_chunk_array(array_name)
        if sharded_arr is None:
            raise StoreError(
                f"Cannot write to {array_name!r} in "
                f"{self._zarr.path or '<root>'}: no chunk array at that "
                f"path. Per-chunk arrays must be allocated first (see "
                f"arrays._ensure_array_dir / create_sharded_chunk_array)."
            )
        self._refuse_shared_shard_write(array_name, sharded_arr)
        coords = _parse_chunk_coords(chunk_key)
        if coords is None:
            raise StoreError(
                f"Cannot write to array {array_name!r}: "
                f"chunk_key {chunk_key!r} is not a coord tuple"
            )
        index = _coord_to_index(coords, _grid_origin(sharded_arr))
        _check_coords_in_bounds(index, sharded_arr.shape, array_name)
        if self._new_link_arrays and self._pending_writes is None:
            self._new_link_arrays.discard(self._full_path(array_name))
        if self._shard_txn is not None:
            self._shard_txn.write_cells(array_name, [(chunk_key, bytes(data))])
            return
        # Batched mode: queue the cell write; the batch flush writes
        # every cell of an array in one concurrent
        # ``set_coordinate_selection`` and stamps ``nonempty_chunks``
        # once (see :mod:`zarr_vectors.core._batch_writer`).
        if self._pending_writes is not None:
            self._pending_writes.append(
                (array_name, chunk_key, bytes(data), record_presence)
            )
            return
        _vlen_set_cell(sharded_arr, index, bytes(data))
        if record_presence:
            if self._pending_presence is not None:
                self._pending_presence.append((array_name, chunk_key, bool(data)))
            else:
                _record_nonempty_chunk(
                    sharded_arr, array_name, chunk_key, present=bool(data),
                )

    def write_cells(
        self,
        array_name: str,
        cells: Iterable[tuple[str, bytes]],
        *,
        record_presence: bool = True,
    ) -> int:
        """:meth:`write_bytes` for many cells of one array.

        The node is resolved and the grid read once for the whole batch;
        each cell then costs its coordinate check and, inside a
        :meth:`batched_writes` block, one append to the queue.  A links
        family writes a hundred thousand cells of a few rows each, and
        the per-call overhead of the singular form was most of that
        write.  Returns how many cells were written.
        """
        self._refuse_octree_write("writing", array_name)
        if array_name in (_VERTICES_ARRAY, _VERTEX_FRAGMENTS_ARRAY):
            self._clear_fragments_tile()
        if _breaks_link_alignment(array_name):
            self._clear_link_fragments_aligned()
        segment = self._split_segment(array_name)
        if segment is not None:
            return self._write_segment(*segment, cells, record_presence)
        sharded_arr = self._sharded_chunk_array(array_name)
        if sharded_arr is None:
            raise StoreError(
                f"Cannot write to {array_name!r} in "
                f"{self._zarr.path or '<root>'}: no chunk array at that "
                f"path. Per-chunk arrays must be allocated first (see "
                f"arrays._ensure_array_dir / create_sharded_chunk_array)."
            )
        self._refuse_shared_shard_write(array_name, sharded_arr)
        if self._new_link_arrays and self._pending_writes is None:
            self._new_link_arrays.discard(self._full_path(array_name))
        origin = _grid_origin(sharded_arr)
        shape = sharded_arr.shape
        pending = self._pending_writes
        txn = self._shard_txn
        n = 0
        for chunk_key, data in cells:
            coords = _parse_chunk_coords(chunk_key)
            if coords is None:
                raise StoreError(
                    f"Cannot write to array {array_name!r}: "
                    f"chunk_key {chunk_key!r} is not a coord tuple"
                )
            index = _coord_to_index(coords, origin)
            _check_coords_in_bounds(index, shape, array_name)
            n += 1
            if txn is not None:
                txn.write_cells(array_name, [(chunk_key, bytes(data))])
                continue
            if pending is not None:
                pending.append((array_name, chunk_key, bytes(data), record_presence))
                continue
            _vlen_set_cell(sharded_arr, index, bytes(data))
            if record_presence:
                if self._pending_presence is not None:
                    self._pending_presence.append(
                        (array_name, chunk_key, bool(data))
                    )
                else:
                    _record_nonempty_chunk(
                        sharded_arr, array_name, chunk_key, present=bool(data),
                    )
        return n

    # ---------------- link segments ----------------
    #
    # ``links/<delta>/<offsets>`` and ``link_attributes/<name>/<delta>/
    # <offsets>`` name one segment of every cell of the array above them
    # (:mod:`zarr_vectors.core.link_cells`).  The per-cell methods of this
    # class accept such a path and do the packing here, so a caller reads
    # and writes a segment as if it were an array.

    def _split_segment(self, path: str) -> tuple[str, str] | None:
        """``(array path, segment)`` when ``path`` names a segment of a packed
        links array, else ``None`` -- which includes a format 0.10 store,
        where the path is an array itself."""
        split = split_segment(path)
        if split is None:
            return None
        known = self._link_arrays
        if known is None:
            known = self._link_arrays = {}
        full = self._full_path(split[0])
        packed = known.get(full)
        if packed is None:
            node = self._lookup_node(split[0])
            if node is None:
                return None
            packed = isinstance(node, zarr.Array) and (
                _zvc.get_field(node.attrs, "encoding") == LINK_CELL_ENCODING
            )
            known[full] = packed
        return split if packed else None

    def _cell_array(self, path: str) -> zarr.Array | None:
        """The chunk array that holds ``path``'s cells: ``path`` itself, or for
        a link segment the links array it is packed in."""
        split = self._split_segment(path)
        return self._sharded_chunk_array(path if split is None else split[0])

    def link_segments(self, array_name: str) -> dict[str, dict[str, Any]]:
        """The segments a packed links array declares, each with the metadata
        fields in which it differs from the array."""
        node = self._sharded_chunk_array(array_name)
        found = None if node is None else _zvc.get_field(node.attrs, "segments")
        return dict(found or {})

    def _segment_meta(self, array_name: str, segment: str) -> dict[str, Any]:
        """The metadata of one segment, in the shape format 0.10 stored on the
        segment's own array.  Empty when the array does not declare it."""
        own = self.link_segments(array_name).get(segment)
        if own is None:
            return {}
        from zarr_vectors.core.arrays import link_segment_meta

        return link_segment_meta(self.read_array_meta(array_name), segment, own)

    def _link_units(
        self, array_name: str, keys: Iterable[str], *, meta: bool,
    ) -> list[tuple[str, Any]]:
        """What writing ``keys`` of a links array must hold: each cell, or its
        shard when sharded, and with ``meta`` the array's metadata."""
        name = f"{self.url}/{array_name}"
        units: list[tuple[str, Any]] = [(name, META)] if meta else []
        arr = self._sharded_chunk_array(array_name) if keys else None
        if arr is None:
            return units
        shards = getattr(arr, "shards", None)
        origin = _grid_origin(arr)
        for key in keys:
            coords = _parse_chunk_coords(key) if shards is not None else None
            if shards is None or coords is None:
                units.append((name, key))
            else:
                index = _coord_to_index(coords, origin)
                units.append((name, tuple(i // s for i, s in zip(index, shards))))
        return units

    @contextmanager
    def _links_exclusive(
        self, cells: Mapping[str, Iterable[str]], *, meta: bool,
    ) -> Iterator[None]:
        """Keep other threads off ``{array: chunk keys}`` of links arrays, and
        off their metadata with ``meta``, inside the block; what this handle
        cached about them before another thread wrote is dropped first."""
        if self._shard_txn is not None:
            yield   # the transaction stages every write, for one thread
            return
        units = [u for name, keys in cells.items()
                 for u in self._link_units(name, list(keys), meta=meta)]
        with exclusive(units):
            for name in cells:
                self._catch_up(name)
            yield
            if meta:
                seen = self._link_versions = self._link_versions or {}
                for name in cells:
                    if (f"{self.url}/{name}", META) in units:
                        now = version(f"{self.url}/{name}")
                        # Counted when the outermost section ends.
                        seen[name] = (now[0] + 1, seen.get(name, now)[1])

    def _catch_up(self, array_name: str) -> None:
        """Forget what this handle cached about a links array that another
        thread has written since."""
        seen = self._link_versions = self._link_versions or {}
        now = version(f"{self.url}/{array_name}")
        then = seen.get(array_name, (0, 0))
        if then[1] != now[1] and self._new_link_arrays:
            self._new_link_arrays.discard(self._full_path(array_name))
        if then[0] != now[0]:
            self._drop_cached(array_name)
        seen[array_name] = now

    def declare_link_segments(
        self, array_name: str, segments: dict[str, dict[str, Any]],
    ) -> None:
        """Add ``segments`` to those a packed links array declares, in one
        metadata write, or in none when they are declared already.

        A segment's metadata is kept only where it differs from the array's;
        a field the array does not have yet is set on the array."""
        with self._links_exclusive({array_name: ()}, meta=True):
            self._declare_link_segments(array_name, segments)

    def _declare_link_segments(
        self, array_name: str, segments: dict[str, dict[str, Any]],
    ) -> None:
        node = self._sharded_chunk_array(array_name)
        if node is None:
            raise StoreError(
                f"{array_name!r} in {self._zarr.path or '<root>'} is not a links array"
            )
        from zarr_vectors.core.arrays import link_segment_fields

        meta = self.read_array_meta(array_name)
        before = {k: dict(v) for k, v in (meta.get("segments") or {}).items()}
        known = {k: dict(v) for k, v in before.items()}
        update: dict[str, Any] = {}
        for name, fields in segments.items():
            own = known.setdefault(name, {})
            for key, value in link_segment_fields(fields).items():
                if key not in meta and key not in update:
                    update[key] = value
                if {**meta, **update}[key] == value:
                    own.pop(key, None)
                else:
                    own[key] = value
        # What every segment says is the array's to say.
        for key in set().union(*known.values()) if known else ():
            values = [own.get(key, _ABSENT) for own in known.values()]
            if values[0] is not _ABSENT and all(v == values[0] for v in values):
                update[key] = values[0]
                for own in known.values():
                    del own[key]
        if known != before:
            update["segments"] = dict(sorted(known.items()))
        if update:
            _merge_attributes(node, _json_safe(update))

    def _write_segment(
        self, array_name: str, segment: str,
        cells: Iterable[tuple[str, bytes]], record_presence: bool,
    ) -> int:
        """Write one segment of the given cells, keeping their other segments.
        An empty payload removes the segment from its cell."""
        if segment not in self.link_segments(array_name):
            raise StoreError(
                f"Cannot write to {array_name}/{segment} in "
                f"{self._zarr.path or '<root>'}: the array does not declare that "
                f"segment. Declare it first (see arrays.create_links_array)."
            )
        arr = self._sharded_chunk_array(array_name)
        assert arr is not None
        origin, shape = _grid_origin(arr), arr.shape
        path = f"{array_name}/{segment}"
        held = self._pending_segments
        target = held if held is not None else {}
        n = 0
        for chunk_key, data in cells:
            coords = _parse_chunk_coords(chunk_key)
            if coords is None:
                raise StoreError(
                    f"Cannot write to array {array_name!r}: "
                    f"chunk_key {chunk_key!r} is not a coord tuple"
                )
            _check_coords_in_bounds(_coord_to_index(coords, origin), shape, array_name)
            n += 1
            if self._pending_writes is not None:
                self._pending_writes.append((path, chunk_key, bytes(data), record_presence))
                continue
            target.setdefault(array_name, {}).setdefault(chunk_key, {})[segment] = (
                bytes(data), record_presence,
            )
        if held is None and target:
            self._flush_segments(target)
        return n

    @contextmanager
    def segment_writes(self) -> Iterator[None]:
        """Hold segment writes inside the block and write each links cell once
        on exit.

        A segment written on its own reads its cell, replaces the segment and
        writes the cell back; a writer that fills a cell segment by segment
        would do that once per segment.  Inside :meth:`batched_writes`, or a
        block of this kind, the outer block already does this.  Nothing is
        written when the block raises.
        """
        if self._pending_writes is not None or self._pending_segments is not None:
            yield
            return
        self._pending_segments = {}
        self._new_link_arrays = set()
        try:
            yield
            held, self._pending_segments = self._pending_segments, None
            self._flush_segments(held)
        finally:
            self._pending_segments = None
            self._new_link_arrays = None

    def _merged_link_cells(
        self, array_name: str, cells: dict[str, dict[str, tuple[bytes, bool]]],
        queued: dict[str, bytes] | None = None,
    ) -> list[tuple[str, bytes, bool]]:
        """``(chunk_key, cell, record_presence)`` with the segments in ``cells``
        merged into the cell as ``queued``, an open shard transaction or the
        store holds it."""
        current: dict[str, bytes] = dict(queued or {})
        if self._full_path(array_name) not in (self._new_link_arrays or ()):
            txn, ask = self._shard_txn, []
            for key in cells:
                if key in current:
                    continue
                staged = None if txn is None else txn.lookup(array_name, key)
                if staged is None:
                    ask.append(key)
                else:
                    current[key] = staged
            if ask:
                from zarr_vectors.core._batch_reader import flush_prefetch

                found = flush_prefetch(
                    self._zarr, [(array_name, ask)],
                    {array_name: self._sharded_chunk_array(array_name)},
                )
                current.update({key: data for (_name, key), data in found.items()})
        return [
            (
                key,
                merge_link_cell(
                    current.get(key, b""), {s: data for s, (data, _) in segs.items()},
                ),
                any(record for _, record in segs.values()),
            )
            for key, segs in cells.items()
        ]

    def _flush_segments(
        self, held: dict[str, dict[str, dict[str, tuple[bytes, bool]]]],
    ) -> None:
        """Merge held segment writes into their cells and write those."""
        records = self._pending_presence is None and any(
            record for cells in held.values() for segs in cells.values()
            for _, record in segs.values()
        )
        with self._links_exclusive(held, meta=records):
            self._flush_held_segments(held)

    def _flush_held_segments(
        self, held: dict[str, dict[str, dict[str, tuple[bytes, bool]]]],
    ) -> None:
        batch: list[tuple[str, str, bytes, bool]] = []
        for array_name, cells in held.items():
            merged = self._merged_link_cells(array_name, cells)
            if self._shard_txn is not None:
                self._shard_txn.write_cells(array_name, [(k, d) for k, d, _ in merged])
                continue
            for key, data, record in merged:
                if record and self._pending_presence is not None:
                    self._pending_presence.append((array_name, key, bool(data)))
                    record = False
                batch.append((array_name, key, data, record))
        if not batch:
            return
        from zarr_vectors.core._batch_writer import flush_batch

        flush_batch(self._zarr, batch)
        for array_name in held:
            self._drop_cached(array_name)

    def _queued_link_cells(
        self, writes: list[tuple[str, str, bytes, bool]], metas: Iterable[str],
    ) -> dict[str, set[str]]:
        """``{links array: chunk keys}`` that flushing this queue rewrites."""
        out: dict[str, set[str]] = {}
        arrays: dict[str, str | None] = {}
        for name, key, _data, _record in writes:
            if name not in arrays:
                split = self._split_segment(name)
                arrays[name] = (
                    split[0] if split is not None
                    else name if is_link_array_path(name) else None
                )
            array = arrays[name]
            if array is not None:
                out.setdefault(array, set()).add(key)
        for name in metas:
            if is_link_array_path(name):
                out.setdefault(name, set())
        return out

    def _fold_segments(
        self, pending: list[tuple[str, str, bytes, bool]],
    ) -> list[tuple[str, str, bytes, bool]]:
        """A queue of cell writes with every segment write folded into a write
        of its whole links cell."""
        if not any(self._split_segment(name) for name in {item[0] for item in pending}):
            return pending
        out: list[tuple[str, str, bytes, bool]] = []
        held: dict[str, dict[str, dict[str, tuple[bytes, bool]]]] = {}
        whole: dict[str, dict[str, tuple[bytes, bool]]] = {}
        for name, key, data, record in pending:
            split = self._split_segment(name)
            if split is not None:
                held.setdefault(split[0], {}).setdefault(key, {})[split[1]] = (data, record)
            elif is_link_array_path(name):
                # A whole cell replaces what was queued for it.
                whole.setdefault(name, {})[key] = (data, record)
                held.get(name, {}).pop(key, None)
            else:
                out.append((name, key, data, record))
        for name, cells in whole.items():
            touched = held.get(name, {})
            out += [(name, k, d, r) for k, (d, r) in cells.items() if k not in touched]
        for name, cells in held.items():
            queued = whole.get(name, {})
            out += [
                (name, key, data, record or (key in queued and queued[key][1]))
                for key, data, record in self._merged_link_cells(
                    name, cells, {k: d for k, (d, _) in queued.items()},
                )
            ]
        return out

    def _drop_cached(self, array_name: str) -> None:
        """Forget what this handle cached about one array's node and presence."""
        full = self._full_path(array_name)
        for cache in (self._node_cache, self._listing_cache):
            if cache:
                for key in [k for k in cache if k == full or k.startswith(f"{full}/")]:
                    del cache[key]

    def _spans(self, cell: bytes) -> dict[str, tuple[int, int]]:
        """:func:`link_cell_spans`, kept for the last cell: a reader asks one
        cell for several segments."""
        last = self._last_spans
        if last is not None and last[0] is cell:
            return last[1]
        spans = link_cell_spans(cell)
        self._last_spans = (cell, spans)
        return spans

    def _read_segment(self, array_name: str, segment: str, chunk_key: str) -> bytes:
        held = self._pending_segments
        if held:
            hit = held.get(array_name, {}).get(chunk_key, {}).get(segment)
            if hit is not None:
                return hit[0]
        cell = self.read_bytes(array_name, chunk_key)
        span = self._spans(cell).get(segment)
        return b"" if span is None else cell[span[0]:span[1]]

    def _segment_listings(self, array_name: str) -> dict[str, list[str]]:
        """``{segment: [chunk_key, ...]}``: which cells hold each segment.  Only
        the cells say so, so this reads every cell of the array."""
        out: dict[str, list[str]] = {s: [] for s in self.link_segments(array_name)}
        keys = self.list_chunks(array_name)
        if self._prefetch_cache is None and self._offline is None and keys:
            from zarr_vectors.core._batch_reader import flush_prefetch

            found = flush_prefetch(
                self._zarr, [(array_name, keys)],
                {array_name: self._sharded_chunk_array(array_name)},
            )
            cells = ((k, found.get((array_name, k), b"")) for k in keys)
        else:
            cells = ((k, self.read_bytes(array_name, k)) for k in keys)
        for key, cell in cells:
            for segment in link_cell_spans(cell):
                out.setdefault(segment, []).append(key)
        return out

    def drop_link_segments(self, array_name: str, segments: Iterable[str]) -> None:
        """Remove ``segments`` from a packed links array: from every cell that
        holds them, then from the array's metadata."""
        self._refuse_octree_write("deleting segments of", array_name)
        declared = self.link_segments(array_name)
        gone = [s for s in dict.fromkeys(segments) if s in declared]
        if not gone:
            return
        arr = self._sharded_chunk_array(array_name)
        assert arr is not None
        from zarr_vectors.core._batch_reader import flush_prefetch
        from zarr_vectors.core._batch_writer import flush_batch

        # The recorded presence may lag the cells, so ask the store too.
        keys = set(self.list_chunks(array_name))
        if getattr(self._zarr.store, "supports_listing", True):
            keys.update(self._presence_from_store(array_name, arr, verify=False))
        with self._links_exclusive({array_name: keys}, meta=True):
            found = flush_prefetch(self._zarr, [(array_name, sorted(keys))], {array_name: arr})
            batch = []
            for (_name, key), cell in found.items():
                kept = without_segments(cell, gone)
                if kept is not cell:
                    batch.append((array_name, key, kept, True))
            if batch:
                flush_batch(self._zarr, batch)
                self._drop_cached(array_name)
            node = self._sharded_chunk_array(array_name)
            assert node is not None
            _merge_attributes(node, {
                "segments": {s: m for s, m in self.link_segments(array_name).items()
                                 if s not in gone},
            })

    def _plan_on_arrays(
        self, plan: Iterable[tuple[str, Sequence[str]]],
    ) -> list[tuple[str, list[str]]]:
        """A prefetch plan with link segments replaced by the arrays that hold
        them, each cell named once."""
        merged: dict[str, dict[str, None]] = {}
        for name, keys in plan:
            split = self._split_segment(name)
            merged.setdefault(name if split is None else split[0], {}).update(
                dict.fromkeys(keys)
            )
        return [(name, list(keys)) for name, keys in merged.items()]

    @contextmanager
    def batched_reads(
        self,
        plan: list[tuple[str, list[str]]],
        *,
        tolerant: bool = False,
    ) -> Iterator[None]:
        """Prefetch every chunk in ``plan`` via one
        :func:`asyncio.gather` and serve subsequent :meth:`read_bytes`
        calls from the resulting in-memory cache.

        ``plan`` is a list of ``(array_name, [chunk_keys, ...])`` pairs
        — typically ``(VERTICES, list_chunk_keys(group, VERTICES))``
        plus the parallel ``vertex_fragments`` and per-attribute
        arrays.  On entry every (array_name, chunk_key) pair is fetched
        in a single async gather; on exit the cache is dropped.

        Reads for a key NOT in the plan fall through to the sync
        :meth:`read_bytes` path, so under-specifying the plan
        degrades performance gracefully (still correct).

        Use for chunk-heavy read loops against high-latency object
        stores (GCS / S3 / Azure).  Each per-chunk GET becomes one async
        task instead of one serial sync call, so the total wall time
        approaches one round-trip rather than ``N`` round-trips.

        Nesting is not supported and raises :class:`StoreError`.
        Writes inside the block are unaffected.

        ``tolerant=True`` keeps one failing cell from failing the whole
        prefetch: it is left uncached, and reading it inside the block
        raises its own error while every other cell is served.

        Example::

            chunk_keys = list_chunk_keys(level_group, VERTICES)
            with level_group.batched_reads([
                (VERTICES, chunk_keys),
                (VERTEX_FRAGMENTS, chunk_keys),
                *((f"{VERTEX_ATTRIBUTES}/{a}", chunk_keys) for a in attrs),
            ]):
                for cc in chunk_keys:
                    fragments = read_chunk_vertices(level_group, cc, ...)
        """
        if self._prefetch_cache is not None:
            raise StoreError("batched_reads() does not support nesting")
        plan = self._plan_on_arrays(plan)
        if self._offline is not None:
            # Under offline_reads (the async prime-and-replay path used by
            # aio.read_async and the engine), the chunks this plan would
            # prefetch are served from the session -- so the sync
            # prefetch is redundant. It is also unavailable: flush_prefetch
            # calls sync(), which under Pyodide needs WebAssembly stack
            # switching (JSPI).
            #
            # What a plan IS good for offline is saying, all at once, what
            # the snapshot still lacks.  Left to ``read_bytes`` the reader
            # would surface one missing cell per round -- the first one it
            # touched -- and a level with more cells than the round limit
            # never converged.  So every planned cell the session cannot
            # serve is recorded here as a *planned* miss, tagged so the
            # next round fetches exactly those cells and does not fan out
            # to every cell of their arrays, and the pass is abandoned
            # immediately rather than decoding what it already knows it
            # cannot finish.  Cells the snapshot has confirmed absent, or
            # whose array is known to be a group or missing, are not
            # misses: asking for those again would learn nothing.
            self._record_planned_misses(plan)
            yield
            return
        from zarr_vectors.core._batch_reader import flush_prefetch

        # Hand over the array handles we already hold, and the direct-read
        # specs derived from them.  Inside a :meth:`cached_nodes` block
        # that is all of them, so the prefetch resolves nothing and
        # derives nothing -- it goes straight to the cells.
        names = {name for name, _ in plan}
        self._prefetch_cache = flush_prefetch(
            self._zarr, plan,
            {name: self._sharded_chunk_array(name) for name in names},
            specs={name: self._direct_spec_cached(name) for name in names},
            tolerant=tolerant,
        )
        # No node cache opened here, deliberately: :meth:`read_bytes`
        # answers from ``_prefetch_cache`` before it resolves a node, so
        # inside this block there is nothing left for one to cache.
        # (Measured: adding one changes the store round-trip count not at
        # all.)  The lookups a read *does* repeat happen on either side of
        # this block -- ``read_array_meta``, ``list_chunks``, the level
        # handle itself -- which is what :meth:`cached_nodes` covers.
        try:
            yield
        finally:
            self._prefetch_cache = None

    def _record_planned_misses(self, plan: list[tuple[str, list[str]]]) -> None:
        """Record every planned cell the offline session cannot serve.

        See :meth:`batched_reads`.  Raises :class:`StoreError` once the
        misses are recorded, which is the signal the replay loop acts
        on; a plan the session fully covers returns normally.
        """
        offline = self._offline
        if offline is None:
            return
        absent = getattr(offline, "absent", ())
        chunks = offline.chunks
        missing: list[tuple[str, str]] = []
        unresolved: list[str] = []
        for name, keys in plan:
            full = self._full_path(name)
            node = offline.nodes.get(full)
            if node is _ABSENT or (node is not None and not isinstance(node, zarr.Array)):
                # Not a chunk array: nothing there can ever be a cell.
                continue
            if node is None:
                unresolved.append(full)
            for key in keys:
                cell = (full, key)
                if cell not in chunks and cell not in absent:
                    missing.append(cell)
        if not missing:
            return
        offline.misses.update(unresolved)
        offline.misses.update((_MISS_CELL, a, k) for a, k in missing)
        raise StoreError(
            f"Offline read: {len(missing)} planned cell(s) are not in the "
            f"prefetched snapshot (first: {missing[0]!r})."
        )

    @contextmanager
    def cached_nodes(self) -> Iterator[None]:
        """Resolve each node at most once for the duration of one read.

        A reader resolves the same handful of nodes over and over: the
        level group, ``vertices``, ``vertex_fragments``, one array per
        requested attribute -- once to read its metadata, again to list
        its chunk keys, again per chunk read that misses the prefetch.
        Every one of those is a ``zarr.json`` GET, and against a store
        holding a single point that was the whole cost of the query: a
        one-point ``read_points`` issued nine metadata reads to fetch two
        chunk objects.

        Read-only by contract, which is what lets it cache more than
        :meth:`batched_writes` can.  Nothing inside the block creates or
        deletes a node, so a *negative* result cannot go stale and Groups
        are as cacheable as Arrays; and because the cache is keyed
        root-relative it is shared with every Group derived inside the
        block, so the level handle a reader opens on entry hits the same
        cache the root does.

        Writes inside the block are not supported -- a mutation would
        leave a handle cached past the node it points at.  Nesting is a
        no-op: the outer block already covers the inner one.

        Example::

            root = open_store(store_path)
            with root.cached_nodes():
                level_group = get_resolution_level(root, level)
                ...
        """
        if self._node_cache is not None:
            # Already inside a cache block (or a batched-writes one, whose
            # cache is narrower but still correct for reads).  Re-entering
            # would swap the dict out from under the outer block on exit.
            yield
            return
        self._node_cache = {}
        self._node_cache_readonly = True
        self._listing_cache = {}
        self._spec_cache = {}
        try:
            yield
        finally:
            self._node_cache = None
            self._node_cache_readonly = False
            self._listing_cache = None
            self._spec_cache = None

    def prime_nodes(self, paths: Sequence[str]) -> None:
        """Resolve several nodes in one round-trip, into the active cache.

        :meth:`cached_nodes` stops a node being resolved *twice*; this
        stops the first resolutions being paid one after another.  A
        point read needs three nodes — the level group, ``vertices``,
        ``vertex_fragments`` — and resolving them as they come up is
        three serial ``zarr.json`` reads before any data moves, which on
        a single-chunk query was most of the query.  Asked for together
        they cost one gather.

        A no-op outside a :meth:`cached_nodes` block (there is nowhere to
        put the result), under :meth:`offline_reads` (the snapshot is
        already primed, and its misses are the caller's signal), and for
        any path already cached.  Speculative by design: a path that does
        not exist caches as absent, which is an answer the reader wants
        just as much.

        Args:
            paths: Node paths relative to this Group.  Order is
                irrelevant; duplicates are collapsed.
        """
        cache = self._node_cache
        if (
            cache is None
            or not self._node_cache_readonly
            or self._offline is not None
        ):
            return
        missing = {p for p in paths if self._full_path(p) not in cache}
        if not missing:
            return
        try:
            # A local store answers on this thread faster than the
            # gather below can be scheduled.
            for path in sorted(missing):
                node = resolve_local_node(self._zarr, path)
                cache[self._full_path(path)] = _ABSENT if node is None else node
            return
        except NotImplementedError:
            pass
        except Exception:
            return
        from zarr_vectors.core._zarr_compat import sync
        from zarr_vectors.core.aio import _resolve_nodes

        try:
            resolved = sync(_resolve_nodes(async_group(self._zarr), missing))
        except Exception:
            # Priming is an optimisation; a failure here must not fail
            # the read.  Every path falls back to its own lookup.
            return
        for path, node in resolved.items():
            cache[self._full_path(path)] = node

    @contextmanager
    def offline_reads(self, session: _OfflineSession) -> Iterator[None]:
        """Serve every read inside the block from ``session``, touching
        the store not at all.

        This is the replay half of the async read path.  The snapshot is
        built by :mod:`zarr_vectors.core.aio`, which resolves the nodes
        and fetches the chunk cells with ``await``; inside this block the
        ordinary synchronous ``read_*`` functions then run to completion
        against it.  The decode, filtering and assembly work they do is
        pure computation, so it needs no async treatment — it only ever
        needed its I/O supplied up front.

        That is why there is no async mirror of each ``read_*``: given a
        primed handle, the sync ones *are* the async ones.

        Any lookup or chunk read the snapshot does not cover records
        itself in ``session.misses`` and raises :class:`StoreError`
        rather than falling back to the store: a gap must surface, since
        the silent alternative is the synchronous round-trip this path
        exists to avoid.  The caller inspects ``misses`` to decide what
        to fetch next — see :func:`~zarr_vectors.core.aio.read_async`.

        Nesting is not supported and raises :class:`StoreError`.  The
        block is read-only by construction; writes inside it are not
        supported.
        """
        if self._offline is not None:
            raise StoreError("offline_reads() does not support nesting")
        if self._node_cache is not None or self._prefetch_cache is not None:
            raise StoreError(
                "offline_reads() cannot be combined with batched_reads() "
                "or batched_writes()"
            )
        self._offline = session
        try:
            yield
        finally:
            self._offline = None

    @contextmanager
    def chunk_array_codecs(self, compressor: Any) -> Iterator[None]:
        """Set the codec pipeline for chunk arrays *created* inside the block.

        The creation half of :meth:`batched_writes` on its own: it selects the
        codecs new per-chunk arrays are stamped with and changes nothing else.
        Writes inside the block stay synchronous and immediate.

        That separation is the point. ``batched_writes`` is the only other way
        to reach the session codec, and it also defers every write to a single
        flush on exit — which a caller that read-modify-writes a cell cannot
        use, because the read would not see what the same block just wrote
        (``write_chunk_fragments(mode="append")`` and every
        ``nonempty_chunks`` stamp do exactly that). A writer that wants
        compression but not deferral had no way to ask.

        Only *creation* is affected, and only for arrays that do not exist
        yet: an array already on disk keeps the pipeline it was stamped with,
        since its written cells are encoded under it. To change an existing
        store's codecs, delete the arrays and rewrite them.

        Args:
            compressor: See
                :func:`zarr_vectors.encoding.compression.resolve_compressor`.
                ``None``/``"none"``/``False`` means no compression,
                ``"zstd"`` is level 0 with a checksum, ``"blosc"`` is
                Blosc(Zstd, byte shuffle, l5), or pass an explicit codec list
                such as ``[{"name": "zstd", "configuration": {"level": 5}}]``.

        Example::

            with level_group.chunk_array_codecs("zstd"):
                create_vertices_array(level_group, dtype="float32")
                write_chunk_vertices(level_group, cc, [positions])
        """
        if self._pending_writes is not None:
            raise StoreError(
                "chunk_array_codecs() cannot be nested inside batched_writes() "
                "— that block already carries its own compressor="
            )
        from zarr_vectors.encoding.compression import resolve_compressor

        previous = self._active_codecs
        self._active_codecs = resolve_compressor(compressor)
        try:
            yield
        finally:
            self._active_codecs = previous

    @contextmanager
    def batched_writes(
        self, compressor: Any = None, *, durable: bool | str = False,
    ) -> Iterator[None]:
        """Defer every :meth:`write_bytes` and :meth:`write_array_meta`
        call inside the block and flush them in a single
        :func:`asyncio.gather` on exit.

        Use for chunk-heavy write loops against high-latency object
        stores (GCS / S3 / Azure).  Each per-chunk PUT and each per-array
        ``zarr.json`` PUT becomes one async task instead of one serial
        sync call, so the total wall time approaches one round-trip
        rather than ``N`` round-trips.

        Args:
            compressor: Codec selection applied to every chunk array
                written inside the block.  See
                :func:`zarr_vectors.encoding.compression.resolve_compressor`
                for accepted values; the default ``None`` resolves to
                ``bytes`` + ``zstd`` with a checksum.
                # TODO: per-array-type codec dict (vertices vs fragments
                # vs links) — future work; today every chunk gets the
                # same codec.
            durable: On a local store, have everything the block wrote
                on disk when it returns: each cell object (a shard, when
                sharded) is fsynced before its rename, then the metadata
                documents written and every directory changed. For a
                caller whose own record of "done" is durable. A no-op on
                an object store, where a returned PUT already is.
                ``"deferred"``: written atomically but not fsynced; the
                caller makes them durable later with
                :func:`zarr_vectors.building.sync_store`.

        Nesting is not supported and raises :class:`StoreError`.  Reads
        inside the block are unaffected and execute synchronously.

        Example::

            with level_group.batched_writes():
                create_vertices_array(level_group, dtype="float32")
                create_attribute_array(level_group, "intensity")
                for cc in chunk_coords:
                    write_chunk_vertices(level_group, cc, ...)
                    write_chunk_attributes(level_group, "intensity", cc, ...)
            # exit point: every PUT scheduled above flushes in parallel
        """
        if self._pending_writes is not None:
            raise StoreError("batched_writes() does not support nesting")
        if self._shard_txn is not None:
            raise StoreError(
                "batched_writes() cannot run inside a shard transaction, "
                "which stages every cell write itself"
            )
        if self._pending_presence is not None:
            raise StoreError(
                "batched_writes() cannot run inside collect_presence(): this "
                "block stamps nonempty_chunks itself when it flushes, which "
                "would land the very stamps the collecting block is holding "
                "back -- and land them on the flush's thread, outside "
                "whatever lock the caller meant to apply them under."
            )
        from zarr_vectors.encoding.compression import resolve_compressor

        codecs = resolve_compressor(compressor)
        self._pending_writes = []
        self._pending_array_metas = {}
        self._active_codecs = codecs
        # Node lookups are cached for the life of the block only: inside
        # it every node we resolve is one we created, and on exit the
        # handles are dropped rather than left to go stale.  See
        # :meth:`_lookup_node`.
        self._node_cache = {}
        self._new_link_arrays = set()
        from zarr_vectors.core._durable import fsyncs

        fsyncs(durable)  # reject a bad value before the block runs
        try:
            yield
            pending_writes = self._pending_writes
            pending_metas = self._pending_array_metas
            self._pending_writes = None
            self._pending_array_metas = None
            links = self._queued_link_cells(pending_writes, pending_metas)
            stamps = any(is_link_array_path(name) for name in pending_metas) or (
                bool(links) and any(record for *_, record in pending_writes)
            )
            with self._links_exclusive(links, meta=stamps):
                if pending_writes:
                    pending_writes = self._fold_segments(pending_writes)
                if pending_writes or pending_metas:
                    # Lazy import to avoid pulling the asyncio/zarr-sync
                    # machinery into the import path of every Group caller.
                    from zarr_vectors.core._batch_writer import flush_batch

                    flush_batch(
                        self._zarr,
                        pending_writes,
                        array_metas=pending_metas,
                        codecs=codecs,
                        durable=fsyncs(durable),
                    )
        finally:
            # On normal exit the queues are already None.  On an
            # exception, drop them so the Group stays usable.
            self._pending_writes = None
            self._pending_array_metas = None
            self._active_codecs = None
            self._new_link_arrays = None
            # Drop the cached handles with the block that made them: the
            # flush above stamps ``nonempty_chunks`` through its own
            # freshly-resolved nodes, so anything held here is stale the
            # moment the session ends.
            self._node_cache = None

    @contextmanager
    def shard_transaction(
        self,
        shard_coords: Sequence[int],
        *,
        arrays: Iterable[str] | None = None,
        mode: Literal["replace", "merge"] = "replace",
        durable: bool | str = True,
        io_threads: int | None = None,
        sweep: bool = True,
        prefetch: bool = False,
    ) -> Iterator[Any]:
        """Stage one shard's cell writes, and publish them on exit.

        See :mod:`zarr_vectors.core.shard_txn` and
        :func:`zarr_vectors.building.shard_transaction`.
        """
        from zarr_vectors.core.shard_txn import ShardTransaction

        if self._shard_txn is not None:
            raise StoreError("shard transactions do not nest")
        if self._pending_writes is not None or self._pending_presence is not None:
            raise StoreError(
                "a shard transaction cannot run inside batched_writes() or "
                "collect_presence(): it stages every cell write itself"
            )
        if not self.presence_deferred():
            raise StoreError(
                "a shard transaction needs the level's presence deferred "
                "(defer_presence): nonempty_chunks is shared by every cell, so "
                "stamping it would race with every other task"
            )
        if arrays is not None:
            # A link segment is owned with the array it is packed in.
            arrays = [name for name, _ in self._plan_on_arrays((a, ()) for a in arrays)]
        txn = ShardTransaction(
            self, shard_coords, arrays=arrays, mode=mode, durable=durable,
            io_threads=io_threads, prefetch=prefetch,
        )
        if sweep:
            txn.sweep_partials()
        txn.start_prefetch()          # after the sweep: no partial is read
        try:
            self._shard_txn = txn
            try:
                yield txn
            finally:
                self._shard_txn = None
            txn.publish()
        finally:
            txn.close()

    @contextmanager
    def collect_presence(self) -> Iterator[list[tuple[str, str, bool]]]:
        """Defer the ``nonempty_chunks`` stamps inside the block, so the
        caller decides when, and under what lock, to apply them.

        Writes that would stamp instead append ``(array_name, chunk_key,
        present)`` to the yielded list; payloads still go out inline.
        Leaving the block does not apply them, even on error; pass the
        list to :meth:`apply_presence`.  ``record_presence=False`` is still
        honoured.  The list and this Group belong to one thread.  Nesting
        or use inside :meth:`batched_writes` raises :class:`StoreError`.
        See ``docs/how_to/hpc_pipelines.md``::

            with level_group.collect_presence() as pending:
                flush(level_group)          # payloads, no lock held
            with store_write_lock(path):
                level_group.apply_presence(pending)
        """
        if self._pending_presence is not None:
            raise StoreError("collect_presence() does not support nesting")
        if self._pending_writes is not None:
            raise StoreError(
                "collect_presence() cannot run inside batched_writes(): that "
                "block defers the cell payloads and stamps nonempty_chunks "
                "itself when it flushes, so the stamps are not this block's "
                "to collect. Use chunk_array_codecs() if what you wanted was "
                "the codec selection without the deferred writes."
            )
        pending: list[tuple[str, str, bool]] = []
        self._pending_presence = pending
        try:
            yield pending
        finally:
            self._pending_presence = None

    def apply_presence(self, pending: list[tuple[str, str, bool]]) -> int:
        """Apply stamps collected by :meth:`collect_presence`.

        One read-modify-write of ``nonempty_chunks`` per array; entries
        fold in order, so the last stamp for a chunk key wins.  Arrays are
        re-resolved by name.  An empty ``pending`` is a no-op.

        Returns:
            How many arrays were stamped.  An array with no manifest (a
            deferred level) is skipped and not counted.

        Raises:
            StoreError: If an array named in ``pending`` is gone.
        """
        if not pending:
            return 0

        # dict assignment gives last-write-wins.
        by_array: dict[str, dict[str, bool]] = {}
        for array_name, chunk_key, present in pending:
            by_array.setdefault(array_name, {})[chunk_key] = present
        skipped = 0

        for array_name, stamps in by_array.items():
            arr = self._sharded_chunk_array(array_name)
            if arr is None:
                raise StoreError(
                    f"Cannot apply presence to {array_name!r} in "
                    f"{self._zarr.path or '<root>'}: no chunk array at that "
                    f"path. The cells were written, so the array existed "
                    f"when they landed; it has been deleted or replaced "
                    f"since. Rebuild with rebuild_presence() instead."
                )
            current = _zvc.get_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR)
            if current is None:
                # Deferred level: a list of just these keys would hide
                # every other cell.
                skipped += 1
                continue
            keys = set(current)
            for chunk_key, present in stamps.items():
                if present:
                    keys.add(chunk_key)
                else:
                    keys.discard(chunk_key)
            _zvc.set_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR, sorted(keys))
            # ``_chunk_listing`` memoizes the manifest; drop the stale entry.
            if self._listing_cache:
                self._listing_cache.pop(self._full_path(array_name), None)
            for chunk_key, present in stamps.items():
                _emit_presence(array_name, chunk_key, present)

        return len(by_array) - skipped

    @contextmanager
    def native_sharded_arrays(
        self,
        shard_shape: tuple[int, ...] | None,
        grid_shape: tuple[int, ...],
        *,
        origin: tuple[int, ...] | None = None,
    ) -> Iterator[None]:
        """Pin the chunk grid subsequent per-chunk-array creations use.

        Inside this block, every :func:`zarr_vectors.core.arrays._ensure_array_dir`
        call for a per-spatial-chunk array (vertices, vertex_fragments,
        links/<delta>/<offsets>, link_fragments, vertex_attributes/<name>,
        fragment_attributes/<name>) allocates its vlen-bytes array against
        THIS grid and sharding, rather than the one derived from the
        store's metadata.  Opened by
        :func:`zarr_vectors.core.arrays.open_write_session`; without it
        the derived config applies, so the layout is the same either way.

        Args:
            shard_shape: Outer-chunk shape in *inner-chunk* units, e.g.
                ``(8, 8, 8)``.  ``None`` (the default) means unsharded —
                one storage object per spatial chunk.  When set, its
                length must match ``grid_shape`` and the Zarr v3
                ``sharding_indexed`` codec packs many cells per shard.
            grid_shape: Number of spatial chunks along each axis at
                this level.  Compute via
                :func:`zarr_vectors.spatial.chunking.compute_grid_shape`.

        Nesting is not supported; an inner call raises :class:`StoreError`.
        The ``batched_writes`` context can be active concurrently — cell
        writes are queued and flushed together (see
        :mod:`zarr_vectors.core._batch_writer`).
        """
        if self._native_sharded_config is not None:
            raise StoreError(
                "native_sharded_arrays() does not support nesting"
            )
        if shard_shape is not None and len(shard_shape) != len(grid_shape):
            raise StoreError(
                f"shard_shape rank {len(shard_shape)} != grid_shape "
                f"rank {len(grid_shape)}"
            )
        self._native_sharded_config = {
            "shard_shape": (
                None if shard_shape is None
                else tuple(int(s) for s in shard_shape)
            ),
            "grid_shape": tuple(int(g) for g in grid_shape),
            "origin": (
                None if origin is None
                else tuple(int(o) for o in origin)
            ),
        }
        try:
            yield
        finally:
            self._native_sharded_config = None

    def _source_cell(self, chunk_key: str):
        """``(resolver, source, spatial key)`` when *chunk_key* is a composite level's
        cell of another store, else ``None`` (cheap after the first call)."""
        # getattr: groups built without __init__ (FsGroup, _from_zarr) start
        # with no cache attribute at all.
        state = getattr(self, "_chunk_sources_state", None)
        if state is False:
            return None
        if state is None:
            from zarr_vectors.core.sources import resolver_for

            state = resolver_for(self)
            if state is None:
                return None
        from zarr_vectors.core.sources import split_source_key

        split = split_source_key(chunk_key)
        if split is None or split[0] == 0:
            return None
        return state, split[0], split[1]

    def read_bytes(self, array_name: str, chunk_key: str) -> bytes:
        # A composite level's cell of another store (zarr_vectors.core.sources)
        # is that store's cell, read through its transform: never this
        # store's transaction, prefetch or offline snapshot.
        source = self._source_cell(chunk_key)
        if source is not None:
            resolver, s, spatial = source
            return resolver.read_bytes(s, array_name, spatial)
        segment = self._split_segment(array_name)
        if segment is not None:
            return self._read_segment(*segment, chunk_key)
        # Inside a shard transaction its own cells come from it: written
        # ones as written, and under "replace" unwritten ones as empty.
        if self._shard_txn is not None:
            staged = self._shard_txn.lookup(array_name, chunk_key)
            if staged is not None:
                return staged
        # Batched-read mode (see :meth:`batched_reads`): serve from the
        # prefetch cache when possible.  Cache misses fall through to
        # the sync path below — useful when a caller under-specifies
        # the plan or hits an array the prefetch skipped.
        offline = self._offline
        if offline is not None:
            key = (self._full_path(array_name), chunk_key)
            cached = offline.chunks.get(key)
            if cached is not None:
                return cached
            # The node itself may well be in the snapshot, so the lookup
            # below would succeed and then read the cell straight off the
            # store.  Stop here instead: offline means offline.
            offline.misses.add(key)
            raise StoreError(
                f"Offline read of chunk {key[0]!r}/{chunk_key!r}: not in "
                f"the prefetched chunk snapshot."
            )

        if self._prefetch_cache is not None:
            cached = self._prefetch_cache.get((array_name, chunk_key))
            if cached is not None:
                return cached

        sharded_arr = self._sharded_chunk_array(array_name)
        if sharded_arr is None:
            raise StoreError(
                f"Chunk {array_name!r}/{chunk_key!r} not found in "
                f"{self._zarr.path or '<root>'}"
            )
        coords = _parse_chunk_coords(chunk_key)
        index = (
            None if coords is None
            else _coord_to_index(coords, _grid_origin(sharded_arr))
        )
        if index is None or not _coords_in_bounds(index, sharded_arr.shape):
            raise StoreError(
                f"Chunk {array_name!r}/{chunk_key!r} not found in "
                f"{self._zarr.path or '<root>'}"
            )
        with reading_cell(f"{self._full_path(array_name)} chunk {chunk_key}"):
            return _vlen_get_cell(sharded_arr, index)

    def read_cell_range(
        self, array_name: str, chunk_key: str, start: int, stop: int,
    ) -> bytes:
        """Payload bytes ``[start, stop)`` of one cell.

        ``read_bytes(array_name, chunk_key)[start:stop]``, without
        fetching the rest of the cell where the array allows it: an
        uncompressed cell is read as just those bytes (see
        :func:`~zarr_vectors.core._batch_reader.fetch_ranges`).  Anything
        else -- a compressed array, an offline read, a range the store
        cannot serve -- reads the whole cell and slices it, so the
        answer is the same either way and only its cost differs.

        Served from :meth:`batched_reads` (whole cells) or
        :meth:`batched_range_reads` (this range) when either holds it.
        """
        start, stop = int(start), int(stop)
        if stop <= start:
            return b""
        segment = self._split_segment(array_name)
        if segment is not None:
            if not is_intra_segment(segment[1]):
                return self.read_bytes(array_name, chunk_key)[start:stop]
            # The segment of links inside the chunk starts at byte 0.
            array_name = segment[0]
        # Another store's cell (chunk_sources) or one staged in a shard
        # transaction is not at this store's byte offsets: read_bytes
        # resolves both, so slice what it returns.
        staged = (
            self._shard_txn is not None
            and self._shard_txn.lookup(array_name, chunk_key) is not None
        )
        if self._source_cell(chunk_key) is None and not staged and self._offline is None:
            if self._prefetch_cache is not None:
                cell = self._prefetch_cache.get((array_name, chunk_key))
                if cell is not None:
                    return cell[start:stop]
            from zarr_vectors.core._batch_reader import RangeRequest

            req = RangeRequest(array_name, chunk_key, start, stop)
            if self._range_cache is not None:
                hit = self._range_cache.get(req)
                if hit is not None:
                    return hit
            got = self._fetch_ranges([req]).get(req)
            if got is not None:
                return got
        return self.read_bytes(array_name, chunk_key)[start:stop]

    @contextmanager
    def batched_range_reads(
        self, requests: Sequence[tuple[str, str, int, int]],
    ) -> Iterator[None]:
        """Fetch every ``(array_name, chunk_key, start, stop)`` range in
        one go and serve :meth:`read_cell_range` from the result.

        :meth:`batched_reads` for ranges: a reader that has read its
        fragment indices knows every row it needs, and asking for them
        together costs one gather rather than a round-trip each.  A
        range the store cannot serve on its own is simply not cached;
        :meth:`read_cell_range` then reads its whole cell, as it would
        have outside the block.

        Offline, every planned range is recorded as a miss of its whole
        cell -- the snapshot is cell-granular -- exactly as
        :meth:`batched_reads` records its plan.

        Nesting is not supported and raises :class:`StoreError`.
        """
        if self._range_cache is not None:
            raise StoreError("batched_range_reads() does not support nesting")
        if self._offline is not None:
            plan: dict[str, list[str]] = {}
            for array_name, chunk_key, _start, _stop in requests:
                plan.setdefault(array_name, []).append(chunk_key)
            self._record_planned_misses(self._plan_on_arrays(plan.items()))
            yield
            return
        from zarr_vectors.core._batch_reader import RangeRequest

        ranges = []
        for a, k, s, e in requests:
            segment = self._split_segment(a)
            if segment is not None:
                if not is_intra_segment(segment[1]):
                    continue  # read_cell_range reads its cell whole
                a = segment[0]
            ranges.append(RangeRequest(a, k, int(s), int(e)))
        self._range_cache = self._fetch_ranges(ranges)
        try:
            yield
        finally:
            self._range_cache = None

    def range_readable(self, array_name: str) -> bool:
        """Can :meth:`read_cell_range` fetch part of a cell of
        ``array_name`` without reading all of it?

        True for an uncompressed vlen-bytes array, sharded or not, on a
        store that serves byte ranges; False offline and on icechunk,
        whose reads are cell-granular.  A reader uses it to decide
        whether reading an index first and the rows second is worth the
        extra round-trip over reading both whole in one gather.
        """
        if self._offline is not None:
            return False
        segment = self._split_segment(array_name)
        if segment is not None:
            if not is_intra_segment(segment[1]):
                return False
            array_name = segment[0]
        from zarr_vectors.core._batch_reader import (
            _is_icechunk_store,
            _range_layout,
        )

        if _is_icechunk_store(self._zarr.store):
            return False
        return _range_layout(self._sharded_chunk_array(array_name)) is not None

    def _fetch_ranges(self, requests: list[Any]) -> dict[Any, bytes]:
        """:func:`~zarr_vectors.core._batch_reader.fetch_ranges` with this
        handle's resolved arrays and direct-read specs."""
        from zarr_vectors.core._batch_reader import fetch_ranges

        names = {r.array_name for r in requests}
        return fetch_ranges(
            self._zarr, requests,
            {name: self._sharded_chunk_array(name) for name in names},
            specs={name: self._direct_spec_cached(name) for name in names},
        )

    def chunk_exists(self, array_name: str, chunk_key: str) -> bool:
        segment = self._split_segment(array_name)
        if segment is not None:
            return self.chunk_exists(segment[0], chunk_key) and bool(
                self._read_segment(*segment, chunk_key)
            )
        if self._shard_txn is not None:
            staged = self._shard_txn.lookup(array_name, chunk_key)
            if staged is not None:
                return bool(staged)
        sharded_arr = self._sharded_chunk_array(array_name)
        if sharded_arr is None:
            return False
        present = _zvc.stored_field(sharded_arr.attrs, _NONEMPTY_CHUNKS_ATTR)
        if present is not None:
            return self._presence_contains(array_name, present, chunk_key)
        # Fall back to inspecting the cell — slow path used when the
        # presence manifest is missing (e.g. mid-migration, or before a
        # coordinator's ``derive_nonempty_chunks``).  That inspection is
        # a store read, so offline it can only be served from the
        # snapshot — via ``read_bytes``, which records the miss.
        if self._offline is not None:
            try:
                return self.read_bytes(array_name, chunk_key) != b""
            except StoreError:
                return False
        coords = _parse_chunk_coords(chunk_key)
        index = (
            None if coords is None
            else _coord_to_index(coords, _grid_origin(sharded_arr))
        )
        if index is None or not _coords_in_bounds(index, sharded_arr.shape):
            return False
        with reading_cell(f"{self._full_path(array_name)} chunk {chunk_key}"):
            return _vlen_get_cell(sharded_arr, index) != b""

    def _derived_listing(self, array_name: str, arr: zarr.Array) -> list[str]:
        """Presence for an array without ``nonempty_chunks`` (deferred
        level), derived from the store.  Empty when offline or when the
        store cannot list."""
        if self._offline is not None:
            return []
        if not getattr(self._zarr.store, "supports_listing", True):
            return []
        return self._presence_from_store(array_name, arr, verify=False)

    def _presence_contains(
        self, array_name: str, present: list[str] | dict[str, Any], chunk_key: str,
    ) -> bool:
        """Whether the stored presence ``present`` names ``chunk_key``.

        Builds a set on the second sighting of the same list object, and at
        once for the compressed form (stamps always assign a new object, so
        identity is an exact staleness test).  Not bisected: foreign writers
        may not sort."""
        cache = self._presence_sets
        if cache is None:
            cache = self._presence_sets = {}
        key = self._full_path(array_name)
        hit = cache.get(key)
        if (hit is None or hit[0] is not present) and not isinstance(present, dict):
            cache[key] = (present, None)
            return chunk_key in present
        members = hit[1] if hit is not None and hit[0] is present else None
        if members is None:
            members = frozenset(decode_presence(present))
            cache[key] = (present, members)
        return chunk_key in members

    def _chunk_listing(self, array_name: str) -> _ChunkListing:
        """The presence manifest for ``array_name``, session-cached.

        Trusts the per-array manifest written by :meth:`write_bytes`;
        without it we would have to fetch every shard index to find
        non-empty cells.  A family group (``links/<delta>``) is not a
        chunk array and holds no cells of its own, so it lists empty.

        Inside a :meth:`cached_nodes` block the manifest is read, sorted
        and parsed once and every reader shares the result.  Outside one,
        a fresh listing is built per call — the same work the reader did
        before this cache existed, so nothing regresses.
        """
        cache = self._listing_cache
        key = self._full_path(array_name)
        if cache is not None:
            hit = cache.get(key)
            if hit is not None:
                return hit
        segment = self._split_segment(array_name)
        if segment is not None:
            found = {
                s: _ChunkListing(keys)
                for s, keys in self._segment_listings(segment[0]).items()
            }
            if cache is not None:
                cache.update({
                    self._full_path(f"{segment[0]}/{s}"): v for s, v in found.items()
                })
            return found.get(segment[1]) or _ChunkListing([])
        arr = self._sharded_chunk_array(array_name)
        present = (
            _zvc.stored_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR) if arr is not None else None
        )
        if present is None and arr is not None:
            present = self._derived_listing(array_name, arr)
        if isinstance(present, dict):
            listing = _ChunkListing(coords=presence_coords(present))
        else:
            listing = _ChunkListing(sorted(present) if present else [])
        if cache is not None:
            cache[key] = listing
        return listing

    def note_vertex_rows(self, chunk_key: str, n_rows: int) -> None:
        """Record how many vertex rows a cell was just given.

        :func:`~zarr_vectors.core.arrays.stamp_fragments_tile` has to
        know each cell's row count to check the fragment index against
        it, and it used to get that by re-reading every ``vertices``
        cell it had just written -- measured at 1.00x the bytes written,
        so a bulk write downloaded its own output in full before
        returning.  The writer already knows the number, so it says so.

        Only a hint: a key with no recorded count is read back as
        before, which is what keeps the stamp correct for a level whose
        cells this session did not write.
        """
        if self._vertex_rows_written is None:
            self._vertex_rows_written = {}
        self._vertex_rows_written[chunk_key] = int(n_rows)

    def take_vertex_rows(self) -> dict[str, int]:
        """Consume and clear the recorded counts.

        Cleared on read so a later stamp cannot trust a count from
        before an intervening edit.
        """
        recorded = self._vertex_rows_written or {}
        self._vertex_rows_written = None
        return recorded

    def list_chunks(self, array_name: str) -> list[str]:
        """The dotted chunk keys this array holds data for, sorted."""
        return self._chunk_listing(array_name).keys

    def list_chunk_coords(self, array_name: str) -> list[tuple[int, ...]]:
        """:meth:`list_chunks`, parsed to coordinate tuples and sorted.

        The form every reader actually wants, and the one worth caching:
        the strings come off the presence manifest already, but turning
        125 of them into tuples is 125 splits and 375 ``int`` calls, paid
        on every read no matter how few chunks the query goes on to
        touch.  Inside a :meth:`cached_nodes` block the parse happens
        once; outside it, every call parses, exactly as before.
        """
        return self._chunk_listing(array_name).coords()

    def chunk_present_set(self, array_name: str) -> frozenset[tuple[int, ...]]:
        """:meth:`list_chunk_coords` as a set, for membership tests.

        See :meth:`_ChunkListing.present` for why a reader wants it.
        """
        return self._chunk_listing(array_name).present()

    def chunk_index_by_spatial(
        self, array_name: str, nd: int,
    ) -> dict[tuple[int, ...], list[tuple[int, ...]]]:
        """Present coordinates grouped by their trailing ``nd`` axes.

        See :meth:`_ChunkListing.by_spatial`.
        """
        return self._chunk_listing(array_name).by_spatial(nd)

    def _direct_spec_cached(self, array_name: str) -> Any:
        """The local-filesystem direct-read spec for ``array_name``.

        Rebuilding it means re-reading the array's metadata and
        reconstructing an ``ArraySpec`` — 13.6 us of a 285 us warm
        one-point read, paid again on every read of a session even though
        the node it describes was resolved once.

        Inside a :meth:`cached_nodes` block it is kept in its own cache,
        never on the array's listing: building a listing while presence
        is deferred derives it from the store, which for a sharded array
        reads every shard, and ``batched_reads`` asks for the spec of
        every array in its plan.  (A downstream pipeline's graph tasks prefetched their
        cells that way, and each task read every shard written so far:
        a 50 um graph stage went from minutes to 9 h.)  Outside a block
        it is derived per call.  ``None`` -- not direct-readable -- is
        cached like any other answer.
        """
        from zarr_vectors.core._batch_reader import _direct_spec

        segment = self._split_segment(array_name)
        if segment is not None:
            array_name = segment[0]
        cache = self._spec_cache
        if cache is None:
            return _direct_spec(
                self._zarr, array_name, self._sharded_chunk_array(array_name),
            )
        key = self._full_path(array_name)
        if key not in cache:
            cache[key] = _direct_spec(
                self._zarr, array_name, self._sharded_chunk_array(array_name),
            )
        return cache[key]

    def chunk_grid_bounds(
        self, array_name: str,
    ) -> tuple[tuple[int, ...] | None, tuple[int, ...]] | None:
        """``(origin, shape)`` of ``array_name``'s cell grid, or None.

        The grid the chunk keys live in: cell ``i`` of the array holds
        absolute chunk coord ``i + origin`` (``origin`` is ``None`` for a
        zero origin, which is how it is stored).  A box resolver needs
        this to clamp — ``chunks_intersecting_bbox`` speaks absolute
        coords and knows nothing of the store's extent, so an unclamped
        box can name vastly more cells than the grid could ever hold.

        ``None`` when the path holds no chunk array.
        """
        arr = self._cell_array(array_name)
        if arr is None:
            return None
        return _grid_origin(arr), tuple(int(s) for s in arr.shape)

    # ---------------- array metadata ----------------

    def write_array_meta(self, array_name: str, meta: dict[str, Any]) -> None:
        self._refuse_octree_write("writing the metadata of", array_name)
        segment = self._split_segment(array_name)
        if segment is not None:
            self.declare_link_segments(segment[0], {segment[1]: _json_safe(meta)})
            return
        # An existing chunk array takes its metadata directly on its own
        # ``attrs`` (the Zarr-spec location for per-array user metadata).
        # Checked BEFORE the batched queue, so a chunk array never routes
        # through the group-meta flush.
        sharded_arr = self._sharded_chunk_array(array_name)
        if sharded_arr is not None:
            _merge_attributes(sharded_arr, _json_safe(meta))
            return
        # Otherwise ``array_name`` is a group: an attribute namespace,
        # ``object_index``.  Batched-write
        # mode (see :meth:`batched_writes`): queue the full ``zarr.json``
        # content so it flushes in the gather instead of paying a sync
        # ``require_group + attrs.update`` (2-3 round-trips each on
        # cloud).  Merge with anything already queued for the same name
        # so successive ``write_array_meta`` calls within the block
        # compose, matching the existing ``attrs.update`` semantics.
        if self._pending_array_metas is not None:
            existing = self._pending_array_metas.get(array_name, {})
            merged = {**existing, **_json_safe(meta)}
            self._pending_array_metas[array_name] = merged
            return
        arr_group = self._zarr.require_group(array_name)
        _merge_attributes(arr_group, _json_safe(meta))

    def read_array_meta(self, array_name: str) -> dict[str, Any]:
        segment = self._split_segment(array_name)
        if segment is not None:
            return self._segment_meta(*segment)
        node = self._lookup_node(array_name)
        if not isinstance(node, (zarr.Group, zarr.Array)):
            return {}
        return _zvc.unwrap_array_meta(node.attrs)

    def array_exists(self, array_name: str) -> bool:
        segment = self._split_segment(array_name)
        if segment is not None:
            return segment[1] in self.link_segments(segment[0])
        return isinstance(
            self._lookup_node(array_name), (zarr.Group, zarr.Array)
        )

    # ---------------- standard Zarr v3 arrays (single array per path) ----------------
    #
    # The methods above address one CELL of a chunk-grid-shaped vlen
    # array.  The methods below write a whole typed Zarr v3 array at a
    # path — the shape used by object-level data (``object_index``,
    # ``object_attributes/<name>``), which has no spatial chunk grid.
    #
    # The batched-writes / batched-reads queues only cover the per-cell
    # path; these methods always execute synchronously.

    def write_array(
        self,
        path: str,
        data: Any,
        *,
        chunks: tuple[int, ...] | None = None,
        fill_value: Any = None,
        attributes: dict[str, Any] | None = None,
        compressors: Any = None,
        shards: tuple[int, ...] | None = None,
    ) -> None:
        """Write a chunked Zarr v3 array at ``path``.

        Args:
            path: Logical path of the array within this group, e.g.
                ``"object_attributes/intensity"``.  Intermediate path
                segments become Zarr groups if absent.
            data: Numpy-coercible array.  ``dtype`` and ``shape`` set
                the array's dtype and shape.
            chunks: Chunk shape.  Defaults to ``data.shape`` (single
                chunk).
            fill_value: Value Zarr returns for unwritten chunk positions.
                Special floats are JSON-string-encoded per spec
                (``"NaN"``, ``"Infinity"``, ``"-Infinity"``).
            attributes: Dict applied to the array's ``attributes`` block
                in its own ``zarr.json`` — the spec-blessed location for
                per-array user metadata.
            compressors: Override the codec pipeline.  ``None`` uses the
                active session codec (from :meth:`batched_writes`) or
                ``bytes`` + ``zstd`` with a checksum.
            shards: Outer chunk (shard) shape, a multiple of ``chunks``;
                ``None`` for one object per chunk.  Zarr's own
                ``sharding_indexed``, so any Zarr v3 reader reads it.
        """
        self._refuse_octree_write("writing", path)
        arr_data = np.asarray(data)
        if chunks is None:
            chunks = arr_data.shape if arr_data.shape else (1,)

        self._invalidate_node(path)
        parent_path, _, leaf = path.rpartition("/")
        parent = self._zarr.require_group(parent_path) if parent_path else self._zarr
        if leaf in parent:
            del parent[leaf]

        create_kwargs: dict[str, Any] = {
            "name": leaf,
            "shape": arr_data.shape,
            "chunks": chunks,
            "dtype": arr_data.dtype,
        }
        if fill_value is not None:
            create_kwargs["fill_value"] = fill_value
        if shards is not None:
            create_kwargs["shards"] = tuple(int(s) for s in shards)

        from zarr_vectors.encoding.compression import codecs_for_create_array
        create_kwargs["compressors"] = codecs_for_create_array(
            self._resolve_codecs(compressors)
        )

        arr = parent.create_array(**create_kwargs)
        arr[:] = arr_data

        if attributes:
            _merge_attributes(arr, _json_safe(attributes))

    def extend_array(
        self,
        path: str,
        rows: Any,
        *,
        attributes: dict[str, Any] | None = None,
        _node: Any = None,
    ) -> int:
        """Append ``rows`` along axis 0, leaving existing rows untouched.

        The cheap half of an append.  :meth:`write_array` recreates the
        array from a full in-memory copy, so growing one by read →
        concatenate → write costs the whole array on every call; a writer
        that appends once per spatial chunk therefore pays
        O(chunks x rows) over a build, and each call is slower than the
        last.  This resizes in place and writes only the new region, so
        the cost is the rows actually added — provided the array is
        chunked along axis 0, which is why :func:`write_object_attributes`
        gives its arrays a bounded row chunk when it creates them.

        Args:
            path: Logical path of an existing array.
            rows: Rows to append.  Tail dimensions must match the array's.
            attributes: Merged into the array's attributes block after the
                write.

        Returns:
            The array's new length along axis 0.

        Notes:
            An array whose attributes block records its own ``shape`` (what
            :meth:`write_array` stamps, and what the O(1) length readers key
            on) has it restamped from the resized array — so the recorded
            shape cannot drift from the real one across an append.

        Raises:
            StoreError: If ``path`` does not exist or is not an array.
            ValueError: If the tail dimensions do not match.
        """
        self._refuse_octree_write("appending to", path)
        # ``_node``: a caller that has just resolved the array hands it over
        # rather than paying a second lookup for it.
        arr = _node if _node is not None else self._require_array_node(path)
        row_data = np.asarray(rows)
        if tuple(row_data.shape[1:]) != tuple(arr.shape[1:]):
            raise ValueError(
                f"extend_array shape mismatch at {path!r}: existing "
                f"{arr.shape} vs new {row_data.shape} — tail dimensions "
                f"must match"
            )
        n0 = int(arr.shape[0])
        total = n0 + int(row_data.shape[0])
        stamped = dict(attributes) if attributes else {}
        if _zvc.has_field(arr.attrs, "shape"):
            stamped["shape"] = [total, *arr.shape[1:]]
        try:
            if total != n0:
                # One ``zarr.json`` write, not two.  ``resize`` saves a
                # shallow copy of this metadata, attributes dict included,
                # so staging the attributes on the handle first makes the
                # resize's own write carry them; a separate update after
                # it rewrote the document a second time.  Staged before
                # the rows land, exactly as the grown shape is.
                if stamped:
                    staged = _zvc.wrap_array_meta(
                        _json_safe(stamped), existing=arr.metadata.attributes,
                    )
                    arr.metadata.attributes.clear()
                    arr.metadata.attributes.update(staged)
                arr.resize((total,) + tuple(arr.shape[1:]))
                arr[n0:total] = row_data.astype(arr.dtype, copy=False)
            elif stamped:
                _merge_attributes(arr, _json_safe(stamped))
        finally:
            # Also on failure: a handle whose staged attributes never
            # reached the store must not keep answering with them.
            self._invalidate_node(path)
        return total

    def read_array(self, path: str) -> np.ndarray:
        """Read a chunked Zarr array at ``path`` as a numpy array."""
        cached = self._offline_array(path)
        if cached is not None:
            return np.asarray(cached)
        node = self._require_array_node(path)
        with reading_cell(self._full_path(path)):
            return np.asarray(node[:])

    def _offline_array(self, path: str) -> Any | None:
        """Whole-array value for ``path`` from the offline snapshot.

        Returns ``None`` when not offline, so callers fall through to
        their normal store read.  Offline, a value absent from the
        snapshot records a miss and raises — the same contract as
        :meth:`_lookup_node` and :meth:`read_bytes`.
        """
        offline = self._offline
        if offline is None:
            return None
        full = self._full_path(path)
        hit = offline.arrays.get(full)
        if hit is not None:
            return hit
        offline.misses.add(("array", full))
        raise StoreError(
            f"Offline read of array {full!r}: not in the prefetched "
            f"array snapshot."
        )

    def write_vlen_array(
        self,
        path: str,
        blobs: Sequence[bytes],
        *,
        chunks: int | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        """Write a 1D variable-length-bytes Zarr v3 array at ``path``.

        Each element of ``blobs`` becomes one row of the resulting
        array.  Mirrors the layout used by ``object_index/manifests``.

        Args:
            path: Logical path of the array.
            blobs: Iterable of bytes blobs.  Empty input writes no
                array (caller's responsibility to check).
            chunks: Elements per chunk.  Defaults to ``len(blobs)``
                (single chunk).
            attributes: Dict applied to the array's ``attributes`` block.
        """
        self._refuse_octree_write("writing", path)
        blob_list = list(blobs)
        n = len(blob_list)
        if n == 0:
            return

        self._invalidate_node(path)
        parent_path, _, leaf = path.rpartition("/")
        parent = self._zarr.require_group(parent_path) if parent_path else self._zarr
        if leaf in parent:
            del parent[leaf]

        chunk_size = chunks if chunks is not None else n
        from zarr_vectors.encoding.compression import default_compressors

        with warnings.catch_warnings():
            # vlen-bytes lacks a finalised V3 spec — see the matching
            # suppression in `_write_object_index_manifests`.
            warnings.simplefilter("ignore", UnstableSpecificationWarning)
            arr = parent.create_array(
                leaf,
                shape=(n,),
                chunks=(chunk_size,),
                dtype="bytes",
                serializer=VLenBytesCodec(),
                compressors=default_compressors(),
            )
            obj = np.empty(n, dtype=object)
            for i, blob in enumerate(blob_list):
                obj[i] = blob
            arr[:] = obj

        if attributes:
            _merge_attributes(arr, _json_safe(attributes))

    def read_vlen_array(self, path: str) -> list[bytes]:
        """Read a vlen-bytes Zarr array at ``path`` as a list of bytes."""
        cached = self._offline_array(path)
        if cached is not None:
            return [bytes(b) for b in cached]
        node = self._require_array_node(path)
        return [bytes(b) for b in node[:]]

    def read_vlen_array_raw(self, path: str, stop: int | None = None) -> Any:
        """Rows ``[0, stop)`` of a vlen-bytes array as zarr returns them:
        an object array, without :meth:`read_vlen_array`'s per-row
        ``bytes()`` conversion.
        """
        cached = self._offline_array(path)
        if cached is not None:
            rows = np.asarray(cached, dtype=object).reshape(-1)
            return rows if stop is None else rows[:stop]
        node = self._require_array_node(path)
        n = int(node.shape[0]) if stop is None else min(int(stop), int(node.shape[0]))
        if n == 0:
            return np.empty(0, dtype=object)
        return np.asarray(node[:n], dtype=object).reshape(-1)

    def read_vlen_element(self, path: str, index: int) -> bytes:
        """Read ONE element of the vlen-bytes array at ``path``.

        Kept distinct from :meth:`read_vlen_array` so the online path
        still fetches a single element rather than the whole array —
        ``object_index/manifests`` has one row per object, so reading it
        whole to answer a by-id lookup would not scale.  Offline the
        distinction is moot: the snapshot holds the array entire, and
        this just indexes into it.
        """
        offline = self._offline_rows(path, [int(index)])
        if offline is not None:
            return offline[0]
        node = self._require_array_node(path)
        # Slice-then-extract, never scalar-index: see core._vlen.
        return _vlen_region_to_bytes(node[index:index + 1])

    def _offline_rows(self, path: str, indices: Sequence[int]) -> list[bytes] | None:
        """``indices`` of the vlen array at ``path`` from the offline
        snapshot, or ``None`` when not offline.

        Served from the whole array when the snapshot holds it, else from
        the rows a fetch selected -- which is what keeps a by-id read of
        twenty-one million manifests from reading twenty-one million
        manifests.  A row the snapshot lacks records a *row* miss, so the
        next round fetches exactly those rows by coordinate selection,
        and then raises: same contract as :meth:`_offline_array`.
        """
        offline = self._offline
        if offline is None:
            return None
        full = self._full_path(path)
        whole = offline.arrays.get(full)
        if whole is not None:
            return [_vlen_region_to_bytes(whole[i:i + 1]) for i in indices]
        held = getattr(offline, "rows", None)
        known = held.get(full, {}) if held else {}
        missing = [int(i) for i in indices if int(i) not in known]
        if not missing:
            return [bytes(known[int(i)]) for i in indices]
        offline.misses.update((_MISS_ROW, full, i) for i in missing)
        raise StoreError(
            f"Offline read of {len(missing)} row(s) of {full!r}: not in the "
            f"prefetched snapshot."
        )

    def read_vlen_elements(self, path: str, indices: Sequence[int]) -> list[bytes]:
        """Read MANY elements of the vlen-bytes array at ``path``, at once.

        The plural form exists because the singular one, called in a
        loop, is one request per element — which is exactly the shape a
        selective read is trying to avoid.  One coordinate selection
        fetches only the zarr chunks the wanted rows actually fall in,
        so reading a hundred of twenty-one million object manifests costs
        a handful of reads rather than a hundred, or than all of them.

        Results are returned in the order of ``indices``, so a caller can
        zip them against the ids that produced them without re-sorting.
        """
        if not len(indices):
            return []
        offline = self._offline_rows(path, indices)
        if offline is not None:
            return offline
        from zarr_vectors.core._batch_reader import direct_elements

        node = self._require_array_node(path)
        idx = np.asarray(indices, dtype=np.int64)
        direct = direct_elements(node, idx)
        if direct is not None:
            return [bytes(b) for b in direct]
        try:
            selected = node.get_coordinate_selection((idx,))
        except Exception:
            # Not every store supports coordinate selection; one read per
            # element is slower but identical in result.
            with reading_cell(self._full_path(path)):
                return [
                    _vlen_region_to_bytes(node[int(i):int(i) + 1]) for i in indices
                ]
        return [bytes(b) for b in np.asarray(selected).ravel()]

    # ---------------- native-sharded chunk array (sharding_indexed) -------

    def create_sharded_chunk_array(
        self,
        array_name: str,
        grid_shape: tuple[int, ...],
        *,
        shard_shape: tuple[int, ...] | None = None,
        origin: tuple[int, ...] | None = None,
        compressors: list[dict[str, Any]] | None = None,
        attributes: dict[str, Any] | None = None,
        octree: Any = _ABSENT,
    ) -> None:
        """Allocate a vlen-bytes Zarr array for per-chunk blobs.

        A single Zarr v3 array whose shape equals the level's chunk
        grid; each cell holds one Zarr Vectors spatial chunk's payload.  When
        ``shard_shape`` is provided the ``sharding_indexed`` codec packs
        many cells into a single storage object — the standard cloud
        layout described in
        :doc:`/spec/chunking/sharding`.

        Args:
            array_name: Logical path of the array, e.g. ``"vertices"``
                or ``"links/0/0.0.+1"``.  Intermediate path segments become
                Zarr sub-groups if absent.
            grid_shape: Number of chunks along each spatial axis at
                this level.  Computed via
                :func:`zarr_vectors.spatial.chunking.compute_grid_shape`.
            shard_shape: Outer-chunk shape in *inner-chunk* units.
                ``None`` (default) creates an unsharded array — one
                storage object per Zarr Vectors chunk, same I/O cost as the
                legacy layout but already in the new structural form.
                A typical cloud workload uses ``(8, 8, 8)``: 512 Zarr Vectors
                chunks per storage object.
            compressors: BytesBytes compressor list (already stripped of
                the ``bytes`` serializer, i.e. the ``create_array``
                ``compressors=`` form).  ``None`` leaves the codec
                pipeline at vlen-bytes only (no compression) — matching
                the historical no-compression default of the earlier
                per-chunk-array writer.
                Pass ``[]`` for the same effect explicitly, or a
                ``[{"name": "zstd", ...}]``-style list to compress.
            attributes: Per-array metadata merged into the array's
                ``zarr.json`` ``attributes`` block (the standard Zarr
                v3 location for user metadata).
            octree: The ``octree_sharding`` codec's configuration, or ``None`` for
                ``sharding_indexed`` (for :func:`zarr_vectors.sharding.set_octree`);
                omitted, the store's marker decides (:meth:`_store_octree`).
        """
        ndim = len(grid_shape)
        if shard_shape is not None and len(shard_shape) != ndim:
            raise StoreError(
                f"shard_shape rank {len(shard_shape)} != grid_shape "
                f"rank {ndim} for array {array_name!r}"
            )

        if self._split_segment(array_name) is not None:
            raise StoreError(
                f"{array_name!r} is a segment of a links array, not an array; "
                f"create it with arrays.create_links_array"
            )
        parent_path, _, leaf = array_name.rpartition("/")
        parent = (
            self._zarr.require_group(parent_path) if parent_path else self._zarr
        )
        # Replace whatever sat at this path (legacy group, prior array)
        # before creating the new sharded array.
        if leaf in parent:
            del parent[leaf]

        create_kwargs: dict[str, Any] = {
            "shape": grid_shape,
            "chunks": (1,) * ndim,
            "dtype": "bytes",
            "serializer": VLenBytesCodec(),
            # Default to no compression (vlen-bytes only).  Omitting the
            # kwarg would let zarr add its default zstd; we instead honor
            # the session's resolved codecs so the layout matches the
            # historical uncompressed default and only compresses when
            # the caller asked for it.
            "compressors": list(compressors) if compressors else [],
        }
        if shard_shape is not None:
            # Zarr 3.2 high-level ``shards=`` kwarg: wraps the inner
            # ``chunks=`` codec in ``sharding_indexed`` automatically.
            octree = self._store_octree() if octree is _ABSENT else octree
            _shard(create_kwargs, ndim, shard_shape, octree)

        # Every attribute is passed to ``create_array`` rather than
        # assigned afterwards: each ``arr.attrs[...] = ...`` rewrites the
        # whole ``zarr.json``, so assigning them post-hoc cost one store
        # write per attribute on top of the creation itself — three writes
        # of the same object where one does.  Writers that allocate an
        # array per offsets segment pay that per array.
        initial_attrs: dict[str, Any] = self._initial_presence_attrs()
        # Store the grid origin so cell ``index = coord - origin``.
        # Only when non-trivial — a zero origin is the common case
        # and its absence means "coords are array indices".
        if origin is not None and any(int(o) != 0 for o in origin):
            initial_attrs[_CHUNK_GRID_ORIGIN_ATTR] = [int(o) for o in origin]
        create_kwargs["attributes"] = _alloc_attrs(initial_attrs, attributes)

        self._invalidate_node(array_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UnstableSpecificationWarning)
            arr = parent.create_array(leaf, **create_kwargs)
        # Seed the cache with the handle we just built: the writes that
        # follow (one per cell of this array) would otherwise each re-read
        # the ``zarr.json`` we have in hand.
        if self._node_cache is not None:
            self._node_cache[self._full_path(array_name)] = arr
        if self._new_link_arrays is not None:
            self._new_link_arrays.add(self._full_path(array_name))

    def _store_octree(self) -> dict[str, Any] | None:
        """The store's octree marker (root ``zarr_vectors.octree_sharding``) or None
        (bare group, or no key), cached per group.  Other read failures raise
        uncached, so a failed request never allocates ``sharding_indexed`` arrays."""
        from zarr.errors import GroupNotFoundError

        if "_octree_sharding" in self.__dict__:
            return self.__dict__["_octree_sharding"]
        try:
            root = zarr.open_group(
                self._zarr.store, path="/", mode="r", zarr_format=3,
                use_consolidated=False,
            )
        except GroupNotFoundError:  # a bare group: no store root to ask, so unmarked
            block = {}
        else:
            block = root.attrs.get("zarr_vectors") or {}
        octree = block.get("octree_sharding")
        octree = dict(octree) if octree is not None else None
        self.__dict__["_octree_sharding"] = octree
        return octree

    def create_sharded_chunk_arrays(
        self,
        arrays: Sequence[tuple[str, dict[str, Any] | None]],
        grid_shape: tuple[int, ...],
        *,
        shard_shape: tuple[int, ...] | None = None,
        origin: tuple[int, ...] | None = None,
        compressors: list[dict[str, Any]] | None = None,
        replace: Sequence[str] | set[str] = (),
    ) -> None:
        """:meth:`create_sharded_chunk_array` for several arrays at once.

        One ``zarr.json`` per array still has to be written, but they are
        independent, so they go out in one gather rather than through a
        blocking ``sync()`` each -- which is the difference between
        allocating a links family of 1,700 offsets arrays in a second and
        in a minute.

        ``arrays`` is ``[(array_name, attributes), ...]``; ``replace``
        names those whose existing node must be dropped first (the
        caller has looked, so this does not look again).
        """
        import asyncio

        from zarr_vectors.core._zarr_compat import sync

        if not arrays:
            return
        ndim = len(grid_shape)
        if shard_shape is not None and len(shard_shape) != ndim:
            raise StoreError(
                f"shard_shape rank {len(shard_shape)} != grid_shape "
                f"rank {ndim}"
            )
        # Every parent group first, once each: the arrays are created by
        # path below, and a node created under a group that does not
        # exist has no hierarchy to be found in.
        for parent_path in sorted({name.rpartition("/")[0] for name, _ in arrays}):
            if parent_path:
                self._zarr.require_group(parent_path)
        for array_name in replace:
            parent_path, _, leaf = array_name.rpartition("/")
            parent = self._zarr[parent_path] if parent_path else self._zarr
            if leaf in parent:
                del parent[leaf]

        base_kwargs: dict[str, Any] = {
            "shape": grid_shape,
            "chunks": (1,) * ndim,
            "dtype": "bytes",
            "serializer": VLenBytesCodec(),
            "compressors": list(compressors) if compressors else [],
        }
        if shard_shape is not None:
            _shard(base_kwargs, ndim, shard_shape, self._store_octree())
        base_attrs: dict[str, Any] = self._initial_presence_attrs()
        if origin is not None and any(int(o) != 0 for o in origin):
            base_attrs[_CHUNK_GRID_ORIGIN_ATTR] = [int(o) for o in origin]

        for array_name, _ in arrays:
            self._invalidate_node(array_name)

        # The first array goes through zarr, which settles everything
        # about the layout -- codecs, dtype, chunk grid -- into one
        # metadata object.  Every other array in the batch IS that
        # metadata with its own attributes, so the rest are written as
        # their ``zarr.json`` directly, all in one gather, and wrapped in
        # handles without a round-trip: what zarr's ``create_array`` does
        # per array is parse the same arguments, probe the store for an
        # existing node, and write the same document, which for a links
        # family of 1,700 arrays was twelve seconds.
        import dataclasses

        from zarr_vectors.core._zarr_compat import AsyncArray, default_buffer_prototype

        first_name, first_attributes = arrays[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UnstableSpecificationWarning)
            first = self._zarr.create_array(
                first_name,
                **base_kwargs,
                attributes=_alloc_attrs(base_attrs, first_attributes),
            )
        handles: list[tuple[str, zarr.Array]] = [(first_name, first)]
        rest = arrays[1:]
        if rest:
            template = first.metadata
            prototype = default_buffer_prototype()
            store = self._zarr.store
            puts: list[tuple[str, Any]] = []
            for array_name, attributes in rest:
                meta = dataclasses.replace(
                    template,
                    attributes=_alloc_attrs(base_attrs, attributes),
                )
                store_path = self._zarr.store_path / array_name
                key = f"{store_path.path}/zarr.json" if store_path.path else "zarr.json"
                with quiet_unstable_dtype():
                    puts.append((key, meta.to_buffer_dict(prototype)["zarr.json"]))
                handles.append((
                    array_name,
                    zarr.Array(AsyncArray(metadata=meta, store_path=store_path)),
                ))

            async def _put_all() -> None:
                await asyncio.gather(*(store.set(key, buf) for key, buf in puts))

            sync(_put_all())
        if self._node_cache is not None:
            for array_name, handle in handles:
                self._node_cache[self._full_path(array_name)] = handle

    def _lookup_node(self, path: str) -> zarr.Array | zarr.Group | None:
        """Return the Zarr node at ``path``, or ``None`` if absent.

        The single node-resolution path for this class.  Two properties
        matter for throughput, because every per-cell write resolves a
        node first:

        - **One store read, not two.**  ``path in self._zarr`` and
          ``self._zarr[path]`` each cost a full ``zarr.json`` GET, and
          ``__getitem__`` already raises ``KeyError`` for an absent path
          — so the membership test ahead of it doubled the reads for no
          extra information.
        - **Cached inside a batched-writes block.**  A write session
          resolves the same handful of arrays thousands of times (once
          per queued cell), and within the block those nodes are created
          by us and cannot change underneath us.  Only ``zarr.Array``
          nodes are cached: a *negative* result would go stale the moment
          an array is created at the path, and a group node is cheap to
          re-resolve.  The cache lives exactly as long as the block (see
          :meth:`batched_writes`), so no handle outlives the session that
          made it.  Mutators invalidate it — see :meth:`_invalidate_node`.
        - **Authoritative inside an offline-reads block.**  When
          ``_offline_reads`` is set the cache is the whole world: it was
          filled up-front by the async primer, so a hit for an absent
          path is the ``_ABSENT`` marker rather than nothing at all, and
          a genuine miss is a bug in the prefetch plan.  Falling through
          to the store there would issue exactly the synchronous GET the
          async path exists to avoid, so it raises instead.
        """
        offline = self._offline
        if offline is None:
            from zarr_vectors._query_nodes import lookup

            primed = lookup(self._zarr.store, self._full_path(path))
            if primed is not None:
                return None if primed is _ABSENT else primed
        if offline is not None:
            full = self._full_path(path)
            hit = offline.nodes.get(full)
            if hit is not None:
                return None if hit is _ABSENT else hit
            # Record the miss, then answer "absent" rather than raising.
            #
            # Unlike a chunk read, an unresolved node can be answered
            # speculatively without risking a wrong result: only a pass
            # that records *no* misses is ever accepted (see
            # :func:`zarr_vectors.core.aio.read_async`), so a branch
            # taken on a wrong "absent" is discarded and re-run once the
            # node is in the snapshot.
            #
            # It also matters for speed.  Readers probe families of
            # candidate paths — the 26 neighbour offsets under
            # ``links/<delta>/`` among them — and raising at the first
            # would reveal one path per round. Continuing surfaces the
            # whole family in a single pass instead.
            offline.misses.add(full)
            return None
        cache = self._node_cache
        # Keyed root-relative, like the offline snapshot: a read-only
        # cache is shared with every Group derived from this one, and a
        # bare relative path means different nodes from different points
        # in the tree (root's "vertices" is not level 0's "vertices").
        cache_key = self._full_path(path) if cache is not None else path
        if cache is not None:
            hit = cache.get(cache_key)
            if hit is not None:
                return None if hit is _ABSENT else hit
        with reading_metadata(self._full_path(path)):
            try:
                node = resolve_local_node(self._zarr, path)
            except NotImplementedError:
                try:
                    node = self._zarr[path]
                except KeyError:
                    node = None
        if offline is None:
            from zarr_vectors._query_nodes import remember

            remember(self._zarr.store, self._full_path(path), _ABSENT if node is None else node)
        if node is None:
            return None
        if cache is not None and (
            isinstance(node, zarr.Array) or self._node_cache_readonly
        ):
            cache[cache_key] = node
        return node

    def _clear_fragments_tile(self) -> None:
        """Drop this level's ``fragments_tile`` claim, if it holds one.

        Called from :meth:`write_bytes` for the two arrays the claim is
        about.  That is the total chokepoint — ``write_chunk_vertices``
        and ``write_chunk_fragments`` both persist through it, and a
        batched write queues through it too — so a claim cannot outlive
        the layout it describes.

        Cheap by construction: the level group's attributes are already
        in memory, and the store write happens at most once per handle
        and only for a level that actually carries the flag.  A writer
        stamping the flag *after* its chunk writes therefore trips this
        once, harmlessly, while the flag is still absent.
        """
        if self._tiling_claim_settled:
            return
        self._tiling_claim_settled = True
        self._drop_level_claim("fragments_tile")

    def _clear_link_fragments_aligned(self) -> None:
        """Drop this level's ``link_fragments_aligned`` claim, if it holds one.

        :meth:`_clear_fragments_tile` for the claim that link fragment
        ``k`` of a chunk's intra-chunk link cell is exactly the records
        owned by vertex fragment ``k``.  Called from the same chokepoint,
        for the writes that can break it -- see
        :func:`_breaks_link_alignment`.
        """
        if self._alignment_claim_settled:
            return
        self._alignment_claim_settled = True
        self._drop_level_claim("link_fragments_aligned")

    def _refuse_octree_write(self, verb: str, name: str) -> None:
        """Refuse a write to an octree level (:mod:`zarr_vectors.octree_chunks.guard`)."""
        from zarr_vectors.octree_chunks.guard import is_octree_level, refuse_octree_write

        if is_octree_level(self):
            refuse_octree_write(self, f"{verb} {name}")

    def _refuse_shared_shard_write(self, array_name: str, arr: zarr.Array) -> None:
        """Refuse a one-cell write that another worker's write could undo.

        Writing a cell of a sharded array rewrites its whole shard.  A level
        with presence deferred is being written by many workers, so there the
        write must be in a :meth:`shard_transaction`, or the level declared
        with ``defer_presence(..., whole_shards=True)``.
        """
        if self._shard_txn is not None or not self.presence_deferred():
            return
        if arr.shards is None or max(arr.shards) == 1:
            return
        level = self._zarr.attrs.get(_LEVEL_META_KEY) or {}
        if level.get(_SHARD_WRITERS_ATTR) == _WHOLE_SHARDS:
            return
        from zarr_vectors.octree_chunks.guard import is_converting

        if is_converting(self):   # a coordinator repacking or converting
            return
        raise StoreError(
            f"Cannot write cells of the sharded array {array_name!r} one at a "
            f"time while the level's presence is deferred: workers sharing a "
            f"shard overwrite each other's cells. Write inside "
            f"shard_transaction(), or, if every shard is written by one worker "
            f"only, declare the level with defer_presence(level, "
            f"whole_shards=True)"
        )

    def _drop_level_claim(self, key: str) -> None:
        """Remove ``key`` from this level's metadata when it is set."""
        try:
            level = self._zarr.attrs.get(_LEVEL_META_KEY)
        except Exception:
            return
        if not isinstance(level, dict) or not level.get(key):
            return
        self._zarr.attrs.update({
            _LEVEL_META_KEY: {k: v for k, v in level.items() if k != key},
        })

    def _invalidate_node(self, path: str) -> None:
        """Drop ``path`` and everything beneath it from the node cache.

        Called by every method that creates, replaces, or deletes a node,
        so a cached handle can never outlive the node it points at.
        """
        full = self._full_path(path)
        prefix = f"{full}/"
        if self._link_arrays:
            for key in [k for k in self._link_arrays if k == full or k.startswith(prefix)]:
                del self._link_arrays[key]
        if self._new_link_arrays:
            self._new_link_arrays -= {
                k for k in self._new_link_arrays if k == full or k.startswith(prefix)
            }
        # The id table is a node like any other, so a write that
        # replaces it must drop the lookup built from it.
        self._object_id_lookup_cache = None
        for cache in (self._node_cache, self._listing_cache, self._spec_cache):
            if not cache:
                continue
            for key in [
                k for k in cache if k == full or k.startswith(prefix)
            ]:
                del cache[key]

    def presence_deferred(self) -> bool:
        """Whether this level declares its presence deferred.

        See :func:`zarr_vectors.building.defer_presence`.  Read from the
        handle's metadata, so only as fresh as the handle: open the level
        after the coordinator declares.
        """
        try:
            level = self._zarr.attrs.get(_LEVEL_META_KEY) or {}
            return level.get(_PRESENCE_DECL_ATTR) == _PRESENCE_DEFERRED
        except Exception:  # noqa: BLE001 - a node with no readable attrs
            return False

    def _initial_presence_attrs(self) -> dict[str, Any]:
        """A new chunk array's presence attrs: an empty manifest, or none in
        a deferred level (absence tells readers to ask the store)."""
        return {} if self.presence_deferred() else {_NONEMPTY_CHUNKS_ATTR: []}

    def _sharded_chunk_array(self, array_name: str) -> zarr.Array | None:
        """Return the multidim vlen-bytes Zarr array at ``array_name``
        (the per-spatial-chunk layout), else ``None``.

        ``None`` means the path is absent or holds a group — a family
        group such as ``links/<delta>``, never a chunk array.
        """
        node = self._lookup_node(array_name)
        return node if isinstance(node, zarr.Array) else None

    def derive_nonempty_chunks(
        self,
        array_name: str,
        *,
        on_sharded: Literal["derive", "skip", "raise"] = "derive",
    ) -> list[str]:
        """Rebuild ``array_name``'s ``nonempty_chunks`` from what is on disk.

        The coordinator half of ``write_bytes(..., record_presence=False)``.
        Candidate cells come from one store listing and are read in one
        batch, so cells holding an empty payload are not recorded.  For a
        sharded array each listed shard is answered from its index (see
        ``docs/spec/chunking/sharding.md``).  Not reported to
        :func:`observe_presence_writes`.

        Args:
            on_sharded: For a natively sharded array: ``"derive"`` rebuilds
                it, ``"skip"`` returns the recorded manifest unchanged,
                ``"raise"`` raises
                :class:`~zarr_vectors.exceptions.ShardedPresenceError`.

        Returns the sorted keys now recorded; raises :class:`StoreError`
        if ``array_name`` is not a chunk array.
        """
        segment = self._split_segment(array_name)
        if segment is not None:
            # The list is the array's; the answer is the segment's own.
            self.derive_nonempty_chunks(segment[0], on_sharded=on_sharded)
            return self.list_chunks(array_name)
        arr = self._sharded_chunk_array(array_name)
        if arr is None:
            raise StoreError(
                f"{array_name!r} in {self._zarr.path or '<root>'} is not a "
                f"chunk array; nothing to derive presence for"
            )
        shards = getattr(arr, "shards", None)
        if shards is not None:
            if on_sharded == "skip":
                return sorted(_zvc.get_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR, []) or [])
            if on_sharded == "raise":
                raise ShardedPresenceError(
                    f"Cannot derive presence for {array_name!r} in "
                    f"{self._zarr.path or '<root>'}: it is natively sharded "
                    f"and on_sharded='raise' was requested. Pass "
                    f"on_sharded='derive' (the default) to rebuild it, or "
                    f"'skip' to leave this array's manifest alone."
                )
            keys = self._derive_presence_sharded(arr, array_name, tuple(shards))
            _zvc.set_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR, sorted(keys))
            return sorted(keys)
        keys = self._presence_from_store(array_name, arr, verify=True)
        _zvc.set_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR, keys)
        return keys

    def _stored_cell_keys(self, array_name: str, arr: zarr.Array) -> list[str]:
        """Chunk keys of the cell objects an unsharded array has: one listing,
        no cell reads (so a cell stored empty is still listed)."""
        base = self._zarr.path.strip("/")
        prefix = f"{base}/{array_name}/c/" if base else f"{array_name}/c/"
        origin = _grid_origin(arr)
        candidates: list[str] = []
        for stored in _list_store_prefix(self._zarr.store, prefix):
            parts = stored[len(prefix):].split("/")
            if len(parts) != arr.ndim:
                continue
            try:
                index = tuple(int(p) for p in parts)
            except ValueError:
                continue
            coords = (
                index if origin is None
                else tuple(i + o for i, o in zip(index, origin))
            )
            candidates.append(_format_chunk_key(coords))
        return candidates

    def _presence_from_store(
        self, array_name: str, arr: zarr.Array, *, verify: bool,
    ) -> list[str]:
        """``array_name``'s populated cells from the store, sorted.
        ``verify=True`` reads each unsharded candidate and drops empty ones;
        ``verify=False`` trusts the listing.  Sharded arrays are always read."""
        shards = getattr(arr, "shards", None)
        if shards is not None:
            return sorted(
                self._derive_presence_sharded(arr, array_name, tuple(shards))
            )
        candidates = self._stored_cell_keys(array_name, arr)
        if not verify or not candidates:
            return sorted(candidates)
        from zarr_vectors.core._batch_reader import flush_prefetch

        # flush_prefetch omits cells that read back empty or missing.
        cells = flush_prefetch(self._zarr, [(array_name, candidates)])
        return sorted(
            chunk_key for (_name, chunk_key), data in cells.items() if data
        )

    def _array_has_stored_data(self, array_name: str) -> bool:
        """Whether ``array_name`` has any chunk object on disk, asked of the
        store because ``nonempty_chunks`` may under-report.  Stops at the
        first key."""
        from zarr_vectors.core._zarr_compat import sync

        base = self._zarr.path.strip("/")
        prefix = f"{base}/{array_name}/c/" if base else f"{array_name}/c/"
        return bool(sync(_any_key_under(self._zarr.store, prefix)))

    def _derive_presence_sharded(
        self, arr: zarr.Array, array_name: str, shards: tuple[int, ...],
    ) -> set[str]:
        """The sharded half of :meth:`derive_nonempty_chunks`: stored keys
        name shards; each is answered from its index, or by reading its
        cell region whole (see :meth:`_shard_presence`)."""
        base = self._zarr.path.strip("/")
        prefix = f"{base}/{array_name}/c/" if base else f"{array_name}/c/"
        origin = _grid_origin(arr)
        ndim = arr.ndim

        listed: list[tuple[int, ...]] = []
        for stored in _list_store_prefix(self._zarr.store, prefix):
            parts = stored[len(prefix):].split("/")
            if len(parts) != ndim:
                continue
            try:
                listed.append(tuple(int(p) for p in parts))
            except ValueError:
                continue

        keys: set[str] = set()
        for cells in self._shard_presence(arr, shards, listed).values():
            for index in cells:
                coords = (
                    index if origin is None
                    else tuple(i + o for i, o in zip(index, origin))
                )
                keys.add(_format_chunk_key(coords))
        return keys

    def _shard_presence(
        self, arr: zarr.Array, shards: tuple[int, ...], shard_indices: list[tuple[int, ...]],
    ) -> dict[tuple[int, ...], list[tuple[int, ...]]]:
        """The cells (array indices) each shard holds with a payload, from
        :func:`~zarr_vectors.core._cells_on_disk.shard_cells` where the
        index is readable, else by reading the shard's region whole."""
        from zarr_vectors.core._cells_on_disk import shard_cells

        shape = arr.shape
        by_index = shard_cells(arr, shard_indices) if shard_indices else {}
        out: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for shard_index in shard_indices:
            cells = None if by_index is None else by_index.get(shard_index)
            if cells is not None:
                out[shard_index] = [tuple(c) for c in cells.tolist()]
                continue
            # Clip to the array: edge shards (or ones larger than the
            # array) are only partly in bounds.
            starts = tuple(i * s for i, s in zip(shard_index, shards))
            stops = tuple(
                min(start + s, dim)
                for start, s, dim in zip(starts, shards, shape)
            )
            found: list[tuple[int, ...]] = []
            out[shard_index] = found
            if any(stop <= start for start, stop in zip(starts, stops)):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UnstableSpecificationWarning)
                block = np.asarray(
                    arr[tuple(slice(a, b) for a, b in zip(starts, stops))]
                )
            for offset in np.ndindex(block.shape):
                if block[offset]:
                    found.append(tuple(a + o for a, o in zip(starts, offset)))
            del block
        return out

    def read_array_attrs(self, path: str) -> dict[str, Any]:
        """Read the ``attributes`` block of a Zarr array at ``path``.

        Returns ``{}`` for missing paths or paths that point at a group
        rather than an array.
        """
        node = self._lookup_node(path)
        if not isinstance(node, zarr.Array):
            return {}
        return _zvc.unwrap_array_meta(node.attrs)

    def read_array_fill_value(self, path: str) -> Any:
        """Return the ``fill_value`` of the standard Zarr array at ``path``.

        ``fill_value`` lives at the top level of the array's ``zarr.json``
        (not in the user ``attributes`` block), so this helper exists
        alongside :meth:`read_array_attrs` rather than being folded into
        it.  Raises :class:`StoreError` if ``path`` is missing or points
        at a group.
        """
        return self._require_array_node(path).fill_value

    def standalone_array_exists(self, path: str) -> bool:
        """``True`` when ``path`` points at a Zarr array (not a group), or
        names a segment a packed links array declares.

        Counterpart to :meth:`array_exists`, which reports ``True`` for
        either node type.
        """
        segment = self._split_segment(path)
        if segment is not None:
            return segment[1] in self.link_segments(segment[0])
        return isinstance(self._lookup_node(path), zarr.Array)

    def _require_array_node(self, path: str) -> zarr.Array:
        node = self._lookup_node(path)
        if node is None:
            raise StoreError(
                f"Array {path!r} not found in {self._zarr.path or '<root>'}"
            )
        if not isinstance(node, zarr.Array):
            raise StoreError(
                f"{path!r} is a {type(node).__name__}, not an Array"
            )
        return node

    def _resolve_codecs(
        self, compressors: Any,
    ) -> list[dict[str, Any]]:
        """Pick effective codecs: explicit override > session codec > zstd."""
        from zarr_vectors.encoding.compression import resolve_compressor

        if compressors is not None:
            return resolve_compressor(compressors)
        if self._active_codecs is not None:
            return self._active_codecs
        return resolve_compressor("zstd")

    # ---------------- delete ----------------

    def delete_subtree(self, name: str) -> None:
        self._refuse_octree_write("deleting", name)
        segment = self._split_segment(name)
        if segment is not None:
            self.drop_link_segments(segment[0], [segment[1]])
            return
        self._invalidate_node(name)
        if name in self._zarr:
            del self._zarr[name]

    # ---------------- path / url ----------------

    @property
    def path(self) -> Path:
        store = self._zarr.store
        if not isinstance(store, LocalStore):
            raise StoreError(
                f"Group.path is only available for LocalStore; got "
                f"{type(store).__name__}. Use Group.url instead."
            )
        root = _local_root(store)
        if self._zarr.path:
            return root.joinpath(*self._zarr.path.strip("/").split("/"))
        return root

    @property
    def url(self) -> str:
        store = self._zarr.store
        if isinstance(store, LocalStore):
            base = _local_root(store).absolute().as_uri()
        else:
            base = repr(store)
        if self._zarr.path:
            return f"{base.rstrip('/')}/{self._zarr.path.strip('/')}"
        return base

    @property
    def prefix(self) -> str:
        return self._zarr.path

    # ---------------- back-compat shims (used by lazy/) ----------------

    @property
    def backend(self) -> _BackendShim:
        return _BackendShim(self._zarr.store)

    @property
    def _backend(self) -> _BackendShim:  # noqa: D401  (legacy callers)
        return _BackendShim(self._zarr.store)

    @property
    def zarr_group(self) -> zarr.Group:
        """The underlying :class:`zarr.Group`."""
        return self._zarr

    # ---------------- repr ----------------

    def __repr__(self) -> str:
        return f"Group({self.url!r})"


# ===================================================================
# .attrs dict-like wrapper
# ===================================================================


class _Attrs:
    """Dict-like wrapper around :attr:`zarr.Group.attrs`.

    The wrapper exists for API parity with the legacy on-disk-JSON
    ``_Attrs`` — callers use ``attrs.to_dict()``, ``attrs.update(d)``,
    ``attrs[k]``, ``attrs.get(k, default)``, ``k in attrs``.
    """

    def __init__(self, zarr_attrs: Any, node: Any = None) -> None:
        self._attrs = zarr_attrs
        self._node = node

    def __getitem__(self, key: str) -> Any:
        return self._attrs[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._attrs[key] = _json_safe_value(value)

    def __contains__(self, key: str) -> bool:
        return key in self._attrs

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self._attrs[key]
        except KeyError:
            return default

    def update(self, other: dict[str, Any]) -> None:
        if self._node is None:
            self._attrs.update(_json_safe(other))
        else:
            _merge_attributes(self._node, _json_safe(other))

    def to_dict(self) -> dict[str, Any]:
        return dict(self._attrs)

    def __repr__(self) -> str:
        return f"_Attrs({dict(self._attrs)!r})"


# ===================================================================
# Back-compat shim for `group._backend.url` / `Group._from_backend`
# ===================================================================


class _BackendShim:
    """Minimal compat shim for callers that reach for ``group._backend``.

    Provides the ``url`` accessor and identity needed by
    :class:`Group._from_backend`.  Anything else raises ``AttributeError``
    so we notice if some caller depends on the deeper legacy surface.
    """

    def __init__(self, store: Any) -> None:
        self._store = store

    @property
    def url(self) -> str:
        if isinstance(self._store, LocalStore):
            return _local_root(self._store).absolute().as_uri()
        return repr(self._store)

    def close(self) -> None:
        try:
            close = getattr(self._store, "close", None)
            if close is not None:
                close()
        except Exception:  # pragma: no cover  (defensive)
            pass


# ===================================================================
# Helpers
# ===================================================================


def _local_root(store: LocalStore) -> Path:
    raw = store.root
    return raw if isinstance(raw, Path) else Path(raw)


# Per-array attribute name listing which chunk keys hold non-empty
# payload in a native-sharded array.  Vlen-bytes fill_value is ``b""``
# (indistinguishable from an explicitly-empty write), so we keep a
# tiny sidecar so ``list_chunks`` / ``chunk_exists`` stay O(1) without
# scanning every shard tail.
_NONEMPTY_CHUNKS_ATTR = "nonempty_chunks"

#: Level-group attribute declaring that the level's presence is deferred
#: to a coordinator: its per-chunk arrays carry no ``nonempty_chunks``
#: while it is set, so no write touches state shared between cells, and
#: readers derive presence from the store instead.  Set by
#: :func:`zarr_vectors.building.defer_presence`, cleared by the level-wide
#: :func:`zarr_vectors.building.rebuild_presence`.
#: Field of the level's ``zarr_vectors`` block declaring presence deferred
#: (top-level ``zarr_vectors_presence`` before format 0.10.0).
_PRESENCE_DECL_ATTR = "presence"
_PRESENCE_DEFERRED = "deferred"
_SHARD_WRITERS_ATTR = "shard_writers"   # level key, only while deferred
_WHOLE_SHARDS = "whole_shards"


class PresenceEvent(NamedTuple):
    """One stamp applied to an array's ``nonempty_chunks`` manifest, as
    delivered by :func:`observe_presence_writes`.  ``present`` is True when
    the key was added, False when discarded.
    """

    array_name: str
    chunk_key: str
    present: bool


# Installed by :func:`observe_presence_writes`.  A list rather than a
# single slot so the block nests, and module-level rather than per-Group
# because the writers that stamp are spread across Group, the batch
# flush and apply_presence.
_presence_observers: list[Callable[[PresenceEvent], None]] = []


@contextmanager
def observe_presence_writes(
    callback: Callable[[PresenceEvent], None],
) -> Iterator[None]:
    """Call ``callback`` for every incremental ``nonempty_chunks`` stamp.

    A test instrument for asserting where a stamp happened (inside a lock,
    on which thread).  ``callback`` runs synchronously on the writing
    thread as the stamp lands; keep it cheap, since an exception
    propagates into the writer.  Covers :meth:`Group.write_bytes`,
    :meth:`Group.write_cells`, :meth:`Group.apply_presence` and the
    :meth:`Group.batched_writes` flush, not
    :meth:`Group.derive_nonempty_chunks`.  Blocks nest.

    Example::

        seen = []
        with observe_presence_writes(seen.append):
            write_chunk_vertices(level_group, (0, 0, 0), positions)
        assert [e.chunk_key for e in seen] == ["0.0.0"]
    """
    _presence_observers.append(callback)
    try:
        yield
    finally:
        _presence_observers.remove(callback)


def _emit_presence(array_name: str, chunk_key: str, present: bool) -> None:
    """Notify observers that ``chunk_key``'s stamp just landed."""
    if not _presence_observers:
        return
    event = PresenceEvent(array_name, chunk_key, present)
    # Copy: a callback is allowed to unwind its own block.
    for callback in tuple(_presence_observers):
        callback(event)

# Per-array attribute holding the chunk-grid origin (``floor(min_corner
# / chunk_shape)`` per axis).  A single vlen array is 0-indexed, so a
# spatial chunk at coord ``c`` lands in cell ``c - origin``.  Absent (the
# common case) means a zero origin — chunk coords are cell indices.
_CHUNK_GRID_ORIGIN_ATTR = "chunk_grid_origin"


def _grid_origin(arr: zarr.Array) -> tuple[int, ...] | None:
    """Return the stored chunk-grid origin for a vlen array, or ``None``."""
    raw = _zvc.get_field(arr.attrs, _CHUNK_GRID_ORIGIN_ATTR)
    if not raw:
        return None
    return tuple(int(x) for x in raw)


def _listable_prefix(cells_prefix: str) -> str:
    """The array node a ``<array>/c/`` prefix lives under.  Listings start
    here and filter to cells because icechunk rejects a ``c/`` prefix."""
    if not cells_prefix.endswith("c/"):
        raise ValueError(f"not a cell prefix: {cells_prefix!r}")
    return cells_prefix[: -len("c/")]


async def _collect_store_prefix(store: Any, prefix: str) -> list[str]:
    return [
        key async for key in store.list_prefix(_listable_prefix(prefix))
        if key.startswith(prefix)
    ]


def _list_store_prefix(store: Any, prefix: str) -> list[str]:
    """List every stored key under the cell prefix ``<array>/c/``."""
    from zarr_vectors.core._zarr_compat import sync

    return sync(_collect_store_prefix(store, prefix))


async def _any_key_under(store: Any, prefix: str) -> bool:
    async for key in store.list_prefix(_listable_prefix(prefix)):
        if key.startswith(prefix):
            return True
    return False


def _coord_to_index(
    coords: tuple[int, ...], origin: tuple[int, ...] | None,
) -> tuple[int, ...]:
    """Translate an absolute chunk coord to a 0-based array index.  A rank
    mismatch with the origin returns ``coords`` unchanged (not zipped), so
    the caller's bounds check rejects it instead of aliasing cells."""
    if origin is None or len(coords) != len(origin):
        return coords
    return tuple(c - o for c, o in zip(coords, origin))


class _ChunkListing:
    """One chunk array's presence manifest, in the forms readers ask for.

    Built once per :meth:`Group.cached_nodes` session from the array's
    ``nonempty_chunks`` attribute.  Every derived form is lazy: an array a
    read only lists never pays the coordinate parse, and a read that never
    resolves a bounding box never builds the spatial index.
    """

    __slots__ = ("_keys", "_coords", "_present", "_by_spatial", "_by_spatial_nd")

    def __init__(
        self, keys: list[str] | None = None, *, coords: np.ndarray | None = None,
    ) -> None:
        """From sorted ``keys``, or from ``coords`` ``(n, D)`` in C order."""
        self._keys = keys
        self._coords: list[tuple[int, ...]] | None = (
            None if coords is None else list(map(tuple, coords.tolist()))
        )
        self._present: frozenset[tuple[int, ...]] | None = None
        self._by_spatial: dict[tuple[int, ...], list[tuple[int, ...]]] | None = None
        self._by_spatial_nd: int | None = None

    @property
    def keys(self) -> list[str]:
        """The dotted chunk keys, sorted as strings."""
        if self._keys is None:
            assert self._coords is not None
            self._keys = sorted(map(_format_chunk_key, self._coords))
        return self._keys

    def coords(self) -> list[tuple[int, ...]]:
        """The keys parsed to coordinate tuples, in numeric order.

        Keys that do not parse are skipped — the manifest should hold
        nothing else, but a stray entry is not worth failing a read over.
        """
        if self._coords is None:
            self._coords = sorted(
                c for c in (_parse_chunk_coords(k) for k in self.keys)
                if c is not None
            )
        return self._coords

    def present(self) -> frozenset[tuple[int, ...]]:
        """The same coordinates as a set, for membership tests.

        What lets a bounding box be resolved from the box side: the box
        names a handful of cells and asks which of them exist, instead of
        asking every cell in the level whether it is in the box.
        """
        if self._present is None:
            self._present = frozenset(self.coords())
        return self._present

    def by_spatial(self, nd: int) -> dict[tuple[int, ...], list[tuple[int, ...]]]:
        """Coordinates grouped by their trailing ``nd`` (spatial) axes.

        The index a box-side lookup needs on a store whose keys carry a
        leading non-spatial axis — ``chunk_by_attribute``, or a rechunk by
        a computed dimension — where one spatial cell maps to one key per
        bin.  On an ordinary store this is an identity grouping and pure
        overhead, which is why callers check arity first and use
        :meth:`present` instead.
        """
        if self._by_spatial is None or self._by_spatial_nd != nd:
            index: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
            for c in self.coords():
                index.setdefault(c[-nd:], []).append(c)
            self._by_spatial = index
            self._by_spatial_nd = nd
        return self._by_spatial


def _parse_chunk_coords(key: str) -> tuple[int, ...] | None:
    """Parse a dot-separated chunk key into integer coords.

    ``"0.1.2"`` → ``(0, 1, 2)``.  Returns ``None`` if any segment is
    not an integer.
    """
    parts = key.split(".")
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def _format_chunk_key(coords: tuple[int, ...]) -> str:
    return ".".join(str(int(c)) for c in coords)


def _coords_in_bounds(coords: tuple[int, ...], shape: tuple[int, ...]) -> bool:
    if len(coords) != len(shape):
        return False
    return all(0 <= c < s for c, s in zip(coords, shape))


def _check_coords_in_bounds(
    coords: tuple[int, ...], shape: tuple[int, ...], array_name: str,
) -> None:
    if len(coords) != len(shape):
        raise StoreError(
            f"Chunk coords {coords} have rank {len(coords)} but array "
            f"{array_name!r} has grid {shape}, rank {len(shape)}. The "
            f"array was allocated at the wrong rank for this level; if "
            f"the level is chunked by an attribute its keys carry a "
            f"leading bin axis that the array does not have."
        )
    if not _coords_in_bounds(coords, shape):
        raise StoreError(
            f"Chunk coords {coords} out of grid {shape} for "
            f"array {array_name!r}"
        )


def _breaks_link_alignment(array_name: str) -> bool:
    """Can a write to ``array_name`` break ``link_fragments_aligned``?

    The claim relates three things -- the vertex fragment index, the link
    fragment index, and the intra-chunk link array at delta 0 (offsets all
    zero: ``links/0/0.0.0`` for edges, ``links/0/0.0.0_0.0.0`` for
    triangles) -- so a write to any of them may.  Cross-chunk offset
    arrays and the ``vertices`` buffer cannot: neither changes which
    intra-chunk record belongs to which vertex fragment.
    """
    if array_name in (_VERTEX_FRAGMENTS_ARRAY, _LINK_FRAGMENTS_ARRAY):
        return True
    prefix = "links/0/"
    if not array_name.startswith(prefix):
        return False
    segment = array_name[len(prefix):]
    # ``self`` is the segment of a one-endpoint family, which has no
    # offsets and is therefore intra-chunk too.
    return segment == "self" or (bool(segment) and set(segment) <= {"0", ".", "_"})


def _vlen_get_cell(
    arr: zarr.Array, coords: tuple[int, ...],
) -> bytes:
    """Read one vlen-bytes cell as ``bytes``.

    Slice-then-extract via the shared :mod:`zarr_vectors.core._vlen`
    helpers, so this, the batched async/sync readers, and the manifest
    reader all decode a vlen cell the same way.
    """
    slices = _vlen_cell_region(coords)
    return _vlen_region_to_bytes(arr[slices])


def _vlen_set_cell(
    arr: zarr.Array, coords: tuple[int, ...], data: bytes,
) -> None:
    obj = np.empty((1,) * len(coords), dtype=object)
    obj.flat[0] = bytes(data)
    slices = tuple(slice(c, c + 1) for c in coords)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnstableSpecificationWarning)
        arr[slices] = obj


def _record_nonempty_chunk(
    arr: zarr.Array, array_name: str, chunk_key: str, *, present: bool,
) -> None:
    """Update the per-array ``nonempty_chunks`` manifest.

    The manifest is a sorted list of dot-separated chunk keys —
    consulted by :meth:`Group.list_chunks` and :meth:`chunk_exists` so
    those calls don't have to scan every shard tail just to enumerate
    non-empty cells.

    ``array_name`` is carried only to name the array in the
    :func:`observe_presence_writes` event; ``arr`` is what gets written.
    """
    current = _zvc.get_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR)
    if current is None:
        # An array with no manifest derives presence from the store (see
        # ``_PRESENCE_DECL_ATTR``).  Starting a list here would claim this
        # is its only cell, hiding every other one from ``list_chunks``.
        return
    keys = set(current)
    if present:
        keys.add(chunk_key)
    else:
        keys.discard(chunk_key)
    _zvc.set_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR, sorted(keys))
    _emit_presence(array_name, chunk_key, present)


def _json_safe(d: dict[str, Any]) -> dict[str, Any]:
    return {k: _json_safe_value(v) for k, v in d.items()}


def _merge_attributes(node: zarr.Array | zarr.Group, attrs: dict[str, Any]) -> None:
    """Merge ``attrs`` into ``node``'s attributes in ONE ``zarr.json`` write
    (``attrs.update`` writes once per key); ``node`` stays current.

    ``attrs`` is in-memory (flat) array metadata.  For a Zarr Vectors
    array or family group it is merged into the node's ``zarr_vectors``
    block (format 0.10.0) and the whole attribute set is replaced, so a
    field written before the node had its ``zv_array`` does not linger
    as a stale top-level copy.
    """
    if not attrs:
        return
    current = dict(node.attrs)
    if "zv_array" in attrs or _zvc.is_array_block(current.get(_zvc.ZV_KEY)):
        # Rewriting a cell array's zarr.json re-serialises its data type.
        with quiet_unstable_dtype():
            node.attrs.put(_zvc.wrap_array_meta(attrs, existing=current))
        return
    node.update_attributes(attrs)



def _alloc_attrs(base: dict[str, Any], attributes: dict[str, Any] | None) -> dict[str, Any]:
    """Attributes for a newly allocated chunk array: the presence/origin
    ``base`` plus the caller's metadata, nested when it names a kind."""
    flat = {**base, **_json_safe(attributes or {})}
    return _zvc.wrap_array_meta(flat) if "zv_array" in flat else flat


def _json_safe_value(v: Any) -> Any:
    """Coerce numpy scalars / arrays to JSON-native types for zarr attrs."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_json_safe_value(x) for x in v]
    if isinstance(v, dict):
        return _json_safe(v)
    return v
