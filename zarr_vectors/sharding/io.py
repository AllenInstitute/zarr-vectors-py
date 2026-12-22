"""Sharding for ZV stores using Zarr v3's native ``sharding_indexed`` codec.

Sharding packs many per-chunk byte blobs into a single storage object
to reduce object count on cloud stores (S3/GCS) and inode pressure on
local filesystems.  Every per-chunk array is a multidim vlen-bytes Zarr
array whose shape is the level's chunk grid; this module owns the one
thing that distinguishes its two packings:

* **Unsharded** — one storage object per Zarr Vectors chunk, at
  ``<array>/c/i/j/k``.
* **Sharded** — Zarr v3's built-in ``sharding_indexed`` codec packs the
  chunk-grid cells into outer-chunk shards.  One storage object per
  shard (default 512 Zarr Vectors chunks per shard).

The logical layout is identical either way — only the codec pipeline in
each array's ``zarr.json`` changes — so both are read transparently by
:class:`zarr_vectors.core.group.Group` with no dispatch at all.  Both
link families are ordinary rank-D grids (cell = the record's source
chunk), so they shard exactly like ``vertices``.

Public API
----------

``shard_store(path, *, shard_shape=8)``
    Repack every per-chunk array in the store with the
    ``sharding_indexed`` codec.  ``shard_shape`` is either an int (broadcast to
    every axis) or an explicit per-axis tuple.  Idempotent: arrays
    already sharded with the requested shape are skipped.

``unshard_store(path)``
    Reverse direction: every sharded array is unpacked back to one
    storage object per chunk.  The array itself stays put.

``reshard(path, shard_shape)``
    Convenience wrapper: ``shard_shape=None`` → unshard, otherwise
    re-shard with the requested shape (round-trips through unsharded
    when the current shape differs).

``set_octree(path, octree=True)``
    Mark the store octree (zarr-octree's ``zarr_octree_sharding`` codec)
    or unmark it, and repack its shards to match.

All of these build each new array beside the old one and swap it in
(:mod:`zarr_vectors.sharding.swap`), so an interrupted run loses nothing and
the next run finishes or discards it.  Cell compressors are kept.

``is_sharded(path) -> bool`` / ``get_shard_info(path) -> dict``
    Status queries — checks whether any array in the store uses the
    ``sharding_indexed`` codec.

The Morton / Hilbert curve indirection of older versions is gone; the
native sharding codec already clusters spatially-adjacent inner chunks
into the same shard via its C-order outer grid, giving the same
read-locality benefit without a custom mapping.

Post-hoc, not the only way
--------------------------

These verbs repack a store that already exists.  A store can also be
born sharded -- ``create_store(shard_shape=)`` records the shape and
every array allocated afterwards honours it, including the ones created
lazily in workers.  That is cheaper than writing flat and repacking, and
it is what a pipeline that knows its own object budget should do.

This module used to document the opposite as a contract: sharding had to
be the LAST coordinator pass, because ``nonempty_chunks`` could only be
rebuilt from a per-cell store listing and a sharded array does not have
one.  :meth:`~zarr_vectors.core.group.Group.derive_nonempty_chunks` now
reads a sharded array's cells out of its shard objects, so that ordering
is no longer forced.  What remains true is narrower: ``shard_store``
selects cells through the presence manifest, so a store whose workers
wrote with ``record_presence=False`` still needs its rebuild before it
is repacked -- otherwise there is nothing to migrate and the pass
silently does nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zarr_vectors.constants import OCTREE_CODEC_NAMES
from zarr_vectors.core import convention as _zvc
from zarr_vectors.core.group import _parse_chunk_coords
from zarr_vectors.core.store import (
    get_resolution_level,
    list_resolution_levels,
    open_store,
)
from zarr_vectors.exceptions import StoreError
from zarr_vectors.sharding.swap import (
    finish_all,
    finish_interrupted,
    raw_level,
    replace_arrays,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.core.group import Group


# ===================================================================
# Walking per-chunk arrays
# ===================================================================


def _is_native_sharded(zarr_node) -> bool:
    """True iff ``zarr_node`` is a Zarr Array using a sharding codec (any ``ShardingCodec``)."""
    import zarr
    from zarr.codecs.sharding import ShardingCodec

    if not isinstance(zarr_node, zarr.Array):
        return False
    return any(isinstance(c, ShardingCodec) or _codec_name(c) == "sharding_indexed"
               for c in zarr_node.metadata.codecs)


def _codec_name(codec: Any) -> str | None:
    """Return the on-wire name of a Zarr codec (``sharding_indexed``,
    ``vlen-bytes``, ``zstd``, ...).

    Zarr 3.2's ``Codec`` instances expose the registered name via
    ``to_dict()["name"]`` rather than a Python ``.name`` attribute.
    """
    name = getattr(codec, "name", None)
    if name:
        return name
    to_dict = getattr(codec, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict().get("name")
        except Exception:
            return None
    return None


def _repacking(level: Group) -> Any:
    """Let a cells-unchanged repack write through an octree level's guard."""
    from zarr_vectors.octree_chunks.guard import converting

    return converting(level)


def _refuse_unfinished_conversions(root: Group, what: str) -> None:
    from zarr_vectors.octree_chunks.guard import refuse_unfinished_conversions

    refuse_unfinished_conversions(root, what)


def _cell_compressors(existing: Any, compressor: Any) -> list[Any]:
    """The compressors for a repacked array's cells: ``existing``'s when
    ``compressor`` is None, else the ones it names.  The octree-chunks marker
    (:mod:`zarr_vectors.encoding.octree_marker`) is kept either way: without it
    a reader that does not know octree chunks would read the level's leaves as
    uniform cells."""
    from zarr_vectors.encoding.compression import (
        codecs_for_create_array,
        resolve_compressor,
    )
    from zarr_vectors.encoding.octree_marker import (
        OCTREE_MARKER_CODEC,
        cell_codecs,
        has_marker,
        is_marker,
    )

    if compressor is None:
        return [c for c in cell_codecs(existing) if c.to_dict().get("name") != "vlen-bytes"]
    out = [c for c in codecs_for_create_array(resolve_compressor(compressor))
           if c.get("name") != OCTREE_MARKER_CODEC and not is_marker(c)]
    if has_marker(existing):
        out.append({"name": OCTREE_MARKER_CODEC})
    return out


def _stored_cells(level: Group, array_name: str, arr: Any) -> list[str]:
    """Every cell to carry over: those listed and those the store holds, so a
    ``nonempty_chunks`` that lags behind its writers drops nothing."""
    keys = {k for k in level.list_chunks(array_name) if _parse_chunk_coords(k) is not None}
    if getattr(level.zarr_group.store, "supports_listing", True):
        keys.update(level._presence_from_store(array_name, arr, verify=False))
    return sorted(keys)


def _repack(
    level: Group,
    array_name: str,
    existing: Any,
    chunk_keys: list[str],
    *,
    shard_shape: tuple[int, ...] | None,
    compressors: list[Any],
    **create: Any,
) -> None:
    """Replace ``array_name`` with a copy in another packing."""
    grid_shape = tuple(int(s) for s in existing.shape)
    raw_origin = _zvc.get_field(existing.attrs, "chunk_grid_origin")
    origin = tuple(int(x) for x in raw_origin) if raw_origin else None
    # Presence and origin are set by the create and write calls below.
    preserved_attrs = dict(level.read_array_meta(array_name))
    preserved_attrs.pop("nonempty_chunks", None)
    preserved_attrs.pop("chunk_grid_origin", None)

    def build(prefix: str) -> None:
        # One gather rather than a round trip per cell.
        with level.batched_reads([(array_name, chunk_keys)]):
            payloads = {k: level.read_bytes(array_name, k) for k in chunk_keys}
        tmp = f"{prefix}/{array_name}"
        level.create_sharded_chunk_array(
            tmp, grid_shape=grid_shape, shard_shape=shard_shape, origin=origin,
            compressors=compressors, attributes=preserved_attrs, **create,
        )
        # One batch: each shard is written once.  The cells are unchanged, so
        # the octree and shard-ownership write guards let this through.
        with _repacking(level), level.batched_writes():
            for k in chunk_keys:
                data = payloads.pop(k)
                if data:
                    level.write_bytes(tmp, k, data)

    replace_arrays(level, [array_name], build)


def _list_array_names(level_group, requested: list[str] | None) -> list[str]:
    """Enumerate the per-spatial-chunk array paths under a level.

    Every such array is a single vlen-bytes Zarr array (``vertices``,
    ``vertex_fragments``, ``links/<delta>/<offsets>``,
    ``vertex_attributes/<name>``,
    ``link_attributes/<name>/<delta>/<offsets>``, …).  Recursively walks
    the level's group hierarchy — the link families nest two levels
    deeper than the rest — and returns each array path for which
    :func:`zarr_vectors.core.arrays._is_per_chunk_array` holds.  That
    predicate is what excludes ``object_index``, ``object_attributes``
    and ``groups``, whose arrays have no spatial chunk grid; both link
    families ARE rank-D grids and shard like any other array.

    ``requested`` short-circuits the walk: callers pass an explicit list
    to limit the migration to specific arrays.
    """
    import zarr

    from zarr_vectors.core.arrays import _is_per_chunk_array

    if requested is not None:
        return requested

    names: list[str] = []

    def _walk(prefix: str, group: zarr.Group) -> None:
        for name in group.array_keys():
            path = f"{prefix}{name}"
            if _is_per_chunk_array(path):
                names.append(path)
        for name in group.group_keys():
            _walk(f"{prefix}{name}/", group[name])

    _walk("", level_group.zarr_group)
    # Stores list keys in any order; callers want a stable one.
    return sorted(names)


# ===================================================================
# Shape inference
# ===================================================================


def _normalise_shard_shape(
    shard_shape: int | Sequence[int] | None, ndim: int,
) -> tuple[int, ...] | None:
    if shard_shape is None:
        return None
    if isinstance(shard_shape, int):
        if shard_shape < 1:
            raise ValueError(
                f"shard_shape must be >= 1, got {shard_shape}"
            )
        return (shard_shape,) * ndim
    shape = tuple(int(s) for s in shard_shape)
    if len(shape) != ndim:
        raise ValueError(
            f"shard_shape {shape} has rank {len(shape)} but chunks "
            f"have rank {ndim}"
        )
    if any(s < 1 for s in shape):
        raise ValueError(f"shard_shape components must be >= 1, got {shape}")
    return shape


# ===================================================================
# shard_store / unshard_store / reshard
# ===================================================================


def shard_store(
    store_path: str | Path | Group,
    *,
    shard_shape: int | Sequence[int] = 8,
    arrays: list[str] | None = None,
    object_shard_rows: int | None = None,
    compressor: Any = None,
) -> dict[str, Any]:
    """Repack every per-chunk array in the store with the
    ``sharding_indexed`` codec.

    The new layout uses Zarr v3's built-in ``sharding_indexed`` codec
    — readable by any standards-compliant Zarr v3 implementation
    (zarrs, tensorstore, neuroglancer-precomputed/zarr3, ...).  No
    ZV-specific metadata is needed; the sharding configuration lives
    in each array's ``zarr.json``.

    Args:
        store_path: Path or URL to the ZV store.
        shard_shape: Outer-chunk shape in *inner-chunk* units (one
            inner chunk == one Zarr Vectors spatial chunk).  An ``int`` is
            broadcast to every axis (e.g. ``8`` → ``(8,8,8)`` for a
            3-D store).  A tuple sets the per-axis shard shape
            explicitly.  Default ``8`` ≈ 512 inner chunks per shard,
            a reasonable cloud default per
            :doc:`/spec/chunking/sharding`.
        arrays: Optional list of logical array names to migrate.  When
            omitted, every per-array container under every resolution
            level is converted.
        object_shard_rows: Also repack every level's object layer into
            shards of this many rows (a multiple of 65,536); see
            :func:`shard_object_layer`.  ``None`` leaves it alone.
        compressor: Cell compressor for the repacked arrays (see
            :func:`~zarr_vectors.encoding.compression.resolve_compressor`;
            ``"none"`` removes it).  ``None`` keeps each array's own.

    Returns:
        Stats dict with ``arrays_sharded``, ``chunks_packed``,
        ``shard_shape``, and with ``object_shard_rows`` the
        ``object_arrays_repacked`` count.
    """

    root = open_store(store_path, mode="r+")
    finish_all(root)
    _refuse_unfinished_conversions(root, "shard_store")

    arrays_sharded = 0
    chunks_packed = 0
    final_shard_shape: tuple[int, ...] | None = None

    for level_idx in list_resolution_levels(root):
        level = get_resolution_level(root, level_idx)
        for array_name in _list_array_names(level, arrays):
            if not level.array_exists(array_name):
                continue

            import zarr
            existing = level.zarr_group[array_name]
            if not isinstance(existing, zarr.Array):
                # The walk only yields arrays, so a group here means an
                # explicit ``arrays=`` named a container rather than an
                # array — e.g. the ``links/<delta>`` family group instead
                # of one of its ``<offsets>`` children.  Its children
                # shard fine; name them.
                continue
            ndim = len(existing.shape)
            this_shard_shape = _normalise_shard_shape(shard_shape, ndim)
            if final_shard_shape is None:
                final_shard_shape = this_shard_shape

            # Already native-sharded with the right shape → skip.
            # Tested BEFORE the cell listing below: on a store that was
            # born sharded this is every array, and the answer is one
            # zarr.json read rather than a presence enumeration per array.
            if (compressor is None and _is_native_sharded(existing)
                    and existing.shards == this_shard_shape):
                continue

            chunk_keys = _stored_cells(level, array_name, existing)
            if not chunk_keys:
                continue

            _repack(
                level, array_name, existing, chunk_keys,
                shard_shape=this_shard_shape,
                compressors=_cell_compressors(existing, compressor),
            )
            arrays_sharded += 1
            chunks_packed += len(chunk_keys)

    out: dict[str, Any] = {
        "arrays_sharded": arrays_sharded,
        "chunks_packed": chunks_packed,
        "shard_shape": list(final_shard_shape) if final_shard_shape else None,
    }
    if object_shard_rows is not None:
        out["object_arrays_repacked"] = sum(
            len(shard_object_layer(
                get_resolution_level(root, level_idx), object_shard_rows,
            )["arrays_repacked"])
            for level_idx in list_resolution_levels(root)
        )
    return out


def unshard_store(
    store_path: str | Path | Group,
    *,
    arrays: list[str] | None = None,
    compressor: Any = None,
) -> dict[str, Any]:
    """Reverse of :func:`shard_store`: rewrite every native-sharded
    per-chunk array as an **unsharded** single vlen-bytes array — one
    storage object per spatial chunk (``<array>/c/i/j/k``).

    The logical single-array layout is unchanged; only the Zarr v3
    ``sharding_indexed`` packing is removed; with ``arrays=None`` the
    root ``shard_shape`` is cleared too.  Useful for write-heavy
    workflows where shard read-modify-write contention hurts throughput,
    or when a reader prefers one file per chunk.  On a store marked octree
    (:func:`set_octree`) the marker and its capability are removed once no
    ``zarr_octree_sharding`` array is left.  Cell compressors are kept unless
    ``compressor`` names others (as in :func:`shard_store`).
    """
    import zarr

    root = open_store(store_path, mode="r+")
    finish_all(root)
    _refuse_unfinished_conversions(root, "unshard_store")

    arrays_unsharded = 0
    chunks_extracted = 0

    for level_idx in list_resolution_levels(root):
        level = get_resolution_level(root, level_idx)
        for array_name in _list_array_names(level, arrays):
            if not level.standalone_array_exists(array_name):
                continue
            existing = level.zarr_group[array_name]
            if not isinstance(existing, zarr.Array) or not _is_native_sharded(
                existing
            ):
                continue  # already unsharded

            chunk_keys = _stored_cells(level, array_name, existing)
            _repack(
                level, array_name, existing, chunk_keys, shard_shape=None,
                compressors=_cell_compressors(existing, compressor),
            )
            arrays_unsharded += 1
            chunks_extracted += len(chunk_keys)

    # Arrays allocated later honour the root shard_shape.
    if arrays is None:
        attrs = root.attrs.to_dict()
        block = dict(attrs.get("zarr_vectors", {}))
        if block.pop("shard_shape", None) is not None:
            root.attrs.update({"zarr_vectors": block})

    # A store marked octree whose octree arrays are gone is no longer
    # octree: the marker and its capability follow the arrays (see
    # _settle_octree_marker).  An unmarked store's root is not touched.
    from zarr_vectors.constants import CAP_OCTREE_SHARDING

    block = root.attrs.to_dict().get("zarr_vectors", {})
    if (block.get("octree_sharding") is not None
            or CAP_OCTREE_SHARDING in (block.get("format_capabilities") or [])):
        _settle_octree_marker(root, None)

    return {
        "arrays_unsharded": arrays_unsharded,
        "chunks_extracted": chunks_extracted,
    }


def shard_object_layer(level_group: Group, shard_rows: int | None) -> dict[str, Any]:
    """Repack a level's object layer into shards of ``shard_rows`` rows.

    The object layer (``object_index``'s arrays and every
    ``object_attributes/<name>`` column) is chunked in fixed row buckets
    (16,384 index rows, 65,536 attribute rows); sharding packs
    ``shard_rows // bucket`` buckets per storage object. ``shard_rows`` must
    be a multiple of 65,536; ``None`` unshards. Sharding is zarr's own
    ``sharding_indexed`` codec, and later columns follow the existing layout
    (:func:`zarr_vectors.core.arrays.object_shard_rows`).

    Each array is streamed block by block into a staged copy that then
    replaces it (:mod:`zarr_vectors.sharding.swap`). A coordinator operation:
    nothing else may write the object layer meanwhile.

    Returns:
        ``{"arrays_repacked": [...], "shard_rows": shard_rows}``.
    """
    from zarr_vectors.core.arrays import (
        check_object_shard_rows,
        object_layer_arrays,
    )

    rows = None if shard_rows is None else check_object_shard_rows(shard_rows)
    finish_interrupted(level_group)
    repacked: list[str] = []
    for path in object_layer_arrays(level_group):
        arr = level_group.zarr_group[path]
        want = None if rows is None else (rows, *(int(c) for c in arr.chunks[1:]))
        have = tuple(int(s) for s in arr.shards) if arr.shards is not None else None
        if have == want:
            continue
        _repack_rows(level_group, path, arr, want)
        repacked.append(path)
    return {"arrays_repacked": repacked, "shard_rows": rows}


def _repack_rows(level_group: Group, path: str, arr: Any, shards: Any) -> None:
    """Rewrite one row-chunked array with ``shards``, streamed."""
    import math
    import warnings

    from zarr_vectors.core._zarr_compat import UnstableSpecificationWarning

    def build(prefix: str) -> None:
        parent_path, _, leaf = f"{prefix}/{path}".rpartition("/")
        parent = level_group.zarr_group.require_group(parent_path)
        tmp = parent.create_array(
            leaf,
            shape=arr.shape,
            chunks=arr.chunks,
            shards=shards,
            dtype=arr.metadata.data_type,
            serializer=arr.serializer,
            compressors=arr.compressors,
            filters=arr.filters,
            fill_value=arr.fill_value,
            attributes=dict(arr.attrs),
        )
        old_outer = int((arr.shards or arr.chunks)[0])
        new_outer = int((shards or arr.chunks)[0])
        step = math.lcm(old_outer, new_outer)
        n = int(arr.shape[0])
        for lo in range(0, n, step):
            hi = min(lo + step, n)
            tmp[lo:hi] = arr[lo:hi]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnstableSpecificationWarning)
        replace_arrays(level_group, [path], build)


def reshard(
    store_path: str | Path | Group,
    shard_shape: int | Sequence[int] | None,
    *,
    arrays: list[str] | None = None,
    compressor: Any = None,
) -> dict[str, Any]:
    """Re-layout a ZV store between unsharded and sharded packings.

    Args:
        store_path: Path or URL to the store.
        shard_shape: ``None`` → unshard (one object per chunk);
            ``int`` or
            tuple → shard with that outer-chunk shape.
        arrays: Optional list of logical array names to limit the
            operation to.
        compressor: Cell compressor for the repacked arrays, as in
            :func:`shard_store`; ``None`` keeps each array's own.

    Returns:
        Stats dict from the underlying :func:`shard_store` or
        :func:`unshard_store` call, plus ``action`` describing what
        ran.
    """
    if shard_shape is None:
        root = open_store(store_path, mode="r+")
        finish_all(root)
        # A root shard_shape with no sharded array left (an interrupted
        # unshard) still has to be cleared.
        block = root.attrs.to_dict().get("zarr_vectors", {})
        if not is_sharded(store_path) and block.get("shard_shape") is None:
            return {"action": "noop", "message": "already unsharded"}
        result = unshard_store(store_path, arrays=arrays, compressor=compressor)
        return {"action": "unshard", **result}

    result = shard_store(
        store_path, shard_shape=shard_shape, arrays=arrays, compressor=compressor,
    )
    return {"action": "shard", **result}


def _octree_codec_matches(existing: Any, octree: dict[str, Any] | None) -> bool:
    """Whether ``existing``'s codec is the one ``octree`` (marker or None) gives."""
    codec = existing.metadata.codecs[0]
    if octree is None:
        return _codec_name(codec) == "sharding_indexed"
    if _codec_name(codec) not in OCTREE_CODEC_NAMES:
        return False
    from zarr_vectors.core.group import _shard_codec

    want = _shard_codec(len(existing.shape), [], octree).to_dict()["configuration"]
    have = codec.to_dict()["configuration"]
    return all(have.get(k) == v for k, v in want.items() if k not in ("codecs", "index_codecs"))


def set_octree(
    store_path: str | Path | Group,
    octree: bool | dict[str, Any] = True,
    *,
    arrays: list[str] | None = None,
) -> dict[str, Any]:
    """Mark a sharded store octree, or unmark it, and repack its shards to match.

    ``octree=True`` (or a codec configuration, e.g. ``{"target": 100_000}``)
    stamps the root's ``octree_sharding`` marker and
    :data:`~zarr_vectors.constants.CAP_OCTREE_SHARDING` and rewrites every
    sharded array with ``zarr_octree_sharding``; ``False`` reverses it.  Only
    the bytes inside each shard change.  Each array goes through a staged copy
    (:mod:`zarr_vectors.sharding.swap`), so a re-run finishes an interrupted
    one.  A coordinator operation: no concurrent writers.  With ``arrays=`` the marker
    changes only once every sharded array is in the wanted codec.

    Returns:
        ``{"octree": config or None, "arrays_repacked", "chunks_repacked"}``.

    Raises:
        StoreError: Marking an Icechunk store, which is refused.
    """
    import zarr

    from zarr_vectors.core.group import check_octree_sharding
    from zarr_vectors.core.store import read_root_metadata

    root = open_store(store_path, mode="r+")
    finish_all(root)
    _refuse_unfinished_conversions(root, "set_octree")
    meta = read_root_metadata(root)
    ndim = len(meta.bounds[0])
    marking = not (octree is False or octree is None)
    stamp_shape = None
    if marking and type(root.zarr_group.store).__name__ == "IcechunkStore":
        # zarr-octree reads a shard's index with a fixed-size suffix request,
        # which Icechunk refuses for a smaller object.
        raise StoreError(
            "set_octree: zarr-octree cannot read its shards back from an Icechunk "
            "store; nothing was changed. Keep sharding_indexed (shard_store)"
        )
    if marking and meta.shard_shape is None:
        # An unsharded store is refused first, whether or not zarr-octree is installed.
        stamp_shape = _common_shard_shape(root, ndim)
    config = (
        # zarr-octree present and the configuration valid, before anything changes
        check_octree_sharding({} if octree is True else octree, ndim) if marking else None
    )
    if config is not None and arrays is None:
        # Marker first: the capability is on the root before any octree array.
        _write_octree_block(root, config, needs_octree=True, shard_shape=stamp_shape)

    repacked = chunks = 0
    for level_idx in list_resolution_levels(root):
        level = raw_level(root, level_idx)
        for array_name in _list_array_names(level, arrays):
            if not level.standalone_array_exists(array_name):
                continue
            existing = level.zarr_group[array_name]
            if not isinstance(existing, zarr.Array) or not _is_native_sharded(existing):
                continue
            if _octree_codec_matches(existing, config):
                continue
            chunks += _convert_sharded_array(level, array_name, existing, config)
            repacked += 1

    _settle_octree_marker(root, config, shard_shape=stamp_shape)
    return {"octree": config, "arrays_repacked": repacked, "chunks_repacked": chunks}


def _convert_sharded_array(
    level: Group, array_name: str, existing: Any, config: dict[str, Any] | None,
) -> int:
    """Rewrite one sharded array in ``config``'s codec.  Returns the cell count."""
    chunk_keys = _stored_cells(level, array_name, existing)
    _repack(
        level, array_name, existing, chunk_keys,
        shard_shape=tuple(int(s) for s in existing.shards),
        compressors=_cell_compressors(existing, None),
        octree=config,
    )
    return len(chunk_keys)


def _sharded_arrays(root: Group):
    """Yield ``(level index, array path, zarr array)`` per sharded per-chunk array."""
    import zarr

    for level_idx in list_resolution_levels(root):
        level = get_resolution_level(root, level_idx)
        for array_name in _list_array_names(level, None):
            try:
                node = level.zarr_group[array_name]
            except KeyError:
                continue
            if isinstance(node, zarr.Array) and _is_native_sharded(node):
                yield level_idx, array_name, node


def _common_shard_shape(root: Group, ndim: int) -> list[int]:
    """The one spatial shard shape all sharded arrays share; ValueError if none or several."""
    shapes = {
        tuple(int(s) for s in node.shards)[-ndim:]
        for _, _, node in _sharded_arrays(root)
    }
    if not shapes:
        raise ValueError(
            "set_octree needs a sharded store (the octree groups the cells of a "
            "shard): shard it first with shard_store()"
        )
    if len(shapes) > 1:
        raise ValueError(
            f"set_octree needs one shard shape to record on the root, and this "
            f"store's arrays are sharded with {sorted(shapes)}: reshard() it first"
        )
    return list(shapes.pop())


def _write_octree_block(
    root: Group,
    marker: dict[str, Any] | None,
    *,
    needs_octree: bool,
    shard_shape: list[int] | None = None,
) -> None:
    """Set the root's octree marker (``None`` removes it), its capability (iff
    ``needs_octree``) and, if unset, ``shard_shape``; writes only on change."""
    from zarr_vectors.constants import CAP_OCTREE_SHARDING

    block = dict(root.attrs.to_dict().get("zarr_vectors", {}))
    new = dict(block)
    if marker is None:
        new.pop("octree_sharding", None)
    else:
        new["octree_sharding"] = dict(marker)
        if new.get("shard_shape") is None and shard_shape is not None:
            new["shard_shape"] = list(shard_shape)
    caps = list(block.get("format_capabilities") or [])
    if needs_octree and CAP_OCTREE_SHARDING not in caps:
        new["format_capabilities"] = [*caps, CAP_OCTREE_SHARDING]
    elif not needs_octree and CAP_OCTREE_SHARDING in caps:
        new["format_capabilities"] = [c for c in caps if c != CAP_OCTREE_SHARDING]
    if new != block:
        root.attrs.update({"zarr_vectors": new})
    # Drop the handle's cached marker.
    root.__dict__.pop("_octree_sharding", None)


def _settle_octree_marker(
    root: Group, wanted: dict[str, Any] | None, *, shard_shape: list[int] | None = None,
) -> None:
    """Make the root agree with the arrays: the marker becomes ``wanted`` only
    once every sharded array is in its codec; the capability stays while the
    store is marked or any array is ``zarr_octree_sharding``."""
    all_match = True
    any_octree = False
    for _, _, node in _sharded_arrays(root):
        any_octree = any_octree or _codec_name(node.metadata.codecs[0]) in OCTREE_CODEC_NAMES
        all_match = all_match and _octree_codec_matches(node, wanted)
    current = root.attrs.to_dict().get("zarr_vectors", {}).get("octree_sharding")
    marker = wanted if all_match else current
    _write_octree_block(
        root, marker, needs_octree=marker is not None or any_octree, shard_shape=shard_shape,
    )


# ===================================================================
# Status queries
# ===================================================================


def is_sharded(store_path: str | Path | Group) -> bool:
    """True iff any array in the store uses the ``sharding_indexed`` codec."""
    try:
        root = open_store(store_path)
    except Exception:
        return False
    for level_idx in list_resolution_levels(root):
        level = get_resolution_level(root, level_idx)
        for array_name in _list_array_names(level, None):
            try:
                node = level.zarr_group[array_name]
            except KeyError:
                continue
            if _is_native_sharded(node):
                return True
    return False


def get_shard_info(store_path: str | Path | Group) -> dict[str, Any]:
    """Return a summary of the store's sharding state.

    The result has keys:

    * ``sharded`` — bool, mirrors :func:`is_sharded`.
    * ``arrays`` — list of ``{name, shard_shape, grid_shape}`` dicts,
      one per native-sharded array, ordered by level then array path.
    * ``shard_count`` — total shard files across all arrays.
    """
    import zarr

    root = open_store(store_path)
    arrays: list[dict[str, Any]] = []
    shard_count = 0

    for level_idx in list_resolution_levels(root):
        level = get_resolution_level(root, level_idx)
        level_prefix = f"{level_idx}/"
        for array_name in _list_array_names(level, None):
            try:
                node = level.zarr_group[array_name]
            except KeyError:
                continue
            if not _is_native_sharded(node):
                continue
            assert isinstance(node, zarr.Array)
            shape = tuple(int(s) for s in node.shape)
            shards = node.shards or (1,) * len(shape)
            shards = tuple(int(s) for s in shards)
            n_shards = 1
            for grid_dim, shard_dim in zip(shape, shards):
                n_shards *= (grid_dim + shard_dim - 1) // shard_dim
            arrays.append({
                "name": level_prefix + array_name,
                "grid_shape": list(shape),
                "shard_shape": list(shards),
                "shard_count": n_shards,
            })
            shard_count += n_shards

    return {
        "sharded": len(arrays) > 0,
        "arrays": arrays,
        "shard_count": shard_count,
    }


# ===================================================================
# Back-compat shims (deprecation path for old positional API)
# ===================================================================


# Older versions accepted ``ShardLayout`` + ``shard_size`` positional
# args; these alias to the new ``shard_shape``-driven API.  The
# layout-curve (Morton / Hilbert) distinction has been removed because
# Zarr's native ``sharding_indexed`` codec clusters spatially-adjacent
# inner chunks into the same shard automatically.
__all__ = [
    "shard_store",
    "unshard_store",
    "reshard",
    "is_sharded",
    "get_shard_info",
]
