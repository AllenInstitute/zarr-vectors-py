"""The supported low-level surface, for tools that *build* stores.

Two audiences, two contracts.

:mod:`zarr_vectors.api` is for reading and querying data.  It says
nothing about chunks or fragments, and it is where an application
belongs.

This module is for the other audience: ingest converters, pyramid
builders, exporters — code whose job *is* the physical layout, and for
which "hide the storage" would be hiding the thing they are working on.
Forcing them onto the data-oriented API would be wrong, so instead they
get an honest promise about a smaller surface.

**The distinction this makes real.**  ``zarr_vectors.core``,
``zarr_vectors.lazy``, ``zarr_vectors.ops``, ``zarr_vectors.encoding``
and ``zarr_vectors.spatial`` are *internal*.  They change without notice;
they always did, and saying so is the only honest description of a
package whose recent history includes three breaking layout refactors.
What is re-exported here does not.

The contents are not a guess.  They are the symbols the two consuming
repositories actually import from ``core.arrays`` and ``core.store``,
counted — every name imported at three or more sites, plus the handful
below that threshold that have no alternative.  Migration is therefore a
change of import line and nothing else::

    -from zarr_vectors.core.arrays import list_chunk_keys, read_fragment
    +from zarr_vectors.building import list_chunk_keys, read_fragment

If something you need is missing, that is a bug in this list rather than
an invitation to import from ``core`` — say so and it will be added,
because a name used from ``core`` is a name nobody knows is load-bearing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from zarr_vectors._api_version import parse_version

# --- array names and layout sentinels --------------------------------
from zarr_vectors.constants import (
    CAP_FRAGMENT_INDEX,
    CAP_MULTISCALE_LINKS,
    CAP_PRESERVED_OBJECT_IDS,
    CAP_SHARED_FRAGMENTS,
    COARSEN_PER_OBJECT,
    DEFAULT_CROSS_LEVEL_DEPTH,
    DEFAULT_CROSS_LEVEL_STORAGE,
    FORMAT_VERSION,
    FRAGMENT_ATTRIBUTES,
    GROUP_ATTRIBUTES,
    GROUPS,
    LINK_ATTRIBUTES,
    LINK_FRAGMENTS,
    LINKS,
    LINKS_IMPLICIT_BRANCHES,
    LINKS_IMPLICIT_SEQUENTIAL,
    OBJECT_ATTRIBUTES,
    OBJECT_INDEX,
    VERTEX_ATTRIBUTES,
    VERTEX_FRAGMENTS,
    VERTICES,
    XLEVEL_EXPLICIT,
    XLEVEL_NONE,
)
from zarr_vectors.core import convention as _zvc
from zarr_vectors.core import dense_manifests as dense
from zarr_vectors.core._batch_writer import _stamp_presence
from zarr_vectors.core._zarr_compat import sync
from zarr_vectors.core.arrays import (
    OBJECT_INDEX_LAYOUT_DENSE,
    OBJECT_INDEX_LAYOUT_V1,
    OBJECT_INDEX_LAYOUT_V2,
    OBJECT_INDEX_MANIFEST_BUCKET,
    OBJECT_SHARD_ROW_MULTIPLE,
    ManifestCSR,
    _is_per_chunk_array,
    attribute_layout,
    # --- links ---
    cell_endpoint_chunks,
    chunk_vertex_count,
    commit_object_index,
    # --- allocation ---
    create_attribute_array,
    create_fragment_attribute_array,
    create_groupings_array,
    create_groupings_attributes_array,
    create_link_attributes_array,
    create_link_segments,
    create_links_array,
    create_links_family,
    create_object_attributes_array,
    create_object_index_array,
    create_vertices_array,
    # --- manifests ---
    expand_manifest_blocks,
    finalize_links,
    iter_link_cells,
    level_grid_layout,
    link_cells_within,
    link_endpoints_to_rows,
    link_family_policy,
    links_has_perm,
    list_chunk_keys,
    list_link_attribute_offsets,
    list_link_deltas,
    list_link_offsets,
    object_count,
    object_shard_rows,
    # --- write sessions ---
    open_write_session,
    patch_object_manifests,
    read_all_groupings,
    read_all_object_manifests,
    read_all_object_manifests_csr,
    read_attribute_fragment,
    read_chunk_attributes,
    read_chunk_fragment_attributes,
    read_chunk_link_attributes,
    read_chunk_links,
    # --- reading ---
    read_chunk_vertex_buffer,
    read_chunk_vertices,
    read_fragment,
    read_group_object_ids,
    read_groupings_attributes,
    read_link_arrays,
    read_link_attributes,
    read_links,
    read_links_for_tuple,
    read_object_attribute_present_mask,
    read_object_attributes,
    read_object_manifests,
    read_object_manifests_csr,
    read_object_vertices,
    read_vertex_fragment_index,
    # --- writing ---
    write_chunk_attributes,
    write_chunk_fragment_attributes,
    write_chunk_fragments,
    write_chunk_link_attributes,
    write_chunk_links,
    write_chunk_vertices,
    write_groupings,
    write_groupings_attributes,
    write_link_attribute_cells,
    write_link_attributes,
    write_link_cells,
    write_links,
    write_object_attribute_columns,
    write_object_attributes,
    write_object_index,
)
from zarr_vectors.core.cells import (
    ArrayRead,
    CellBatch,
    CellColumn,
    CellReadError,
    FragmentColumn,
    read_cells,
    read_neighbourhood,
)
from zarr_vectors.core.group import (
    _NONEMPTY_CHUNKS_ATTR,
    _PRESENCE_DECL_ATTR,
    _PRESENCE_DEFERRED,
    _SHARD_WRITERS_ATTR,
    _WHOLE_SHARDS,
    Group,
    _coord_to_index,
    _coords_in_bounds,
    _format_chunk_key,
    _grid_origin,
    _list_store_prefix,
    _parse_chunk_coords,
    observe_presence_writes,
)
from zarr_vectors.core.manifest_writer import ObjectManifestWriter, object_manifest_writer
from zarr_vectors.core.metadata import (
    LevelMetadata,
    RootMetadata,
    chunk_scale_factor,
    chunk_scale_from_root,
    compute_bin_ratio,
    compute_bin_shape,
    get_level_bin_shape,
    get_level_chunk_shape,
    level_chunk_scale,
    level_factor,
    validate_bin_shape_divides_chunk,
    validate_level_chunk_shape_against_root,
)
from zarr_vectors.core.migrate import migrate_0_11, migrate_metadata_0_10
from zarr_vectors.core.multiscale import (
    get_level_scale,
    get_level_translation,
    read_multiscale_metadata,
    upsert_level_transform,
    write_multiscale_metadata,
)
from zarr_vectors.core.object_rows import (
    aligned_regions,
    concurrency_contract,
    reserve_object_rows,
)
from zarr_vectors.core.paths import (
    intra_offsets,
    is_intra,
    link_attributes_group_path,
    link_attributes_path,
    links_group_path,
    links_path,
    parse_offsets,
)
from zarr_vectors.core.sources import (
    SOURCE_AXIS,
    chunk_sources,
    is_composite,
    set_chunk_sources,
    source_fingerprint,
    verify_chunk_sources,
)
from zarr_vectors.core.store import (
    commit,
    consolidate,
    create_resolution_level,
    create_store,
    get_resolution_level,
    list_available_ratios,
    list_resolution_levels,
    open_store,
    read_level_metadata,
    read_root_metadata,
    remove_resolution_level,
    session_for,
    update_level_metadata,
    update_root_metadata,
)
from zarr_vectors.core.streaming import ObjectIndexAppender
from zarr_vectors.core.user_metadata import Metadata
from zarr_vectors.encoding.fragments import (
    decode_fragments,
    decode_object_manifest_blocks,
    decode_object_manifests_csr,
    encode_object_manifest_blocks,
    encode_object_manifests_csr,
)
from zarr_vectors.exceptions import (
    ArrayError,
    PresenceMismatchError,
    ShardOwnershipError,
    StoreError,
    ZVDeprecationWarning,
)
from zarr_vectors.multiresolution.registry import (
    register_coarsen_strategy,
    register_selection_strategy,
)

# Re-layout, alongside the sharding verbs it sits next to.  Retired from
# ``zarr_vectors.__all__`` (it describes where bytes live, not what the
# data is), so this is where a tool gets it.  Note it REWRITES the chunk
# grid of every array it touches -- a coordinator-side operation, never
# something to run while workers are writing.
from zarr_vectors.rechunk import RechunkSpec, rechunk, rechunk_by_attribute
from zarr_vectors.sharding.io import (
    get_shard_info,
    reshard,
    shard_object_layer,
    shard_store,
    unshard_store,
)
from zarr_vectors.spatial.boundary import (
    apply_perm_inverse,
    build_vertex_chunk_mapping,
    chunk_local_to_global_offsets,
    partition_cross_level_edges,
    split_polyline_at_boundaries,
)
from zarr_vectors.spatial.chunking import (
    assign_chunks,
    chunks_intersecting_bbox,
    compute_grid_shape,
    neighbouring_chunk_keys,
)

# --- store-creating writers -------------------------------------------
#
# Promoted from ``zarr_vectors.types``, unchanged.  They were in neither
# tier: not internal, not on either surface, and the thing this package's
# entire ingest layer writes through -- 88 import statements in the one
# consumer measured.  ``Dataset.add_*`` does not supersede them
# (``write_points`` takes 18 keyword parameters against add_points' six,
# and the skeleton group's four-call streaming writer has no counterpart
# at all), and their subject IS the physical layout -- chunk_shape,
# bin_shape, shard_shape, compressor, dtype -- which is this module's
# stated charter.  So they belong here rather than behind a third surface.
#
# The READERS are not promoted: ``ReadResult.from_*`` covers all five.
from zarr_vectors.types.graphs import write_graph
from zarr_vectors.types.lines import write_lines
from zarr_vectors.types.meshes import write_mesh
from zarr_vectors.types.points import write_points
from zarr_vectors.types.polylines import write_polylines
from zarr_vectors.types.skeletons import (
    decompose_tree_to_paths,
    finalize_skeleton_store,
    get_coordinate_offset,
    init_skeleton_store,
    read_skeleton_by_segment_id,
    set_coordinate_offset,
    write_skeleton_chunk,
    write_skeleton_cross_chunk_links,
)

from .mesh_reader import MeshChunkInfo, MeshReader

#: The subset of :class:`Group`'s methods this module promises.
#:
#: ``Group`` is re-exported here, but it carries ~40 public methods and a
#: consumer cannot tell which are contract and which are the storage
#: layer's own working surface.  These are the ones a builder needs and
#: that will not change without a deprecation path; everything else on the
#: class -- ``zarr_group``, ``_lookup_node``, the offline-session plumbing
#: -- is internal even though Python cannot say so.
#:
#: Note ``commit`` is deliberately absent: it is a module-level function
#: in ``core.store`` (re-exported here), not a ``Group`` method.
GROUP_SUPPORTED_METHODS: frozenset[str] = frozenset({
    # hierarchy
    "attrs", "children", "create_group", "require_group",
    "array_exists", "standalone_array_exists", "delete_subtree",
    # per-chunk cell I/O
    "read_bytes", "write_bytes", "write_cells", "chunk_exists", "list_chunks",
    "create_sharded_chunk_array",
    # per-array metadata
    "read_array_meta", "write_array_meta", "read_array_attrs",
    "read_array_fill_value",
    # whole standalone arrays
    "read_array", "write_array", "read_vlen_array", "write_vlen_array",
    "read_vlen_element", "read_vlen_elements",
    # batching + presence
    "batched_reads", "batched_writes", "offline_reads", "chunk_array_codecs",
    # a read-only node cache, and resolving several nodes into it at once
    "cached_nodes", "prime_nodes",
    # one shard written privately, published on exit
    "shard_transaction",
    "derive_nonempty_chunks", "native_sharded_arrays",
    "collect_presence", "apply_presence", "presence_deferred",
    # identity
    "url", "prefix", "path",
})


def refresh_arrays_present(level_group: Group) -> list[str]:
    """Re-derive the level's ``arrays_present`` from what is on disk.

    ``arrays_present`` is hand-listed at every write site, so it drifts:
    an ordinary ``write_points`` declared ``["vertices",
    "vertex_attributes"]`` while ``vertex_fragments`` sat on disk
    undeclared, and no allocation function registers anything at all.  A
    reader that gates on the list therefore cannot see arrays that exist.

    This walks the level instead and writes back the FAMILY names found --
    the granularity every reader actually tests.  The single owner of the
    field; a coordinator calls it once after a parallel phase, alongside
    :func:`rebuild_presence`.

    Returns the sorted family names now recorded.
    """
    families: set[str] = set()

    # Per-chunk families: the family is the first path segment for every
    # one of them, including the nested link families
    # (``links/<delta>/<offsets>`` -> ``links``).
    for path in per_chunk_array_paths(level_group):
        families.add(path.split("/")[0])

    # The arrays with no spatial chunk grid, which the walk excludes but
    # which writers do declare.
    for name in (OBJECT_INDEX, OBJECT_ATTRIBUTES, GROUPS, GROUP_ATTRIBUTES):
        try:
            if level_group.array_exists(name):
                families.add(name)
        except Exception:  # noqa: BLE001 - a probe, never fatal
            continue

    ordered = sorted(families)
    update_level_metadata(level_group, arrays_present=ordered)
    return ordered


def stamp_ome_node(
    store: str | Path | Group,
    *,
    name: str | None = None,
) -> dict[str, Any]:
    """Add (or refresh) the RFC 8 ``ome`` node on an existing store.

    What makes a store nameable by an OME *collection*: a resolver
    following ``{"type": "zarr", "path": "./x.zarrvectors"}`` fetches the
    root ``zarr.json`` and looks for a legal node under ``ome``.  Stores
    written before 0.9.2 carry none, and stores written since carry one
    already -- calling this on either leaves a correct block, so it is
    safe to run over a whole directory of stores.

    Metadata-only, and the one upgrade in this format's history that can
    be applied in place.  Every prior version bump moved bytes, so the
    migration story was "rewrite from source"; this one only adds a root
    attribute, so a store is brought up to date without its data being
    read, let alone rewritten.

    Args:
        store: Store path, URL, or an open root group.  A path or URL is
            opened ``mode="r+"``.
        name: Store name for the node.  ``None`` keeps the name already
            recorded, and otherwise derives one from the store URL.

    Returns:
        The ``ome`` block as written.
    """
    from zarr_vectors.core.group import Group as _Group
    from zarr_vectors.core.ome import refresh_root_node

    root = store if isinstance(store, _Group) else open_store(store, mode="r+")
    return refresh_root_node(root, name=name)


def array_is_sharded(level_group: Group, array_name: str) -> bool:
    """Whether ONE ARRAY is stored with the native sharding codec.

    Takes a *name*, not a resolved zarr node.  The internal helper takes
    the node, which means a caller has to obtain one — and obtaining one
    is exactly the reach past the API that this module exists to remove.

    Named for the array, not for the store, because
    :func:`zarr_vectors.sharding.io.is_sharded` answers a different
    question — "does any array in this store shard?" — over a *store
    path*.  While both were spelled ``is_sharded`` a caller who swapped
    one import line for the other got no error: the path went in as
    ``level_group``, the lookup failed, and the old bare ``except``
    returned ``False``.  For a whole store that is a plausible answer, so
    nothing surfaced.  Use :func:`get_shard_info` for the store-wide
    question; it is already exported here.

    Raises:
        StoreError: If ``level_group`` is not a Group. A missing or
            non-array *path* is still ``False`` — that is a real answer,
            unlike being handed the wrong kind of object.
    """
    from zarr_vectors.sharding.io import _is_native_sharded

    if not isinstance(level_group, Group):
        raise StoreError(
            f"array_is_sharded() takes a level Group and an array name, got "
            f"{type(level_group).__name__}. For 'does this store shard at "
            f"all', pass the store path to get_shard_info()."
        )
    try:
        node = level_group._lookup_node(array_name)
    except (StoreError, KeyError):
        return False
    return bool(node is not None and _is_native_sharded(node))


def decode_fragment_index(blob: bytes) -> Any:
    """Decode a ``vertex_fragments`` / ``link_fragments`` cell's bytes.

    The decode half of :func:`read_vertex_fragment_index`, for bytes already
    held; returns the same ``ChunkFragmentIndex``.
    """
    return decode_fragments(blob)


def user_metadata(group: Group) -> Any:
    """The user-metadata namespaces on ``group``.

    The object :attr:`zarr_vectors.api.Dataset.metadata` returns:
    ``user_metadata(g)["ns"]`` is one application's ``MutableMapping``, kept
    apart from the format's own attributes; ``names()`` lists them.
    """
    return Metadata(group)


def is_dense_index(level_group: Group) -> bool:
    """Whether the level's object index uses the dense layout.

    Decided by the ``layout`` stamp, else the arrays on disk; ``False`` when
    the level has no object index.
    """
    if not level_group.array_exists(OBJECT_INDEX):
        return False
    return dense.is_dense(level_group)


def sync_store(target: Any) -> str:
    """Make every write already made to a local store durable (one ``syncfs``).

    The checkpoint for ``durable="deferred"`` writes
    (:func:`shard_transaction`, :func:`batched_writes`): covers every file and
    directory written to the store's filesystem by any process on this host
    before the call. Returns ``"syncfs"``, ``"sync"`` (non-Linux fallback) or
    ``"none"`` (not a local store). See :func:`zarr_vectors.core._durable.sync_store`.
    """
    from zarr_vectors.core._durable import sync_store as _sync_store

    return _sync_store(target)


def cell_objects(
    level_group: Group, array_name: str, chunk_coords: Iterable[Any],
) -> list[str]:
    """The store key of the object holding each of these cells.

    One key per cell, in order: the cell's own object when unsharded, the
    shard holding it when sharded. Keys are relative to the store root.

    Args:
        chunk_coords: Absolute chunk coordinates, as tuples or rows of a
            ``(C, K)`` array.

    Raises:
        StoreError: ``array_name`` is not a per-chunk array here.
        ArrayError: A cell lies outside the array's grid.
    """
    arr = level_group._sharded_chunk_array(array_name)
    if arr is None:
        raise StoreError(
            f"cell_objects: {array_name!r} is not a per-chunk array of "
            f"{level_group.zarr_group.path or '<root>'}"
        )
    origin = _grid_origin(arr)
    shape = tuple(int(n) for n in arr.shape)
    # The array's grid chunk is its shard when sharded, else one cell.
    outer = tuple(int(n) for n in arr.metadata.chunk_grid.chunk_shape)
    base = arr.path
    keys = []
    for coords in chunk_coords:
        coords = tuple(int(c) for c in coords)
        index = _coord_to_index(coords, origin)
        if not _coords_in_bounds(index, shape):
            raise ArrayError(
                f"cell_objects: {coords} is not a cell of {array_name!r} "
                f"(grid origin {origin or (0,) * len(shape)}, shape {shape})"
            )
        key = arr.metadata.encode_chunk_key(tuple(i // o for i, o in zip(index, outer)))
        keys.append(f"{base}/{key}" if base else key)
    return keys


#: The oldest zarr-vectors that reads each layout feature a store can use.
#: The single-array chunk layout (0.9.0) is the floor.
_FIRST_READER: dict[str, str] = {
    "single_array_chunks": "0.9.0",
    OBJECT_INDEX_LAYOUT_V2: "0.9.2",
    "presence_deferred": "0.9.3",
    OBJECT_INDEX_LAYOUT_DENSE: "0.9.4",
}


@dataclass(frozen=True)
class StoreLayout:
    """How a store's bytes are laid out, as read from the store.

    Attributes:
        created_by: ``zv_version`` stamped at creation (never updated).
        format_capabilities: Capability tokens the store declares.
        shard_shape: Declared cells per shard; ``None`` for one object per cell.
        object_index: The level's object-index layout, or ``None``.
        link_policy: ``{delta: (directed, store)}`` for each link family.
        presence_deferred: The level is under :func:`defer_presence`.
        min_reader: Oldest zarr-vectors format that reads this layout.
        object_shard_rows: Rows per shard of the object layer
            (:func:`shard_object_layer`); ``None`` if unsharded.
    """

    created_by: str | None
    format_capabilities: tuple[str, ...]
    shard_shape: tuple[int, ...] | int | None
    object_index: str | None
    link_policy: dict[int, tuple[bool, str]] = field(default_factory=dict)
    presence_deferred: bool = False
    min_reader: str = "0.9.0"
    object_shard_rows: int | None = None


def store_layout(root_or_level: Group, *, level: int = 0) -> StoreLayout:
    """The layout of a store, and of one of its levels, as one object.

    Given a level group, describes that level; given the root, level
    ``level``. Read structure by structure, since not every layout change
    moved ``FORMAT_VERSION``.
    """
    group = root_or_level
    if ((group.attrs.to_dict() or {}).get("zarr_vectors") or {}).get("kind") == "root":
        root = group
        try:
            level_group = get_resolution_level(root, level)
        except StoreError:
            level_group = None
    else:
        level_group = group
        root = type(group)._from_zarr(
            zarr.open_group(
                group._zarr.store, path="/", mode="r", use_consolidated=False,
            ),
        )
    meta = read_root_metadata(root)
    shard = meta.shard_shape
    object_index = None
    links: dict[int, tuple[bool, str]] = {}
    deferred = False
    object_rows = None
    if level_group is not None:
        object_rows = object_shard_rows(level_group)
        if level_group.array_exists(OBJECT_INDEX):
            object_index = (
                OBJECT_INDEX_LAYOUT_DENSE if is_dense_index(level_group)
                else (level_group.read_array_meta(OBJECT_INDEX) or {}).get("layout")
                or OBJECT_INDEX_LAYOUT_V1
            )
        for delta in list_link_deltas(level_group):
            policy = link_family_policy(level_group, delta)
            if policy is not None:
                links[int(delta)] = (bool(policy[2]), str(policy[3]))
        deferred = level_group.presence_deferred()
    features = ["single_array_chunks"]
    if object_index in _FIRST_READER:
        features.append(object_index)
    if deferred:
        features.append("presence_deferred")
    min_reader = max((_FIRST_READER[f] for f in features), key=parse_version)
    return StoreLayout(
        created_by=meta.zv_version,
        format_capabilities=tuple(meta.format_capabilities or ()),
        shard_shape=tuple(shard) if isinstance(shard, list) else shard,
        object_index=object_index,
        link_policy=links,
        presence_deferred=deferred,
        min_reader=min_reader,
        object_shard_rows=object_rows,
    )


def shard_transaction(
    level_group: Group,
    shard_coords: Iterable[int],
    *,
    arrays: Iterable[str] | None = None,
    mode: str = "replace",
    durable: bool | str = True,
    io_threads: int | None = None,
    sweep: bool = True,
    prefetch: bool = False,
) -> Any:
    """Stage one shard's cell writes privately, and publish them on exit.

    A context manager. Every cell written inside it must lie in shard
    ``shard_coords`` (:func:`shard_of`) of ``arrays`` (default: every per-chunk
    array), else :class:`~zarr_vectors.exceptions.ShardOwnershipError`.
    ``mode="replace"`` rebuilds each owned shard from the staged cells alone
    (unwritten owned cells read empty); ``"merge"`` merges into what is stored.
    On exit each changed shard is written as a ``.partial`` (from
    ``io_threads`` threads) and renamed into place once all are written; an
    exception publishes nothing. ``durable=True`` fsyncs every partial (all
    together, after the writes) before the renames, then the directories;
    ``durable="deferred"`` does not, leaving it to a later
    :func:`sync_store`. Atomic per object: after a
    crash, re-running the task converges. Needs presence deferred
    (:func:`defer_presence`) and every array allocated and sharded first;
    writes no metadata (``tx.written`` feeds :func:`set_presence`). ``sweep``
    removes a failed attempt's ``.partial`` files on entry. ``prefetch``
    (``mode="merge"``) reads every owned shard whole in the background on
    entry and serves owned-cell reads and the publish's merge from it; a shard
    whose every cell is rewritten is not read. Same bytes either way. See
    :mod:`zarr_vectors.core.shard_txn`.
    """
    return level_group.shard_transaction(
        tuple(shard_coords), arrays=arrays, mode=mode, durable=durable,
        io_threads=io_threads, sweep=sweep, prefetch=prefetch,
    )


def shard_of(
    level_group: Group, chunk_coords: Iterable[int], array_name: str = VERTICES,
) -> tuple[int, ...]:
    """The index of the shard holding cell ``chunk_coords`` of ``array_name``.

    What :func:`shard_transaction` takes. A level's arrays normally share
    grid origin and shard shape, so one answer serves them all.
    """
    arr = level_group._sharded_chunk_array(array_name)
    if arr is None or arr.shards is None:
        raise ArrayError(f"shard_of: {array_name!r} is not a sharded per-chunk array")
    index = _coord_to_index(tuple(int(c) for c in chunk_coords), _grid_origin(arr))
    return tuple(int(i) // int(s) for i, s in zip(index, arr.shards))


def is_sharded(level_group: Group, array_name: str) -> bool:
    """Deprecated alias for :func:`array_is_sharded`."""
    import warnings

    warnings.warn(
        "building.is_sharded() is renamed array_is_sharded(). The old name "
        "collided with sharding.io.is_sharded(store_path), which answers a "
        "different question over a different argument, and swapping the two "
        "returned False instead of raising.",
        ZVDeprecationWarning,
        stacklevel=2,
    )
    return array_is_sharded(level_group, array_name)


def link_endpoint_scales(
    level_group: Group, delta: int, sid_ndim: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The ``(scale_src, scale_trg)`` pair the link placement arithmetic takes.

    Each is the per-axis integer multiple of the root ``chunk_shape``
    that a level's own ``chunk_shape`` represents: ``scale_src`` for the
    level ``level_group`` names, ``scale_trg`` for ``level + delta``.
    They exist because two levels of a pyramid built with
    ``chunk_scale_factor > 1`` index grids of different cell sizes, so
    their chunk coordinates cannot be differenced directly.

    Promoted because :func:`cell_endpoint_chunks` is exported and *needs*
    these two, and until now the only way to obtain them was a private
    helper — an argument on a supported function with no supported
    provenance.  Reconstructing them from :func:`read_root_metadata` and
    :func:`chunk_scale_from_root` is possible but gets the padding rule
    wrong: a store chunked by an attribute prepends a bin axis to every
    chunk key, so the scales must be padded with leading 1s to
    ``sid_ndim`` or the rank check rejects the store.  This is the same
    value the readers and writers anchor through, so a caller
    reconstructing a cell agrees with the code that placed it.

    Args:
        level_group: The level the *source* endpoint lives at.
        delta: Level delta of the link family — ``0`` for links within
            one level, non-zero for cross-level ones.
        sid_ndim: Rank of the chunk keys in this family, which is
            ``link_family_policy(level_group, delta)[1]`` and may exceed
            the spatial rank on an attribute-binned store.

    Returns:
        ``(scale_src, scale_trg)``, each ``sid_ndim`` ints.  Both are
        all-ones when the metadata cannot be read or the target level
        does not exist yet.  That is exactly right for a default pyramid
        and makes the anchor a no-op; it is *wrong* for one built with
        ``chunk_scale_factor > 1``, so call this only once the target
        level and its ``LevelMetadata`` are on disk.
    """
    from zarr_vectors.core.arrays import _link_scales

    return _link_scales(level_group, int(delta), int(sid_ndim))


def write_object_manifests(
    level_group: Group,
    manifest_blobs: Any = None,
    *,
    chunk_coords: Any = None,
    fragment_idx: Any = None,
    manifest_offsets: Any = None,
    ids: Any = None,
    mode: str = "replace",
    at: int | None = None,
    layout: str | None = None,
    block_at: int | None = None,
    block_dtype: Any = None,
) -> tuple[int, int]:
    """Write object manifests to the level's object index.

    Give the manifests one of two ways:

    - ``manifest_blobs``: already-encoded blobs, one per object, in
      object order (encode them with :func:`encode_object_manifest_blocks`);
    - as arrays: object ``o`` owns blocks
      ``manifest_offsets[o]:manifest_offsets[o + 1]``, block ``b`` naming
      fragment ``fragment_idx[b]`` of chunk ``chunk_coords[b]``. Without
      ``manifest_offsets`` every object owns one block. Encoded with no
      Python object per object, to the same bytes; device arrays are
      copied to the host once each.

    The index is vlen (one blob per object) or dense (fixed-width integer
    arrays; see :mod:`zarr_vectors.core.dense_manifests`). An existing
    index keeps its layout; a new one takes ``layout``, or the store's
    ``manifest_layout``. On a dense index the array form is written as it
    is -- no blob per object is ever built, and device arrays are copied
    to the host once each.

    Only the manifests (and, on an index that stores ids, the id table)
    are written: committing the index's metadata (``num_objects`` and the
    rest) stays the caller's step, which :func:`commit_object_index` is.

    Args:
        level_group: Resolution level group.
        manifest_blobs: Encoded manifests (list of bytes or object array).
        chunk_coords: ``(M, sid_ndim)`` block chunk coordinates.
        fragment_idx: ``(M,)`` block fragment indices.
        manifest_offsets: ``(n + 1,)`` CSR offsets of blocks per object.
        ids: Object ids of the rows written, for an index that stores
            ids rather than using rows as ids; see below.
        mode: ``"replace"`` rewrites every row.  ``"append"`` extends the
            existing array, touching only the zarr chunks the new rows fall
            in — the write a per-chunk emitter wants, since replacing costs
            the whole index once per chunk.  ``"place"`` writes rows
            ``[at, at + n)`` of an index sized by
            :func:`reserve_object_rows` and nothing else -- no resize, no
            padding, no metadata -- so several processes may place
            disjoint, aligned ranges at once (see
            :func:`concurrency_contract`).
        at: Row index the appended blobs must start at (``mode="append"``
            only).  Pass the object-id being claimed so a torn previous
            flush cannot shift ids; ``None`` appends at the current end.
        layout: ``"vlen"`` or ``"dense"`` for an index this call creates.
        block_at: ``mode="place"`` on a dense index: the first row of
            ``manifest_blocks`` this call's fragments occupy.
        block_dtype: Dense only: ``"int64"`` or ``"int32"``, the dtype of
            the ``manifest_blocks`` this call creates (default: the
            store's ``manifest_block_dtype``, else int64). An index keeps
            the dtype it was created with: an append or a placement into
            it refuses another value, ``mode="replace"`` rewrites it in
            the one given (else the one it had). Every block written into
            an int32 index is checked, and one that does not fit raises
            :class:`ArrayError` before anything is written. Ignored for a
            vlen index.

    On an index that stores its object ids (layout V2), an append extends
    the id table with ``ids``, or with the rows when the table is simply
    the rows; otherwise it raises, where it used to add rows with no id
    that a read by id could not find.

    Returns:
        ``(first_row, n)``: where the written manifests start, and how many.
    """
    from zarr_vectors import _xp
    from zarr_vectors.core.arrays import (
        _index_layout_for_write,
        _index_sid_ndim,
        _write_dense_index,
        _write_object_index_manifests,
    )
    from zarr_vectors.core.dense_manifests import check_block_dtype
    from zarr_vectors.encoding.fragments import encode_object_manifests_csr

    check_block_dtype(block_dtype)
    as_arrays = chunk_coords is not None or fragment_idx is not None
    if as_arrays == (manifest_blobs is not None) or (
        as_arrays and (chunk_coords is None or fragment_idx is None)
    ):
        raise ArrayError(
            "give manifest_blobs, or chunk_coords and fragment_idx "
            "(optionally with manifest_offsets), not both"
        )
    if mode == "place":
        import numpy as np

        from zarr_vectors.core.object_rows import place_manifests

        if at is None:
            raise ArrayError('mode="place" needs at=')
        if not as_arrays:
            return place_manifests(
                level_group, at, manifest_blobs=manifest_blobs,
                ids=None if ids is None else _xp.to_host(ids), block_dtype=block_dtype,
            )
        fi = _xp.to_host(fragment_idx, dtype=np.int64).reshape(-1)
        off = (
            np.arange(fi.size + 1, dtype=np.int64) if manifest_offsets is None
            else _xp.to_host(manifest_offsets, dtype=np.int64)
        )
        return place_manifests(
            level_group, at, offsets=off, frags=fi,
            coords=_xp.to_host(chunk_coords, dtype=np.int64),
            ids=None if ids is None else _xp.to_host(ids), block_at=block_at,
            block_dtype=block_dtype,
        )
    if as_arrays and _index_layout_for_write(level_group, layout) == "dense":
        import numpy as np

        cc = _xp.to_host(chunk_coords, dtype=np.int64)
        fi = _xp.to_host(fragment_idx, dtype=np.int64).reshape(-1)
        sid = _index_sid_ndim(level_group)
        cc = cc.reshape(-1, sid)
        off = (
            np.arange(fi.size + 1, dtype=np.int64) if manifest_offsets is None
            else _xp.to_host(manifest_offsets, dtype=np.int64)
        )
        if off.size == 0 or off[0] != 0 or off[-1] != fi.size or np.any(np.diff(off) < 0):
            raise ArrayError(
                f"manifest_offsets must start at 0, end at {fi.size} and not decrease"
            )
        first = _write_dense_index(
            level_group, off, cc, fi, mode=mode, at=at,
            ids=None if ids is None else _xp.to_host(ids), sid_ndim=sid,
            block_dtype=block_dtype,
        )
        return int(first), int(off.size - 1)
    if as_arrays:
        try:
            sid = int((level_group.read_array_meta(OBJECT_INDEX) or {}).get("sid_ndim"))
        except Exception:
            sid = None
        manifest_blobs = encode_object_manifests_csr(
            chunk_coords, fragment_idx, manifest_offsets, sid_ndim=sid,
        )
    first = _write_object_index_manifests(
        level_group, manifest_blobs, mode=mode, at=at,
        ids=None if ids is None else _xp.to_host(ids), layout=layout,
        block_dtype=block_dtype,
    )
    return int(first), len(manifest_blobs)


def per_chunk_array_paths(level_group: Group) -> list[str]:
    """Every per-spatial-chunk array path in ``level_group``, recursively.

    Walks the hierarchy rather than guessing names: the link families nest
    two levels deeper than everything else, and their ``<offsets>``
    segments are discoverable only by listing.  Excludes the arrays with
    no spatial chunk grid — ``object_index``, ``object_attributes/…``,
    ``groups``, ``group_attributes/…`` — which have no presence manifest.

    Walks via :meth:`Group.children` / :meth:`Group.standalone_array_exists`
    rather than the underlying zarr group's ``array_keys`` / ``group_keys``:
    those go straight to the backing store, missing the node cache and the
    offline-read snapshot every other read here passes through.

    Offered because a consumer that needs it otherwise re-implements both
    this walk and the private :func:`_is_per_chunk_array` it depends on,
    and a fork of a private predicate is a fork nobody diffs.
    """
    from zarr_vectors.core.arrays import _is_per_chunk_array

    names: list[str] = []

    def _walk(prefix: str, group: Group) -> None:
        for name in group.children():
            path = f"{prefix}{name}"
            if level_group.standalone_array_exists(path):
                if _is_per_chunk_array(path):
                    names.append(path)
            else:
                _walk(f"{path}/", group[name])

    _walk("", level_group)
    return sorted(names)


def build_fragment_owner_index(store_path, *, level: int | None = None) -> int:
    """Record which object owns each fragment, as a readable column.

    Writes ``fragment_attributes/object_id``, the slot the format
    already reserves for it.  With the column in place "which objects
    reference this fragment" is one cell read; without it, the only way
    to answer is to decode every manifest in the level, which is what
    an edit session does on its first lookup and what four other places
    in this package each reinvent.

    Offered as a maintenance verb rather than run by the writers,
    because building it costs a full manifest scan and every consumer
    falls back cleanly when it is absent.  Re-running it is safe; it
    rewrites whatever it finds.

    Args:
        store_path: Store path, URL or open group.
        level: Only this resolution level.  ``None`` does every level.

    Returns:
        How many fragments were recorded.
    """
    from zarr_vectors.core.arrays import write_fragment_owner_column
    from zarr_vectors.core.store import (
        get_resolution_level,
        list_resolution_levels,
        open_store,
    )

    root = open_store(store_path, mode="r+")
    levels = (
        list_resolution_levels(root) if level is None else [int(level)]
    )
    total = 0
    for lvl in levels:
        total += write_fragment_owner_column(get_resolution_level(root, lvl))
    return total


def defer_presence(level_group: Group, *, whole_shards: bool = False) -> list[str]:
    """Declare this level's presence deferred to one coordinator rebuild.

    For many workers writing one level: ``nonempty_chunks`` is one attribute
    per array, so concurrent stamps race. Every per-chunk array drops its
    manifest, arrays allocated later are born without one, and writes into
    them stamp nothing, whatever ``record_presence`` says. Readers ask the
    store instead, except offline-read sessions, stores that cannot list and
    zarr-vectors older than 0.9.3, which see nothing until
    :func:`rebuild_presence` (or :func:`set_presence`) writes the manifests
    and clears the declaration. Call it before workers open the level: a
    handle opened earlier still allocates arrays with a manifest.

    Writing one cell of a sharded array rewrites its shard, so on a deferred
    level such writes are refused outside :func:`shard_transaction`.  Pass
    ``whole_shards=True`` when your partition gives every shard to one worker
    (:meth:`zarr_vectors.Grid.partition` with ``shard_shape=``); it is
    recorded on the level and nothing checks it.

    Returns:
        Every per-chunk array path in the level.
    """
    # Declared first, so an array allocated while the manifests are
    # being dropped is born without one rather than slipping between.
    level_block = dict(level_group.attrs.get("zarr_vectors") or {})
    level_block.setdefault("kind", "level")
    level_block[_PRESENCE_DECL_ATTR] = _PRESENCE_DEFERRED
    if whole_shards:
        level_block[_SHARD_WRITERS_ATTR] = _WHOLE_SHARDS
    else:
        level_block.pop(_SHARD_WRITERS_ATTR, None)
    level_group.attrs.update({"zarr_vectors": level_block})
    names = per_chunk_array_paths(level_group)
    for name in names:
        arr = level_group._sharded_chunk_array(name)
        if arr is not None and _zvc.has_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR):
            _zvc.del_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR)
            level_group._invalidate_node(name)
    return names


def rebuild_presence(
    level_group: Group,
    array_name: str | None = None,
    *,
    on_sharded: str = "derive",
) -> list[str]:
    """Rebuild ``nonempty_chunks`` from the store — one array, or the level.

    The coordinator half of decentralised writing: workers writing
    disjoint cells pass ``record_presence=False`` because the manifest is
    one attribute shared by every cell, so stamping it races.  This
    rebuilds it once, afterwards.

    Covers sharded arrays.  It did not, and defaulted to ``"skip"``,
    while a sharded array's manifest could not be rebuilt from a per-cell
    listing — safe then, because sharding ran after the rebuild by
    contract, so anything sharded was already correct.  A store can now
    be born sharded, and under that premise "skip" quietly declined to
    repair the arrays most in need of it.

    The level-wide form also ends a :func:`defer_presence` declaration,
    once every manifest is written: arrays allocated afterwards get a
    manifest again, and stamps resume.  The single-array form leaves the
    declaration alone.

    Args:
        array_name: One array's path, or ``None`` (the default) to walk
            every per-chunk array in the level — the shape a coordinator
            actually needs after a parallel phase.
        on_sharded: Forwarded to
            :meth:`Group.derive_nonempty_chunks`.  ``"derive"`` (the
            default) rebuilds sharded arrays like any other; ``"skip"``
            leaves them alone; ``"raise"`` asserts none are sharded.

    Returns:
        The sorted keys recorded, for the single-array form; for the
        level-wide form, every per-chunk array path walked.  Under
        ``on_sharded="skip"`` a sharded array is left alone and therefore
        absent, so the return still says what was actually rebuilt.
    """
    if array_name is not None:
        return level_group.derive_nonempty_chunks(
            array_name, on_sharded=on_sharded,
        )

    rebuilt: list[str] = []
    for name in per_chunk_array_paths(level_group):
        if on_sharded == "skip" and array_is_sharded(level_group, name):
            # Consult before the call so the caller learns which arrays
            # were rebuilt; "skip" alone would return a manifest and make
            # a skipped array indistinguishable from a rebuilt one.
            continue
        level_group.derive_nonempty_chunks(name, on_sharded=on_sharded)
        rebuilt.append(name)

    # Last, so a rebuild that fails part-way leaves the level still
    # declared -- and its remaining arrays still derived, not trusted.
    _clear_deferral(level_group)
    return rebuilt


def _clear_deferral(level_group: Group) -> None:
    """Remove the level's deferral declaration; the one place that does."""
    if level_group.presence_deferred():
        level_group._drop_level_claim(_PRESENCE_DECL_ATTR)
        level_group._drop_level_claim(_SHARD_WRITERS_ATTR)


def _array_objects(level_group: Group, arr: Any) -> dict[tuple[int, ...], str]:
    """``{grid index: store key}`` of every object ``arr`` stores (cells, or
    shards when sharded), from one prefix listing; non-chunk keys such as
    ``zarr.json`` or a ``.partial`` are skipped."""
    store = level_group.zarr_group.store
    base = arr.path
    head = f"{base}/" if base else ""
    encoding = arr.metadata.chunk_key_encoding.to_dict()
    name = encoding.get("name")
    sep = (encoding.get("configuration") or {}).get(
        "separator", "/" if name == "default" else ".",
    )
    if name == "default" and sep == "/":
        keys = _list_store_prefix(store, f"{head}c/")
    else:
        async def _all() -> list[str]:
            return [k async for k in store.list_prefix(head)]

        keys = sync(_all())
    out: dict[tuple[int, ...], str] = {}
    for key in keys:
        rel = key[len(head):]
        if name == "default":
            if not rel.startswith(f"c{sep}"):
                continue
            rel = rel[2:]
        parts = rel.split(sep)
        if len(parts) != arr.ndim:
            continue
        try:
            out[tuple(int(p) for p in parts)] = key
        except ValueError:
            continue
    return out


def stored_objects(level_group: Group, array_name: str) -> list[str]:
    """The store keys of the objects a per-chunk array holds, sorted.

    One per stored cell, or per shard when sharded, from a prefix listing on
    any store that lists; no object is read. The keys are those
    :func:`cell_objects` names, so the two compare directly.

    Raises:
        StoreError: ``array_name`` is not a per-chunk array here.
    """
    arr = level_group._sharded_chunk_array(array_name)
    if arr is None or not _is_per_chunk_array(array_name):
        raise StoreError(
            f"stored_objects: {array_name!r} is not a per-chunk array of "
            f"{level_group.zarr_group.path or '<root>'}"
        )
    return sorted(_array_objects(level_group, arr).values())


def _presence_mismatch(
    level_group: Group, arr: Any, keys: list[str], mode: str,
) -> dict[str, list[str]] | None:
    """What the store holds against the claimed ``keys``, or ``None`` if
    they agree under ``mode`` (see :func:`set_presence`)."""
    origin = _grid_origin(arr)
    shape = tuple(int(n) for n in arr.shape)
    outer = tuple(int(n) for n in arr.metadata.chunk_grid.chunk_shape)
    sharded = getattr(arr, "shards", None) is not None

    def key_of(index: tuple[int, ...]) -> str:
        return _format_chunk_key(
            index if origin is None else tuple(i + o for i, o in zip(index, origin))
        )

    claimed: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
    for key in keys:
        index = _coord_to_index(_parse_chunk_coords(key), origin)
        claimed.setdefault(tuple(i // o for i, o in zip(index, outer)), set()).add(index)
    stored = _array_objects(level_group, arr)
    missing = [key_of(c) for obj, cs in claimed.items() if obj not in stored for c in cs]
    unclaimed = [obj for obj in stored if obj not in claimed]
    # Unsharded, an object is a cell: name it by its chunk key.
    extra_objects = sorted(stored[obj] for obj in unclaimed) if sharded else []
    extra: list[str] = [] if sharded else [key_of(obj) for obj in unclaimed]
    if sharded:
        def capacity(obj: tuple[int, ...]) -> int:
            return int(np.prod([
                min(o * s + s, dim) - o * s for o, s, dim in zip(obj, outer, shape)
            ]))

        check = [
            obj for obj, cs in claimed.items()
            if obj in stored and (mode == "index" or len(cs) < capacity(obj))
        ]
        held = level_group._shard_presence(arr, outer, check) if check else {}
        for obj in check:
            present = set(held.get(obj, ()))
            extra.extend(key_of(c) for c in present - claimed[obj])
            if mode == "index":
                missing.extend(key_of(c) for c in claimed[obj] - present)
    if not (missing or extra or extra_objects):
        return None
    return {"missing": sorted(missing), "extra": sorted(extra), "extra_objects": extra_objects}


def set_presence(
    level_group: Group,
    cells: Mapping[str, Iterable[Any]],
    *,
    end_deferral: bool = False,
    verify: str | None = None,
    on_mismatch: str = "raise",
) -> list[str]:
    """Record each named array's presence as exactly the cells given.

    For a coordinator that knows which cells its workers filled, instead of
    :func:`rebuild_presence` reading the store back. ``cells`` maps array
    name to ``"i.j.k"`` keys or tuples, in absolute chunk coordinates; it
    must be the union over all workers, name every array they wrote and be
    passed once they finish. Unnamed arrays are left alone. Every key is
    validated before anything is written: ``StoreError`` for an array that
    is not per-chunk here, ``ArrayError`` for a key outside its grid.

    ``verify="objects"`` first checks one listing per array: claimed objects
    are stored, every stored object holds a claimed cell, and a partly
    claimed shard's other cells are empty. ``"index"`` also requires each
    claimed cell of a shard to hold a payload. On a mismatch,
    ``on_mismatch="raise"`` raises :class:`~zarr_vectors.exceptions.PresenceMismatchError`
    before writing; ``"derive"`` takes the failing arrays from the store.
    ``end_deferral`` then calls :func:`end_presence_deferral`. Returns the
    array names written, sorted.
    """
    if verify not in (None, "objects", "index"):
        raise ArrayError(f"verify={verify!r}; expected None, 'objects' or 'index'")
    if on_mismatch not in ("raise", "derive"):
        raise ArrayError(f"on_mismatch={on_mismatch!r}; expected 'raise' or 'derive'")
    stamps = []
    for name in sorted(cells):
        arr = level_group._sharded_chunk_array(name)
        if arr is None or not _is_per_chunk_array(name):
            raise StoreError(
                f"set_presence: {name!r} is not a per-chunk array of "
                f"{level_group.zarr_group.path or '<root>'}"
            )
        origin = _grid_origin(arr)
        shape = tuple(int(n) for n in arr.shape)
        keys: set[str] = set()
        for key in cells[name]:
            coords = (
                _parse_chunk_coords(key) if isinstance(key, str)
                else tuple(int(c) for c in key)
            )
            if coords is None or not _coords_in_bounds(_coord_to_index(coords, origin), shape):
                raise ArrayError(
                    f"set_presence: {key!r} is not a cell of {name!r} "
                    f"(grid origin {origin or (0,) * len(shape)}, shape {shape})"
                )
            keys.add(_format_chunk_key(coords))
        stamps.append((name, arr, sorted(keys), {}))
    if verify is not None:
        mismatches = {}
        for name, arr, keys, _extra in stamps:
            found = _presence_mismatch(level_group, arr, keys, verify)
            if found is not None:
                mismatches[name] = found
        if mismatches and on_mismatch == "raise":
            raise PresenceMismatchError(mismatches)
        stamps = [
            (name, arr, level_group._presence_from_store(name, arr, verify=True), extra)
            if name in mismatches else (name, arr, keys, extra)
            for name, arr, keys, extra in stamps
        ]
    _stamp_presence(stamps)
    if level_group._listing_cache:
        for name, *_ in stamps:
            level_group._listing_cache.pop(level_group._full_path(name), None)
    if end_deferral:
        end_presence_deferral(level_group)
    return [name for name, *_ in stamps]


def end_presence_deferral(
    level_group: Group, *, missing: str = "raise",
) -> list[str]:
    """End the level's :func:`defer_presence` declaration.

    For a coordinator that recorded presence itself (:func:`set_presence`, or
    a rebuild split across processes); :func:`rebuild_presence` ends it on
    its own. Arrays allocated afterwards get a manifest, and stamps resume.

    Args:
        missing: For per-chunk arrays still without a manifest, which would
            otherwise stay store-derived for good: ``"raise"`` (default)
            names them and changes nothing; ``"derive"`` rebuilds each first.

    Returns:
        The arrays derived under ``missing="derive"`` (empty otherwise).
    """
    if missing not in ("raise", "derive"):
        raise ArrayError(f"missing={missing!r}; expected 'raise' or 'derive'")
    lacking = []
    for name in per_chunk_array_paths(level_group):
        arr = level_group._sharded_chunk_array(name)
        if arr is not None and not _zvc.has_field(arr.attrs, _NONEMPTY_CHUNKS_ATTR):
            lacking.append(name)
    if lacking and missing == "raise":
        raise StoreError(
            f"Cannot end the presence deferral of "
            f"{level_group.zarr_group.path or '<root>'}: {len(lacking)} per-chunk "
            f"array(s) have no manifest ({', '.join(lacking[:5])}"
            f"{', ...' if len(lacking) > 5 else ''}). Record them with "
            f"set_presence, or pass missing='derive' to rebuild them "
            f"from the store."
        )
    for name in lacking:
        level_group.derive_nonempty_chunks(name)
    _clear_deferral(level_group)
    return lacking


__all__ = [
    "MeshChunkInfo",
    "migrate_0_11",
    "migrate_metadata_0_10",
    "MeshReader",
    "CAP_FRAGMENT_INDEX",
    "ArrayRead",
    "CellBatch",
    "CellColumn",
    "CellReadError",
    "FragmentColumn",
    "ManifestCSR",
    "CAP_MULTISCALE_LINKS",
    "CAP_PRESERVED_OBJECT_IDS",
    "CAP_SHARED_FRAGMENTS",
    "COARSEN_PER_OBJECT",
    "DEFAULT_CROSS_LEVEL_DEPTH",
    "DEFAULT_CROSS_LEVEL_STORAGE",
    "FORMAT_VERSION",
    "FRAGMENT_ATTRIBUTES",
    "GROUPS",
    "GROUP_ATTRIBUTES",
    "GROUP_SUPPORTED_METHODS",
    "Group",
    "LINKS",
    "LINKS_IMPLICIT_BRANCHES",
    "LINKS_IMPLICIT_SEQUENTIAL",
    "LINK_ATTRIBUTES",
    "LINK_FRAGMENTS",
    "LevelMetadata",
    "OBJECT_ATTRIBUTES",
    "OBJECT_INDEX",
    "OBJECT_INDEX_LAYOUT_DENSE",
    "OBJECT_INDEX_LAYOUT_V1",
    "OBJECT_INDEX_LAYOUT_V2",
    # Exported so a consumer can audit an existing store's manifest chunking
    # without importing from ``core``: the number is fixed at array-creation
    # time and cannot be changed afterwards, so "is this store chunked
    # correctly?" is a question only an outside reader can answer, and it needs
    # the reference value to answer it against.
    "OBJECT_INDEX_MANIFEST_BUCKET",
    "OBJECT_SHARD_ROW_MULTIPLE",
    "ObjectIndexAppender",
    "ObjectManifestWriter",
    "PresenceMismatchError",
    "ShardOwnershipError",
    "RechunkSpec",
    "RootMetadata",
    "StoreLayout",
    "VERTEX_ATTRIBUTES",
    "VERTEX_FRAGMENTS",
    "VERTICES",
    "XLEVEL_EXPLICIT",
    "XLEVEL_NONE",
    "aligned_regions",
    "apply_perm_inverse",
    "array_is_sharded",
    "assign_chunks",
    "attribute_layout",
    "build_vertex_chunk_mapping",
    "cell_endpoint_chunks",
    "chunk_local_to_global_offsets",
    "chunk_vertex_count",
    "chunk_scale_factor",
    "chunk_scale_from_root",
    "chunks_intersecting_bbox",
    "commit",
    "consolidate",
    "cell_objects",
    "sync_store",
    "commit_object_index",
    "compute_bin_ratio",
    "compute_bin_shape",
    "compute_grid_shape",
    "concurrency_contract",
    "create_attribute_array",
    "create_fragment_attribute_array",
    "create_groupings_array",
    "create_groupings_attributes_array",
    "create_link_attributes_array",
    "create_link_segments",
    "create_links_array",
    "create_links_family",
    "create_object_attributes_array",
    "create_object_index_array",
    "create_resolution_level",
    "create_store",
    "create_vertices_array",
    "decode_fragment_index",
    "decode_object_manifest_blocks",
    "defer_presence",
    "end_presence_deferral",
    "decompose_tree_to_paths",
    "decode_object_manifests_csr",
    "encode_object_manifest_blocks",
    "encode_object_manifests_csr",
    "expand_manifest_blocks",
    "finalize_links",
    "finalize_skeleton_store",
    "get_coordinate_offset",
    "get_level_bin_shape",
    "get_level_chunk_shape",
    "get_level_scale",
    "get_level_translation",
    "get_resolution_level",
    "get_shard_info",
    "init_skeleton_store",
    "intra_offsets",
    "is_dense_index",
    "is_intra",
    "is_sharded",
    "iter_link_cells",
    "level_chunk_scale",
    "level_factor",
    "level_grid_layout",
    "link_attributes_group_path",
    "link_attributes_path",
    "link_cells_within",
    "link_endpoint_scales",
    "link_endpoints_to_rows",
    "link_family_policy",
    "links_group_path",
    "links_has_perm",
    "links_path",
    "list_available_ratios",
    "list_chunk_keys",
    "list_link_attribute_offsets",
    "list_link_deltas",
    "list_link_offsets",
    "list_resolution_levels",
    "neighbouring_chunk_keys",
    "object_count",
    "object_manifest_writer",
    "object_shard_rows",
    "observe_presence_writes",
    "open_store",
    "open_write_session",
    "parse_offsets",
    "partition_cross_level_edges",
    "patch_object_manifests",
    "per_chunk_array_paths",
    "read_all_groupings",
    "read_all_object_manifests",
    "read_all_object_manifests_csr",
    "read_attribute_fragment",
    "read_cells",
    "read_chunk_attributes",
    "read_chunk_fragment_attributes",
    "read_chunk_link_attributes",
    "read_chunk_links",
    "read_chunk_vertex_buffer",
    "read_chunk_vertices",
    "read_fragment",
    "read_group_object_ids",
    "read_groupings_attributes",
    "read_level_metadata",
    "read_link_arrays",
    "read_neighbourhood",
    "read_link_attributes",
    "read_links",
    "read_links_for_tuple",
    "read_multiscale_metadata",
    "read_object_attribute_present_mask",
    "read_object_attributes",
    "read_object_manifests",
    "read_object_manifests_csr",
    "read_object_vertices",
    "read_root_metadata",
    "read_skeleton_by_segment_id",
    "read_vertex_fragment_index",
    "build_fragment_owner_index",
    "rebuild_presence",
    "rechunk",
    "rechunk_by_attribute",
    "refresh_arrays_present",
    "stamp_ome_node",
    "store_layout",
    "register_coarsen_strategy",
    "register_selection_strategy",
    "remove_resolution_level",
    "reshard",
    "reserve_object_rows",
    "session_for",
    "set_coordinate_offset",
    "set_presence",
    "stored_objects",
    "shard_object_layer",
    "shard_of",
    "shard_store",
    "shard_transaction",
    "split_polyline_at_boundaries",
    "unshard_store",
    "update_level_metadata",
    "update_root_metadata",
    "upsert_level_transform",
    "user_metadata",
    "validate_bin_shape_divides_chunk",
    "validate_level_chunk_shape_against_root",
    "write_chunk_attributes",
    "write_chunk_fragment_attributes",
    "write_chunk_fragments",
    "write_chunk_link_attributes",
    "write_chunk_links",
    "write_chunk_vertices",
    "write_graph",
    "write_groupings",
    "write_groupings_attributes",
    "write_lines",
    "write_link_attribute_cells",
    "write_link_attributes",
    "write_link_cells",
    "write_links",
    "write_mesh",
    "write_multiscale_metadata",
    "write_object_attribute_columns",
    "write_object_attributes",
    "write_object_index",
    # Composite levels: a leading "source" chunk axis naming other stores.
    "SOURCE_AXIS",
    "chunk_sources",
    "is_composite",
    "set_chunk_sources",
    "source_fingerprint",
    "verify_chunk_sources",
    "write_object_manifests",
    "write_points",
    "write_polylines",
    "write_skeleton_chunk",
    "write_skeleton_cross_chunk_links",
]
