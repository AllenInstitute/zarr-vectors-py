"""Finite line and vector I/O for zarr vectors stores.

A finite line is two endpoints stored as a two-vertex object.
Connectivity is implicit sequential (vertex 0 → vertex 1), so no
``links`` array is needed.

Lines that cross a chunk boundary are split into two single-vertex
fragments in their respective chunks, with the ``object_index``
tracking both and a ``links/0/<offsets>/`` record bridging them.  Only
boundary-crossing lines produce a record: a line wholly inside one
chunk needs none, since its two endpoints are already sequential.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from zarr_vectors.constants import (
    CROSS_CHUNK_EXPLICIT,
    DEFAULT_OOB_POLICY,
    GEOM_LINE,
    LINKS_IMPLICIT_SEQUENTIAL,
    OBJECT_INDEX,
    OBJIDX_STANDARD,
    RESOLUTION_PREFIX,
    VERTEX_ATTRIBUTES,
    VERTEX_FRAGMENTS,
    VERTICES,
)
from zarr_vectors.core.arrays import (
    _chunk_key,
    _reshape_vertex_buffer,
    create_attribute_array,
    create_object_attributes_array,
    create_object_index_array,
    create_vertices_array,
    fragment_rows,
    list_chunk_keys,
    read_object_manifests,
    read_vertex_fragment_index,
    stamp_fragments_tile,
    write_chunk_attributes,
    write_chunk_vertices,
    write_links,
    write_object_attributes,
    write_object_index,
)
from zarr_vectors.core.attr_chunking import (
    assign_attribute_bins,
    compute_chunk_dim_names,
)
from zarr_vectors.core.metadata import LevelMetadata
from zarr_vectors.core.store import (
    FsGroup,
    _apply_out_of_bounds_policy,
    _create_or_open_store,
    _ensure_root_metadata_for_write,
    _finalize_write,
    clear_incomplete,
    create_resolution_level,
    get_resolution_level,
    open_store,
    read_level_metadata,
    read_root_metadata,
)
from zarr_vectors.exceptions import (
    MISSING_ERRORS,
    ArrayError,
    StoreError,
    ZVDeprecationWarning,
)
from zarr_vectors.spatial.chunking import (
    compute_bounds,
)
from zarr_vectors.types._cells import (
    attribute_cell,
    attribute_layouts,
    empty_columns,
    require_vertices,
    vertex_rows,
)
from zarr_vectors.types._validate import (
    check_finite,
    declared_bounds,
)
from zarr_vectors.typing import (
    BinShape,
    BoundingBox,
    ChunkCoords,
    ChunkShape,
    ObjectManifest,
)

if TYPE_CHECKING:
    from zarr_vectors.core.store import ReadSource, WriteTarget


def write_lines(
    store_path: WriteTarget,
    endpoints: npt.NDArray[np.floating],
    *,
    chunk_shape: ChunkShape,
    bin_shape: BinShape | None = None,
    bounds: tuple[list[float], list[float]] | None = None,
    vertex_attributes: dict[str, npt.NDArray] | None = None,
    object_attributes: dict[str, npt.NDArray] | None = None,
    dtype: str = "float32",
    backend: str | None = None,
    chunk_by_attribute: str | None = None,
    out_of_bounds: str = DEFAULT_OOB_POLICY,
    compressor: Any = None,
    overwrite: bool = False,
    shard_shape: int | tuple[int, ...] | None | Literal["inherit"] = "inherit",
    # Deprecated aliases (will be removed):
    attributes: dict[str, npt.NDArray] | None = None,
    line_attributes: dict[str, npt.NDArray] | None = None,
) -> dict[str, Any]:
    """Write finite line segments to a new zarr vectors store.

    Args:
        store_path: Path for the new store.
        endpoints: ``(N, 2, D)`` array — N lines, each with 2 endpoints
            of D dimensions.
        chunk_shape: Spatial chunk size per dimension.
        vertex_attributes: Per-vertex attributes as
            ``{name: (N, 2) or (N, 2, C)}``.  Two values per line (one
            per endpoint).  (Spec name; replaces ``attributes``.)
        object_attributes: Per-line (per-object) attributes as
            ``{name: (N,) or (N, C)}``.  (Spec name; replaces
            ``line_attributes``.)
        dtype: Numpy dtype string for positions.
        overwrite: Delete whatever is at ``store_path`` first.  A level
            that already holds geometry is otherwise an error.

    Returns:
        Summary dict with ``line_count``, ``chunk_count``,
        ``cross_chunk_count``.
    """
    # Back-compat: accept the legacy kwarg names.
    if attributes is not None:
        if vertex_attributes is not None:
            raise TypeError(
                "got both `attributes` and `vertex_attributes`; "
                "pass only `vertex_attributes`."
            )
        import warnings
        warnings.warn(
            "`attributes` is deprecated; use `vertex_attributes`.",
            ZVDeprecationWarning, stacklevel=2,
        )
        vertex_attributes = attributes
    if line_attributes is not None:
        if object_attributes is not None:
            raise TypeError(
                "got both `line_attributes` and `object_attributes`; "
                "pass only `object_attributes`."
            )
        import warnings
        warnings.warn(
            "`line_attributes` is deprecated; use `object_attributes`.",
            ZVDeprecationWarning, stacklevel=2,
        )
        object_attributes = line_attributes
    # Internal aliases so the rest of the body stays unchanged.
    attributes = vertex_attributes
    line_attributes = object_attributes

    np_dtype = np.dtype(dtype)
    endpoints = np.asarray(endpoints, dtype=np_dtype)

    if endpoints.ndim != 3 or endpoints.shape[1] != 2:
        raise ArrayError(
            f"endpoints must be (N, 2, D), got shape {endpoints.shape}"
        )

    n_lines, _, ndim = endpoints.shape
    check_finite(endpoints, "endpoints")
    if bounds is None and not n_lines:
        bounds = declared_bounds(store_path, backend)

    # Per-line attribute chunking: each line goes into one bin.  The
    # attribute name must appear in ``line_attributes`` (per-line) — or
    # in per-endpoint ``attributes`` with both endpoints sharing the
    # same value.
    line_attr_bins: npt.NDArray[np.int64] | None = None
    attr_bin_values: list[Any] | None = None
    if chunk_by_attribute is not None:
        src_values: npt.NDArray | None = None
        if line_attributes and chunk_by_attribute in line_attributes:
            src_values = np.asarray(line_attributes[chunk_by_attribute])
        elif attributes and chunk_by_attribute in attributes:
            per_endpoint = np.asarray(attributes[chunk_by_attribute])
            if per_endpoint.shape[:2] != (n_lines, 2):
                raise ArrayError(
                    f"per-endpoint attribute {chunk_by_attribute!r} has "
                    f"shape {per_endpoint.shape}; expected (N, 2[, C])"
                )
            mismatched = np.any(per_endpoint[:, 0] != per_endpoint[:, 1])
            if mismatched:
                raise ArrayError(
                    f"chunk_by_attribute={chunk_by_attribute!r} on a "
                    f"per-endpoint attribute requires both endpoints of "
                    f"each line to share the same value (got mixed lines)"
                )
            src_values = per_endpoint[:, 0]
        if src_values is None:
            raise ArrayError(
                f"chunk_by_attribute={chunk_by_attribute!r} must name a "
                f"key in `line_attributes` (per-line) or in `attributes` "
                f"(per-endpoint, uniform per line)"
            )
        if src_values.shape[0] != n_lines:
            raise ArrayError(
                f"chunk_by_attribute array length {src_values.shape[0]} "
                f"!= n_lines {n_lines}"
            )
        line_attr_bins, attr_bin_values = assign_attribute_bins(src_values)

    # Per-endpoint attributes are ``(N, 2)`` or ``(N, 2, C)`` -- two
    # values per line, one per endpoint -- and follow their endpoint into
    # whichever fragment it lands in.  Validated here, before anything is
    # created on disk, so a wrong shape is not reported after a store
    # exists.  These used to be accepted and then silently dropped: the
    # writer imported ``create_attribute_array`` and
    # ``write_chunk_attributes`` and called neither.
    vertex_attr_arrays: dict[str, npt.NDArray] = {}
    if attributes:
        for _name, _data in attributes.items():
            _arr = np.asarray(_data)
            if _arr.ndim < 2 or _arr.shape[:2] != (n_lines, 2):
                raise ArrayError(
                    f"vertex_attributes[{_name!r}] must be (N, 2) or "
                    f"(N, 2, C) with N=n_lines={n_lines} -- one value per "
                    f"endpoint; got shape {_arr.shape}"
                )
            vertex_attr_arrays[_name] = _arr

    # No bins_per_chunk here: write_lines splits at chunk boundaries
    # only.  ``bin_shape`` still reaches the store as base_bin_shape,
    # for readers and for later coarsening.

    all_pts = endpoints.reshape(-1, ndim)
    if bounds is None:
        inferred = compute_bounds(all_pts)
        bounds_list = (inferred[0].tolist(), inferred[1].tolist())
    else:
        bounds_list = (list(bounds[0]), list(bounds[1]))

    # Checked before anything is created.  It used to be rejected after
    # ``_create_or_open_store``, which left an empty store on disk for a
    # call that was never going to succeed.
    if out_of_bounds == "ignore":
        raise ArrayError(
            "out_of_bounds='ignore' is not supported for write_lines: "
            "endpoint pairing depends on full line presence. Use 'raise' "
            "(default) or 'expand'."
        )
    root = _create_or_open_store(
        store_path,
        backend=backend,
        overwrite=overwrite,
        bounds=bounds_list,
        chunk_shape=tuple(chunk_shape),
        ndim=ndim,
        # Only meaningful when this call CREATES the store; an existing
        # one keeps its own declaration. "inherit" means the caller said
        # nothing, so there is nothing to declare on a fresh store.
        shard_shape=None if shard_shape == "inherit" else shard_shape,
    )
    _apply_out_of_bounds_policy(root, all_pts, policy=out_of_bounds)

    root_meta = _ensure_root_metadata_for_write(
        root,
        inferred_ndim=ndim,
        geometry_type=GEOM_LINE,
        base_bin_shape=bin_shape,
        links_convention=LINKS_IMPLICIT_SEQUENTIAL,
        object_index_convention=OBJIDX_STANDARD,
        cross_chunk_strategy=CROSS_CHUNK_EXPLICIT,
    )
    axes = root_meta.spatial_index_dims

    # Vectorized chunk classification: ``floor(pos / chunk_shape)`` for
    # both endpoints in one numpy pass.  The previous list-comprehension
    # called ``bin_to_chunk(compute_chunk_coords(...))`` once per line —
    # 2N Python-level numpy calls.
    cs = np.asarray(chunk_shape, dtype=np.float64)
    chunk_ints = np.floor(endpoints / cs).astype(np.int64)  # (N, 2, D)
    chunk_a_ints = chunk_ints[:, 0]                          # (N, D)
    chunk_b_ints = chunk_ints[:, 1]
    # Attribute-bin prefix becomes a leading column on the chunk key
    # when chunk-by-attribute is active.
    if line_attr_bins is not None:
        prefix = line_attr_bins[:, None].astype(np.int64)    # (N, 1)
        chunk_a_ints = np.concatenate([prefix, chunk_a_ints], axis=1)
        chunk_b_ints = np.concatenate([prefix, chunk_b_ints], axis=1)

    # Materialize chunk-coord tuples in one C-level pass.
    ca_tuples = [tuple(row) for row in chunk_a_ints.tolist()]
    cb_tuples = [tuple(row) for row in chunk_b_ints.tolist()]
    same_chunk = np.all(chunk_a_ints == chunk_b_ints, axis=1).tolist()

    # ``(line_index, vertices, endpoint_indices)`` -- the third element
    # says which of the line's two endpoints this fragment holds, so the
    # attribute rows can follow the same split as the vertices.
    chunk_groups: dict[
        ChunkCoords, list[tuple[int, npt.NDArray, tuple[int, ...]]]
    ] = {}
    object_manifests: dict[int, ObjectManifest] = {}
    # The boundary-crossing records, as the arrays ``write_links`` takes
    # directly: one row per split line, its two endpoint chunks and their
    # chunk-local vertex indices.
    cross_a_chunk: list[ChunkCoords] = []
    cross_b_chunk: list[ChunkCoords] = []
    cross_a_vi: list[int] = []
    cross_b_vi: list[int] = []
    # Vertices appended to each chunk so far.
    chunk_nverts: dict[ChunkCoords, int] = {}

    # One Python pass over lines is unavoidable to preserve line-id-
    # ordered fragment_idx assignment, but each iteration is now just
    # dict.setdefault + list.append — no per-line numpy indexing.
    for i in range(n_lines):
        ca = ca_tuples[i]
        if same_chunk[i]:
            bucket = chunk_groups.setdefault(ca, [])
            fragment_idx = len(bucket)
            bucket.append((i, endpoints[i], (0, 1)))  # (N=2, D)
            object_manifests[i] = [(ca, fragment_idx)]
            chunk_nverts[ca] = chunk_nverts.get(ca, 0) + 2
        else:
            cb = cb_tuples[i]
            bucket_a = chunk_groups.setdefault(ca, [])
            fragment_idx_a = len(bucket_a)
            bucket_a.append((i, endpoints[i, 0:1], (0,)))  # (1, D)
            vi_a = chunk_nverts.get(ca, 0)
            chunk_nverts[ca] = vi_a + 1

            bucket_b = chunk_groups.setdefault(cb, [])
            fragment_idx_b = len(bucket_b)
            bucket_b.append((i, endpoints[i, 1:2], (1,)))  # (1, D)
            vi_b = chunk_nverts.get(cb, 0)
            chunk_nverts[cb] = vi_b + 1

            object_manifests[i] = [(ca, fragment_idx_a), (cb, fragment_idx_b)]
            # Link endpoints are chunk-local vertex indices, not
            # fragment-local ones, nor fragment indices (a whole line is
            # a two-vertex fragment).
            cross_a_chunk.append(ca)
            cross_b_chunk.append(cb)
            cross_a_vi.append(vi_a)
            cross_b_vi.append(vi_b)
    cross_links = cross_a_vi

    arrays_present = [VERTICES, VERTEX_FRAGMENTS, "object_index"]
    if vertex_attr_arrays:
        arrays_present.append(VERTEX_ATTRIBUTES)
    if object_attributes:
        arrays_present.append("object_attributes")
    if cross_a_vi:
        arrays_present.append("links")
    level_chunk_dims: list[str] | None = None
    if chunk_by_attribute is not None:
        level_chunk_dims = compute_chunk_dim_names(
            chunk_by_attribute, ndim,
            spatial_dim_names=[a["name"] for a in axes],
        )
    level_meta = LevelMetadata(
        level=0,
        vertex_count=n_lines * 2,
        arrays_present=arrays_present,
        chunk_dims=level_chunk_dims,
        chunk_attribute_name=chunk_by_attribute,
        chunk_attribute_values=attr_bin_values,
    )
    level_group = create_resolution_level(root, 0, level_meta, incomplete="write_lines")

    idx_ndim = ndim + 1 if line_attr_bins is not None else ndim
    # Collapse all per-array zarr.json PUTs + per-chunk byte writes into
    # one asyncio.gather (mirrors points.py:300).  Smaller win on local
    # FS, large win against object stores.  ``shard_shape`` also
    # activates native ``sharding_indexed`` for per-chunk arrays.
    from zarr_vectors.core.arrays import open_write_session
    # chunk_by_attribute prepends a leading attr-bin axis to every chunk
    # key; size the vlen array grid to match that rank.
    session_bin_count = (
        len(attr_bin_values) if line_attr_bins is not None else None
    )
    with open_write_session(
        level_group, compressor=compressor, shard_shape=shard_shape,
        bounds=bounds_list, chunk_shape=chunk_shape,
        bin_count=session_bin_count,
    ):
        create_vertices_array(level_group, dtype=dtype)
        create_object_index_array(level_group)
        # No links array is created up front: connectivity here is
        # implicit_sequential, so the all-zero (intra-chunk) offsets array
        # would never hold a row.  ``write_links`` below creates exactly
        # the non-zero-offset arrays the split lines land in.
        if line_attributes:
            for name in line_attributes:
                create_object_attributes_array(level_group, name)
        for name, arr in vertex_attr_arrays.items():
            create_attribute_array(
                level_group, name, dtype=str(arr.dtype),
                channel_names=(
                    [f"ch{c}" for c in range(arr.shape[2])]
                    if arr.ndim == 3 else None
                ),
            )

        for chunk_coords, groups_list in sorted(chunk_groups.items()):
            vert_arrays = [g[1] for g in groups_list]
            write_chunk_vertices(
                level_group, chunk_coords, vert_arrays, dtype=np_dtype,
            )
            # Attribute rows follow their endpoints: a line split at a
            # chunk boundary contributes one row to each side, in the same
            # fragment order as the vertices written just above.
            for name, arr in vertex_attr_arrays.items():
                write_chunk_attributes(
                    level_group, name, chunk_coords,
                    [arr[i][list(eps)] for i, _verts, eps in groups_list],
                    dtype=arr.dtype,
                )

        # total_objects so that a write of no lines still records the index.
        write_object_index(
            level_group, object_manifests, sid_ndim=idx_ndim, total_objects=n_lines,
        )

        if cross_links:
            write_links(
                level_group, [], idx_ndim, delta=0, link_width=2,
                _arrays=(
                    np.stack(
                        [
                            np.asarray(cross_a_chunk, dtype=np.int64),
                            np.asarray(cross_b_chunk, dtype=np.int64),
                        ],
                        axis=1,
                    ),
                    np.stack(
                        [
                            np.asarray(cross_a_vi, dtype=np.int64),
                            np.asarray(cross_b_vi, dtype=np.int64),
                        ],
                        axis=1,
                    ),
                ),
            )

        if line_attributes:
            for name, data in line_attributes.items():
                write_object_attributes(level_group, name, np.asarray(data))

        # Record the tiling layout just written, so a later bulk read
    # can return each chunk's buffer without reading its fragment
    # index.  Verified against what is on disk, and stamped after
    # the chunk writes -- see stamp_fragments_tile.
    stamp_fragments_tile(level_group, ndim)
    clear_incomplete(level_group)
    _finalize_write(root, "write_lines")
    return {
        "line_count": n_lines,
        "chunk_count": len(chunk_groups),
        # Every record is boundary-crossing by construction — one is
        # appended only where the two endpoints landed in different
        # chunks, which is exactly the non-``is_intra`` offsets case.
        "cross_chunk_count": len(cross_links),
    }


def read_lines(
    store_path: ReadSource,
    *,
    level: int = 0,
    object_ids: list[int] | None = None,
    bbox: BoundingBox | None = None,
    attribute_filter: dict[str, Any] | None = None,
    attribute_names: list[str] | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """Read finite lines from a zarr vectors store.

    Args:
        store_path: URL or path to the store, a pre-built zarr Store,
            or an already-open Group.
        level: Resolution level.
        object_ids: Optional list of line (object) IDs to read.
        bbox: Optional bounding box filter (lines with any endpoint
            inside the box are returned).
        attribute_names: Per-vertex attributes to read.  ``None`` reads
            every one the level holds, ``[]`` none.

    Returns:
        Dict with:
        - ``endpoints``: ``(M, 2, D)`` array of line endpoints
        - ``object_ids``: ``(M,)`` id of each line returned
        - ``line_count``: number of lines returned
    """
    root = open_store(store_path, backend=backend)
    with root.cached_nodes():
        # One node-resolution pass for the whole read, and every
        # node it needs asked for in a single gather rather than
        # resolved one at a time as the code reaches them.
        prefix = f"{RESOLUTION_PREFIX}{level}"
        root.prime_nodes([
            prefix,
            f"{prefix}/{VERTICES}",
            f"{prefix}/{VERTEX_FRAGMENTS}",
            f"{prefix}/{OBJECT_INDEX}",
            # Probed even on a store that has none: a speculative miss
            # caches as absent, which is the answer the reader wants, and
            # leaving it out meant a warm block still paid one lookup.
            f"{prefix}/{VERTEX_ATTRIBUTES}",
        ])
        return _read_lines(
            root,
            level=level,
            object_ids=object_ids,
            bbox=bbox,
            attribute_filter=attribute_filter,
            attribute_names=attribute_names,
        )


def _read_lines(
    root: FsGroup,
    *,
    level: int,
    object_ids: list[int] | None,
    bbox: BoundingBox | None,
    attribute_filter: dict[str, Any] | None,
    attribute_names: list[str] | None,
) -> dict[str, Any]:
    """Body of :func:`read_lines`, against an already-open store.

    Split out only so the caller can hold a
    :meth:`Group.cached_nodes` block open across the whole read;
    the two halves are one function.
    """
    root_meta = read_root_metadata(root)
    level_group = get_resolution_level(root, level)
    require_vertices(root, level_group, level)
    ndim = root_meta.sid_ndim

    dtype = np.float32
    try:
        vmeta = level_group.read_array_meta(VERTICES)
        dtype = np.dtype(vmeta.get("dtype", "float32"))
    except MISSING_ERRORS:
        pass

    # Per-endpoint attributes, if the store carries any.  Read here,
    # alongside the vertices, because they have to follow the SAME
    # per-object assembly the endpoints below do -- the facade's
    # level-ordered gather cannot be aligned to it, and for a multi-chunk
    # store would silently pair each value with the wrong endpoint.
    if attribute_names is None:
        attribute_names = (
            sorted(level_group[VERTEX_ATTRIBUTES].children())
            if VERTEX_ATTRIBUTES in level_group else []
        )
    if attribute_names:
        # One gather for the whole family rather than a lookup per name.
        level_group.prime_nodes(
            [f"{VERTEX_ATTRIBUTES}/{_n}" for _n in attribute_names],
        )
    attr_layouts = attribute_layouts(level_group, list(attribute_names))

    # Resolve attribute_filter → leading-bin index (per-object lines:
    # all of an object's chunks share the same leading coord).
    filter_bin: int | None = None
    if attribute_filter:
        try:
            lm = read_level_metadata(root, level)
        except MISSING_ERRORS:
            lm = None
        if (
            lm is None
            or lm.chunk_attribute_name is None
            or lm.chunk_attribute_values is None
        ):
            raise ArrayError(
                "attribute_filter requires a store written with chunk_by_attribute"
            )
        if len(attribute_filter) != 1:
            raise ArrayError(
                "attribute_filter must specify exactly one attribute"
            )
        fname, fvalue = next(iter(attribute_filter.items()))
        if fname != lm.chunk_attribute_name:
            raise ArrayError(
                f"attribute_filter key {fname!r} does not match the "
                f"store's chunk_attribute_name {lm.chunk_attribute_name!r}"
            )
        try:
            filter_bin = lm.chunk_attribute_values.index(fvalue)
        except ValueError:
            return {
                "endpoints": np.zeros((0, 2, ndim), dtype=dtype),
                "vertex_attributes": empty_columns(attr_layouts),
                "line_count": 0,
            }

    # Determine which objects to read
    if object_ids is None:
        meta = level_group.read_array_meta("object_index")
        object_ids = list(range(meta["num_objects"]))

    # When filtering by attribute, prune object_ids whose manifest
    # entries don't start with the matching bin.
    if filter_bin is not None:
        try:
            pruning = read_object_manifests(
                level_group, ids=[int(o) for o in object_ids],
            )
        except MISSING_ERRORS:
            pruning = {}
        kept: list[int] = []
        for oid in object_ids:
            manifest = pruning.get(int(oid))
            if manifest and all(
                cc and cc[0] == filter_bin for cc, _ in manifest
            ):
                kept.append(oid)
        object_ids = kept

    # Chunk-major read: decode each chunk's fragments *once*, then
    # dispatch them to the requesting objects.  The per-object access
    # pattern would re-decode the vertex-fragment index for every line
    # touching a chunk — O(K_per_chunk * N_per_chunk) per chunk.  Reading
    # the whole chunk once is O(K_per_chunk).  Includes OBJECT_INDEX in
    # the prefetch plan so the manifest decode below is fully cached.
    # The OBJECT_INDEX entry serves legacy ``data``/``offsets`` stores;
    # ``vlen_manifests_v1`` stores read the ragged ``manifests`` array
    # directly and the prefetch is a harmless no-op for them.
    _chunk_key_strs = [
        ".".join(str(c) for c in cc)
        for cc in list_chunk_keys(level_group, VERTICES)
    ]
    _prefetch_plan: list[tuple[str, list[str]]] = [
        (VERTICES, _chunk_key_strs),
        (VERTEX_FRAGMENTS, _chunk_key_strs),
        (OBJECT_INDEX, ["data", "offsets"]),
        *(
            (f"{VERTEX_ATTRIBUTES}/{_n}", _chunk_key_strs)
            for _n in attr_layouts
        ),
    ]
    _batched_reads_cm = level_group.batched_reads(_prefetch_plan)
    _batched_reads_cm.__enter__()
    try:
        # The manifests of the objects asked for, not of every object in
        # the level. A caller naming a hundred lines in a store holding a
        # million should not decode a million manifests to find them;
        # when the caller names them all, this is the same work as before.
        manifest_by_oid = read_object_manifests(
            level_group, ids=[int(o) for o in object_ids],
        )

        # Build a per-chunk dispatch table: chunk → (slot, manifest_position,
        # fragment_index) triples.  ``slot`` indexes the per-line output,
        # not the global oid (which can be sparse).
        #
        # A line is its first and last vertex, so what each fragment
        # contributes is at most two rows: the first row of a line's
        # first fragment and the last row of its last.  The dispatch
        # records which, and the per-chunk pass below gathers exactly
        # those rows with array indexing.  Assembling every line's
        # fragments and reducing each to two rows in Python cost 6 s of a
        # 27 s read of a quarter-million lines.
        slot_oids: list[int] = []
        slot_lengths: list[int] = []
        disp_chunk: list[ChunkCoords] = []
        disp_slot: list[int] = []
        disp_pos: list[int] = []
        disp_frag: list[int] = []
        for oid in object_ids:
            # Absent covers negative, out-of-range and no-such-object --
            # the cases the index bounds check used to catch.
            manifest = manifest_by_oid.get(int(oid))
            if not manifest:
                continue
            slot = len(slot_oids)
            slot_oids.append(oid)
            slot_lengths.append(len(manifest))
            for mi, (cc, fragment_index) in enumerate(manifest):
                disp_chunk.append(cc)
                disp_slot.append(slot)
                disp_pos.append(mi)
                disp_frag.append(int(fragment_index))

        n_slots = len(slot_oids)
        lengths = np.asarray(slot_lengths, dtype=np.int64)
        d_slot = np.asarray(disp_slot, dtype=np.int64)
        d_pos = np.asarray(disp_pos, dtype=np.int64)
        d_frag = np.asarray(disp_frag, dtype=np.int64)
        d_is_first = d_pos == 0
        d_is_last = d_pos == (lengths[d_slot] - 1 if n_slots else d_pos)

        # Per line: its first row, its last row, how many rows it holds,
        # and how many of its fragments were served -- a line is emitted
        # only when every fragment was, with at least two rows between
        # them, exactly as before.
        first_rows = np.zeros((n_slots, ndim), dtype=dtype)
        last_rows = np.zeros((n_slots, ndim), dtype=dtype)
        row_counts = np.zeros(n_slots, dtype=np.int64)
        served = np.zeros(n_slots, dtype=np.int64)
        attr_first: dict[str, npt.NDArray] = {}
        attr_last: dict[str, npt.NDArray] = {}
        attr_served: dict[str, npt.NDArray] = {}
        attr_rows: dict[str, npt.NDArray] = {}
        for _name, (_adt, _ancols) in attr_layouts.items():
            shape = (n_slots,) if _ancols == 1 else (n_slots, _ancols)
            attr_first[_name] = np.zeros(shape, dtype=_adt)
            attr_last[_name] = np.zeros(shape, dtype=_adt)
            attr_served[_name] = np.zeros(n_slots, dtype=np.int64)
            attr_rows[_name] = np.zeros(n_slots, dtype=np.int64)

        # Group the dispatch by chunk, once.
        by_chunk: dict[ChunkCoords, list[int]] = {}
        for i, cc in enumerate(disp_chunk):
            by_chunk.setdefault(cc, []).append(i)

        def _gather_ends(
            full: npt.NDArray, fi, entries: npt.NDArray,
            firsts: npt.NDArray, lasts: npt.NDArray,
            counts: npt.NDArray, hits: npt.NDArray,
        ) -> None:
            """Scatter fragment ends of ``entries`` (dispatch rows) into the
            per-line tables, for one chunk's buffer ``full``."""
            frags = d_frag[entries]
            valid = (frags >= 0) & (frags < fi.num_fragments)
            entries = entries[valid]
            frags = frags[valid]
            if entries.size == 0:
                return
            table = fi.ranges()
            if table is not None:
                starts = table[frags, 0]
                lens = table[frags, 1]
                ends = starts + lens - 1
                nonempty = lens > 0
                slots = d_slot[entries]
                counts += np.bincount(
                    slots, weights=lens, minlength=n_slots,
                ).astype(np.int64)
                hits += np.bincount(slots, minlength=n_slots)
                pick = nonempty & d_is_first[entries]
                firsts[slots[pick]] = full[starts[pick]]
                pick = nonempty & d_is_last[entries]
                lasts[slots[pick]] = full[ends[pick]]
                return
            # Explicit fragments: gather row by row through the index.
            for e, f in zip(entries.tolist(), frags.tolist()):
                rows = fragment_rows(full, fi, f)
                slot = int(d_slot[e])
                counts[slot] += len(rows)
                hits[slot] += 1
                if len(rows) == 0:
                    continue
                if d_is_first[e]:
                    firsts[slot] = rows[0]
                if d_is_last[e]:
                    lasts[slot] = rows[-1]

        for cc, entry_list in by_chunk.items():
            entries = np.asarray(entry_list, dtype=np.int64)
            key = _chunk_key(cc)
            try:
                raw = level_group.read_bytes(VERTICES, key)
                fi = read_vertex_fragment_index(level_group, cc)
            except (ArrayError, StoreError):
                continue
            n_rows = vertex_rows(level_group, key, fi, dtype, ndim, level)
            full = _reshape_vertex_buffer(raw, dtype, ndim)
            _gather_ends(full, fi, entries, first_rows, last_rows, row_counts, served)
            for _name, (_adt, _ancols) in attr_layouts.items():
                buf = attribute_cell(level_group, _name, key, n_rows, _adt, _ancols, level)
                if buf.shape[1] != _ancols and not attr_served[_name].any():
                    attr_first[_name] = np.zeros((n_slots, buf.shape[1]), dtype=_adt)
                    attr_last[_name] = np.zeros((n_slots, buf.shape[1]), dtype=_adt)
                _gather_ends(
                    buf[:, 0] if buf.shape[1] == 1 else buf, fi, entries,
                    attr_first[_name], attr_last[_name],
                    attr_rows[_name], attr_served[_name],
                )

        emitted = (served == lengths) & (row_counts >= 2)
        endpoints_out = np.stack(
            [first_rows[emitted], last_rows[emitted]], axis=1,
        )  # (M, 2, D)
        ids_out = np.asarray(slot_oids, dtype=np.int64)[emitted]
        # Per attribute, the ``(2M, ...)`` column in endpoint order: row
        # 2k is endpoint 0 of line k and row 2k+1 endpoint 1, the order
        # ``endpoints`` flattens in.  Kept only when every emitted line
        # contributed a complete pair, matching the endpoints' own rule.
        attr_columns: dict[str, npt.NDArray] = {}
        for _name in attr_layouts:
            ok = (attr_served[_name][emitted] == lengths[emitted]) & (
                attr_rows[_name][emitted] >= 2
            )
            if emitted.any() and bool(ok.all()):
                pair = np.stack(
                    [attr_first[_name][emitted], attr_last[_name][emitted]], axis=1,
                )
                attr_columns[_name] = pair.reshape(-1, *pair.shape[2:])
    finally:
        _batched_reads_cm.__exit__(None, None, None)

    if endpoints_out.shape[0] == 0:
        return {
            "endpoints": np.zeros((0, 2, ndim), dtype=dtype),
            "vertex_attributes": empty_columns(attr_layouts),
            "line_count": 0,
        }

    # Apply bbox filter
    if bbox is not None:
        bbox_min, bbox_max = np.asarray(bbox[0]), np.asarray(bbox[1])
        # Keep line if either endpoint is inside the bbox
        in_a = np.all(
            (endpoints_out[:, 0] >= bbox_min) & (endpoints_out[:, 0] <= bbox_max),
            axis=1,
        )
        in_b = np.all(
            (endpoints_out[:, 1] >= bbox_min) & (endpoints_out[:, 1] <= bbox_max),
            axis=1,
        )
        mask = in_a | in_b
        endpoints_out = endpoints_out[mask]
        ids_out = ids_out[mask]
        # Two attribute rows per line, so the per-line mask repeats.
        keep_mask = np.repeat(mask, 2)

    # An attribute is returned only when every emitted line contributed a
    # row.  A short column cannot be aligned to ``endpoints``, and a
    # silently misaligned one is worse than an absent one.
    attrs_out: dict[str, npt.NDArray] = {}
    for _name, _col in attr_columns.items():
        attrs_out[_name] = _col[keep_mask] if bbox is not None else _col

    return {
        "endpoints": endpoints_out,
        "vertex_attributes": attrs_out,
        "object_ids": ids_out,
        "line_count": len(endpoints_out),
    }
