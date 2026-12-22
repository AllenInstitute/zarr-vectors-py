"""Level 3 consistency validation — verify data arrays are internally consistent."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr_vectors.constants import (
    ENCODING_DRACO,
    ENCODING_RAW,
    GROUPS,
    OBJECT_ATTRIBUTES,
    OBJECT_INDEX,
    VERTEX_ATTRIBUTES,
    VERTEX_FRAGMENTS,
    VERTICES,
)
from zarr_vectors.core.arrays import (
    _partition_rows,
    chunk_fragments_tile,
    chunk_link_fragments_aligned,
    list_chunk_keys,
    read_chunk_vertices,
    read_object_id_table,
    read_object_manifest_rows,
    read_vertex_fragment_index,
    vertices_dtype,
)
from zarr_vectors.core.store import (
    get_resolution_level,
    list_resolution_levels,
    open_store,
    read_root_metadata,
)
from zarr_vectors.encoding.draco import draco_backend_available, draco_decode_cell
from zarr_vectors.typing import ChunkCoords
from zarr_vectors.validate.metadata import level_fields
from zarr_vectors.validate.structure import ValidationResult

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.core.group import Group


def _lex_sign(offset: ChunkCoords) -> int:
    """Sign of a chunk offset under lexicographic order.

    ``+1`` when the first non-zero component is positive, ``-1`` when it
    is negative, ``0`` for the all-zero offset.  This is the ordering the
    canonical sort induces: sorting endpoints by ``(chunk, vi)`` puts the
    lex-smallest chunk first, so every stored offset in a canonical
    intra-level family is lex-non-negative.
    """
    for c in offset:
        if int(c) > 0:
            return 1
        if int(c) < 0:
            return -1
    return 0


def validate_consistency(store_path: str | Path | Group) -> ValidationResult:
    """Level 3: verify internal data consistency."""
    result = ValidationResult(level=3)

    try:
        root = open_store(store_path)
        meta = read_root_metadata(root)
    except Exception as e:
        result.add_error(f"Cannot open store: {e}")
        return result

    ndim = meta.sid_ndim
    levels = list_resolution_levels(root)
    report = _Report(result)
    level_rows: dict[int, dict] = {}
    link_families: list[tuple] = []

    for li in levels:
        prefix = f"resolution_{li}"
        try:
            lg = get_resolution_level(root, li)
        except Exception as e:
            result.add_error(f"{prefix}: cannot open: {e}")
            continue

        from zarr_vectors.octree_chunks.guard import is_octree_level

        if is_octree_level(lg):
            # Its chunks are leaves, not uniform cells: every check below
            # would misread them.  It has checks of its own.
            _validate_octree_level(lg, ndim, prefix, result)
            continue

        chunk_keys = list_chunk_keys(lg)
        if not chunk_keys:
            result.add_warning(f"{prefix}: no chunk data")
            continue

        chunk_fragment_counts: dict[tuple, int] = {}
        rows: dict[tuple, int] = {}
        extents: dict[tuple, int] = {}
        level_rows[li] = rows

        # Resolve per-level chunk_shape (v0.7 may override root).
        from zarr_vectors.core.metadata import get_level_chunk_shape
        from zarr_vectors.core.store import read_level_metadata
        try:
            level_meta_obj = read_level_metadata(root, li)
        except Exception:
            level_meta_obj = None
        level_chunk_shape = get_level_chunk_shape(meta, level_meta_obj)

        # Determine effective bin shape for this level
        try:
            la = level_fields(root, li, lg)
            level_bin_shape = la.get("bin_shape")
            if level_bin_shape is not None:
                level_bin_shape = tuple(float(x) for x in level_bin_shape)
            elif li == 0:
                level_bin_shape = meta.effective_bin_shape
            else:
                level_bin_shape = level_chunk_shape  # unknown — skip bin checks
        except Exception:
            level_bin_shape = level_chunk_shape
        if any(
            bs <= 0 or abs(cs / bs - round(cs / bs)) > 1e-9
            for cs, bs in zip(level_chunk_shape, level_bin_shape)
        ):
            # Non-tiling bins have no per-bin layout; level 2 judges them.
            level_bin_shape = level_chunk_shape

        # Compute bins_per_chunk for this level
        level_bins_per_chunk = tuple(
            max(1, int(round(cs / bs)))
            for cs, bs in zip(level_chunk_shape, level_bin_shape)
        )
        max_fragments = 1
        for b in level_bins_per_chunk:
            max_fragments *= b

        # Per-bin fragment layout only applies to undifferentiated point-cloud stores.
        # Polylines / lines / graphs / meshes use fragments to represent segments,
        # endpoints, or per-object partitions — not bins.
        geom_types = meta.geometry_types or []
        is_point_cloud_only = (
            "point_cloud" in geom_types
            and not any(gt in geom_types for gt in [
                "polyline", "streamline", "line", "graph",
                "skeleton", "mesh",
            ])
        )
        # Also skip if the store has object_index (fragments are per-object, not per-bin)
        try:
            has_object_index = "object_index" in lg
        except Exception:
            has_object_index = False

        check_bin_layout = is_point_cloud_only and not has_object_index
        # A level claiming ``fragments_tile`` or ``link_fragments_aligned``
        # lets a reader skip the fragment index, so a claim that does not
        # hold is a silently wrong answer.
        claims_tiling = bool(getattr(level_meta_obj, "fragments_tile", False))
        claims_alignment = bool(
            getattr(level_meta_obj, "link_fragments_aligned", False),
        )

        _check_chunks(
            lg, ndim, prefix, report,
            chunk_keys=chunk_keys,
            chunk_shape=level_chunk_shape,
            bounds=meta.bounds,
            bins=(level_bins_per_chunk, level_bin_shape, max_fragments, check_bin_layout),
            claims_tiling=claims_tiling,
            claims_alignment=claims_alignment,
            fragment_counts=chunk_fragment_counts,
            rows=rows,
            extents=extents,
        )

        result.add_pass(
            f"{prefix}: {len(chunk_keys)} chunks decoded, {sum(rows.values())} vertices"
        )

        try:
            evc = level_fields(root, li, lg).get("vertex_count")
            if evc is not None:
                # The fragments' extent, not their summed lengths:
                # fragments may share rows.
                n_rows = sum(extents.values())
                if evc == 0 and n_rows:
                    # 0 is a placeholder some build paths never refresh.
                    result.add_warning(
                        f"{prefix}: metadata vertex_count=0 (not recorded), "
                        f"actual={n_rows} stored vertex rows"
                    )
                elif n_rows != evc:
                    result.add_error(
                        f"{prefix}: metadata vertex_count={evc}, "
                        f"actual={n_rows} stored vertex rows"
                    )
                else:
                    result.add_pass(f"{prefix}: vertex_count matches")
        except Exception:
            pass

        for problem in _dense_index_problems(lg):
            result.add_error(f"{prefix}: {problem}")

        try:
            ids, manifests = read_object_manifest_rows(lg)
            for oid, mf in zip(ids.tolist(), manifests):
                for cc, fragment_index in mf:
                    if cc not in chunk_fragment_counts:
                        report.error(
                            "manifest-chunk",
                            f"{prefix}: obj {oid} refs non-existent chunk {cc}",
                        )
                    elif fragment_index >= chunk_fragment_counts[cc]:
                        report.error(
                            "manifest-fragment",
                            f"{prefix}: obj {oid} refs "
                            f"fragment_idx={fragment_index} >= "
                            f"{chunk_fragment_counts[cc]}",
                        )
            result.add_pass(f"{prefix}: object_index validated ({len(manifests)} objects)")
        except Exception as e:
            if "object_index" in lg:
                result.add_error(f"{prefix}: object_index cannot be read: {e}")

        _check_objects(lg, prefix, result)

        # Walk every links/<delta>/ family.  Two passes:
        #
        # (a) Structural pass — for each <offsets> segment, parse the
        #     dotted relative-offset tuples and check the canonical-sort
        #     invariant (offsets non-negative and non-decreasing in lex
        #     order) on the intra-level, undirected, single-copy families
        #     where it applies.
        # (b) Endpoint-presence pass — read records in input order
        #     via read_links so endpoint 0 is the owning-level
        #     source.  For delta=0 every endpoint must exist in this
        #     level's chunk grid; for delta != 0 only endpoint 0 is
        #     constrained here.
        from zarr_vectors.core.arrays import list_link_deltas, list_link_offsets
        from zarr_vectors.core.paths import links_group_path, parse_offsets
        for d in list_link_deltas(lg):
            family = links_group_path(d)
            try:
                family_meta = lg.read_array_meta(family) or {}
                link_width = int(family_meta.get("link_width", 2))
                link_sid_ndim = int(family_meta.get("sid_ndim", 0))
                directed = bool(family_meta.get("directed", False))
                store = str(family_meta.get("store", "canonical"))
            except Exception:
                continue
            if link_sid_ndim == 0:
                continue

            # Under the offset layout the canonical-sort invariant is a
            # property of the *directory name*, so it costs one parse per
            # offset array rather than one per cell.  It only holds for an
            # undirected, single-copy, intra-level family: directed
            # segments key on input endpoint order, duplicate families lead
            # with each incident chunk, and cross-level records are never
            # sorted (their source is always input endpoint 0) — all three
            # legitimately carry lex-negative offsets.
            enforce_canonical = (
                not directed and store == "canonical" and d == 0
            )
            segments = list_link_offsets(lg, d)
            for seg in segments:
                try:
                    offsets = parse_offsets(
                        seg, sid_ndim=link_sid_ndim, link_width=link_width,
                    )
                except ValueError as exc:
                    result.add_error(
                        f"{prefix}: links[delta={d}] offsets segment "
                        f"{seg!r} malformed: {exc}"
                    )
                    continue
                if not enforce_canonical:
                    continue
                # All-zero offsets are the intra-chunk array — legal, and
                # deduped by the vertex-index tie-break rather than by the
                # offset sign.
                for i, off in enumerate(offsets):
                    if _lex_sign(off) < 0:
                        result.add_error(
                            f"{prefix}: links[delta={d}] segment {seg!r} "
                            f"offset {i + 1} is lexicographically negative; "
                            f"a canonical family stores each record once, "
                            f"under the positive offset"
                        )
                    if i and offsets[i] < offsets[i - 1]:
                        result.add_error(
                            f"{prefix}: links[delta={d}] segment {seg!r} "
                            f"offsets are not non-decreasing; violates the "
                            f"canonical-sort invariant"
                        )

            link_families.append((li, d, lg, family_meta, len(segments)))

    for li, d, lg, family_meta, n_segments in link_families:
        _check_link_ends(
            lg, li, d, family_meta, n_segments, level_rows, f"resolution_{li}", report,
        )

    report.flush()
    return result


class _Report:
    """Errors and warnings of one kind, capped: the first few in full, then a count."""

    LIMIT = 5

    def __init__(self, result: ValidationResult) -> None:
        self.result = result
        self.counts: dict[tuple[str, str], int] = {}

    def _add(self, add: Any, kind: str, msg: str) -> None:
        key = (msg.split(":", 1)[0], kind)
        n = self.counts[key] = self.counts.get(key, 0) + 1
        if n <= self.LIMIT:
            add(msg)

    def error(self, kind: str, msg: str) -> None:
        self._add(self.result.add_error, kind, msg)

    def warning(self, kind: str, msg: str) -> None:
        self._add(self.result.add_warning, kind, msg)

    def flush(self) -> None:
        for (prefix, kind), n in self.counts.items():
            if n > self.LIMIT:
                self.result.add_warning(
                    f"{prefix}: {n - self.LIMIT} more {kind} problems not listed"
                )


#: Chunks whose cells are prefetched together.
_PREFETCH_CHUNKS = 64


def _check_chunks(
    lg: Any,
    ndim: int,
    prefix: str,
    report: _Report,
    *,
    chunk_keys: list,
    chunk_shape: tuple,
    bounds: Any,
    bins: tuple,
    claims_tiling: bool,
    claims_alignment: bool,
    fragment_counts: dict,
    rows: dict,
    extents: dict,
) -> None:
    """Every cell of a uniform level: vertex rows against the fragment index,
    attribute rows against vertex rows, positions against the chunk's box.

    Fills ``fragment_counts``, ``rows`` (stored vertex rows per chunk) and
    ``extents`` (rows the fragments cover).
    """
    bins_per_chunk, bin_shape, max_fragments, check_bin_layout = bins
    has_bins = any(b > 1 for b in bins_per_chunk)
    bin_checks_left = 3

    dtype = vertices_dtype(lg)
    try:
        encoding = lg.read_array_meta(VERTICES).get("encoding", ENCODING_RAW)
    except Exception:
        encoding = ENCODING_RAW
    draco = encoding == ENCODING_DRACO
    draco_readable = draco and draco_backend_available()
    order_kept = draco and lg.read_array_meta(VERTICES).get("vertex_order") == "preserved"
    if draco and not order_kept:
        report.warning(
            "draco-order",
            f"{prefix}: Draco cells were written without vertex order preserved "
            f"(zarr-vectors 0.10 or earlier); links and attributes may refer to "
            f"the wrong vertices",
        )
    eps = float(np.finfo(dtype).eps) if dtype.kind == "f" else 0.0
    size = np.asarray(chunk_shape, dtype=np.float64)

    attributes = _vertex_attribute_layouts(lg, prefix, report)
    # Row width of an attribute that records none: the first cell's.
    widths: dict[str, int] = {name: w for name, (_, w) in attributes.items() if w}
    sized: set[str] = set()   # attributes a cell has confirmed the width of
    outside: list[tuple[tuple, int, int]] = []

    keys = [".".join(str(c) for c in ck) for ck in chunk_keys]
    paths = [VERTICES, VERTEX_FRAGMENTS, *(f"{VERTEX_ATTRIBUTES}/{a}" for a in attributes)]

    for start in range(0, len(chunk_keys), _PREFETCH_CHUNKS):
        block = keys[start : start + _PREFETCH_CHUNKS]
        with lg.batched_reads([(p, block) for p in paths], tolerant=True):
            for ck, key in zip(chunk_keys[start : start + _PREFETCH_CHUNKS], block):
                try:
                    raw = lg.read_bytes(VERTICES, key)
                    fi = read_vertex_fragment_index(lg, ck)
                    n = fi.vertex_extent
                    if draco:
                        # Quantised, so not held to the chunk's box.
                        positions = None
                        stored = n
                        if draco_readable and len(raw):
                            decoded, faces = draco_decode_cell(bytes(raw))
                            if order_kept:
                                stored = len(decoded)
                            if faces.size and faces.max() >= len(decoded):
                                report.error(
                                    "faces",
                                    f"{prefix}: chunk {ck} has a face past its vertices",
                                )
                    else:
                        if len(raw) % (dtype.itemsize * ndim):
                            raise ValueError(
                                f"{len(raw)} bytes is not a whole number of "
                                f"{ndim}-column {dtype} rows"
                            )
                        positions = np.frombuffer(raw, dtype=dtype).reshape(-1, ndim)
                        stored = len(positions)
                except Exception as e:
                    report.error("decode", f"{prefix}: chunk {ck} decode failed: {e}")
                    continue

                fragment_counts[ck] = fi.num_fragments
                rows[ck] = stored
                extents[ck] = n

                if stored != n:
                    msg = (
                        f"{prefix}: chunk {ck} holds {stored} vertex rows but its "
                        f"fragments cover {n}"
                    )
                    # Unindexed rows past the last fragment are readable, but
                    # only without per-vertex attributes, which are sized by
                    # the fragment extent.
                    if stored > n and not attributes:
                        report.warning("vertex-rows", msg)
                    else:
                        report.error("vertex-rows", msg)

                for name, (attr_dtype, _) in attributes.items():
                    try:
                        cell = lg.read_bytes(f"{VERTEX_ATTRIBUTES}/{name}", key)
                    except Exception as e:
                        report.error(
                            "attribute",
                            f"{prefix}: attribute {name!r} chunk {ck} cannot be read: {e}",
                        )
                        continue
                    if not cell:
                        if n:
                            report.error(
                                "attribute",
                                f"{prefix}: attribute {name!r} has no cell for chunk {ck}, "
                                f"which holds {n} vertices",
                            )
                        continue
                    if not n:
                        continue
                    row = attr_dtype.itemsize * widths.get(name, 0)
                    if not row and len(cell) % (n * attr_dtype.itemsize) == 0:
                        widths[name] = len(cell) // (n * attr_dtype.itemsize)
                        row = attr_dtype.itemsize * widths[name]
                    if (
                        widths.get(name) == 1 and name not in sized
                        and len(cell) != n * row and len(cell) % (n * row) == 0
                    ):
                        # Written by a release that recorded one column for
                        # every attribute; readers size rows by the cell.
                        widths[name] = len(cell) // (n * row)
                        row *= widths[name]
                        report.warning(
                            "attribute-width",
                            f"{prefix}: attribute {name!r} declares 1 column but its "
                            f"rows hold {widths[name]}",
                        )
                    sized.add(name)
                    if not row or len(cell) != n * row:
                        report.error(
                            "attribute",
                            f"{prefix}: attribute {name!r} chunk {ck} holds {len(cell)} "
                            f"bytes, not {n} rows of its {attr_dtype} width",
                        )

                if claims_tiling and not chunk_fragments_tile(lg, ck, stored):
                    # Rows nothing references are exactly what this claim
                    # would make a reader return.
                    report.result.add_error(
                        f"{prefix}: fragments_tile is set but chunk {ck} "
                        f"does not tile its buffer"
                    )
                    claims_tiling = False   # one report per level is enough

                if claims_alignment and not chunk_link_fragments_aligned(lg, ck):
                    report.result.add_error(
                        f"{prefix}: link_fragments_aligned is set but chunk {ck}'s "
                        f"intra-chunk links are not filed by vertex fragment"
                    )
                    claims_alignment = False

                # Undifferentiated point clouds with explicit bins only.
                if check_bin_layout and has_bins and fi.num_fragments > max_fragments:
                    report.error(
                        "bins",
                        f"{prefix}: chunk {ck} has {fi.num_fragments} fragments, "
                        f"exceeds bins_per_chunk product {max_fragments}",
                    )

                if positions is None or not len(positions):
                    continue

                finite = np.isfinite(positions)
                if not finite.all():
                    report.warning(
                        "NaN/Inf",
                        f"{prefix}: chunk {ck} has "
                        f"{int((~finite.all(axis=1)).sum())} vertices with NaN/Inf",
                    )
                lo = np.asarray(ck[-ndim:], dtype=np.float64) * size
                hi = lo + size
                tol = 4 * eps * np.maximum(np.maximum(np.abs(lo), np.abs(hi)), size)
                out = ((positions < lo - tol) | (positions > hi + tol)).any(axis=1)
                if out.any():
                    n_out = int(out.sum())
                    outside.append((ck, n_out, len(positions)))
                    report.warning(
                        "outside-chunk",
                        f"{prefix}: chunk {ck} has {n_out} vertices outside its box",
                    )

                if check_bin_layout and has_bins and bin_checks_left and stored == n:
                    bin_checks_left -= 1
                    _check_bins(
                        _partition_rows(positions, fi), ck, bins_per_chunk,
                        bin_shape, prefix, report,
                    )

    _check_grid(lg, ndim, size, bounds, outside, prefix, report)


def _check_grid(
    lg: Any,
    ndim: int,
    size: np.ndarray,
    bounds: Any,
    outside: list,
    prefix: str,
    report: _Report,
) -> None:
    """The chunk_shape the metadata records must be the one the cells were
    written with.  Vertices outside their boxes are only warnings on their
    own; together with a cell grid too small for the store's bounds, or with
    whole chunks outside, they mean the chunk_shape is wrong."""
    if not outside:
        return
    grid = lg.chunk_grid_bounds(VERTICES)
    short = False
    if grid is not None and bounds:
        origin, shape = grid
        origin = np.asarray(origin or (0,) * len(shape))[-ndim:]
        end = origin + np.asarray(shape)[-ndim:]
        first = np.floor(np.asarray(bounds[0], dtype=np.float64) / size)
        last = np.floor(np.asarray(bounds[1], dtype=np.float64) / size)
        short = bool((first < origin).any() or (last >= end).any())
    whole = [ck for ck, n_out, n in outside if n_out == n and n > 1]
    if short or whole:
        why = (
            "the vertices array's cell grid does not span the store bounds"
            if short else f"every vertex of chunk {whole[0]} is outside its box"
        )
        report.result.add_error(
            f"{prefix}: chunk_shape {tuple(size.tolist())} does not match the "
            f"stored chunks: {why}"
        )


def _check_bins(
    fragments: list,
    ck: tuple,
    bins_per_chunk: tuple,
    bin_shape: tuple,
    prefix: str,
    report: _Report,
) -> None:
    """Spot-check that each bin fragment's points lie in its bin."""
    from zarr_vectors.spatial.chunking import fragment_index_to_bin

    for vi, fragment in enumerate(fragments):
        if len(fragment) == 0:
            continue
        try:
            bin_coords = fragment_index_to_bin(vi, ck, bins_per_chunk)
        except Exception:
            continue
        bin_lo = np.array(
            [bc * bs for bc, bs in zip(bin_coords, bin_shape)], dtype=np.float64,
        )
        bin_hi = bin_lo + np.array(bin_shape, dtype=np.float64)
        tol = 1e-4   # float rounding
        n_out = int(np.any(
            (fragment < bin_lo - tol) | (fragment >= bin_hi + tol), axis=1,
        ).sum())
        if n_out:
            report.warning(
                "outside-bin",
                f"{prefix}: chunk {ck} fragment[{vi}] has {n_out} points "
                f"outside bin {bin_coords} bounds",
            )


def _vertex_attribute_layouts(
    lg: Any, prefix: str, report: _Report,
) -> dict[str, tuple[np.dtype, int]]:
    """``{name: (dtype, ncols)}`` for every vertex attribute array; ``ncols``
    is 0 when the array records no row shape."""
    if VERTEX_ATTRIBUTES not in lg:
        return {}
    out: dict[str, tuple[np.dtype, int]] = {}
    for name in sorted(lg[VERTEX_ATTRIBUTES].children()):
        path = f"{VERTEX_ATTRIBUTES}/{name}"
        if not lg.standalone_array_exists(path):
            continue
        try:
            stamp = lg.read_array_meta(path)
            row_shape = stamp.get("row_shape")
            names = stamp.get("channel_names")
            if row_shape is not None:
                width = int(np.prod(row_shape, dtype=np.int64))
            else:
                width = len(names) if names else 0
            out[name] = (np.dtype(stamp.get("dtype") or "float32"), width)
        except Exception as e:
            report.result.add_error(f"{prefix}: attribute {name!r} metadata: {e}")
    return out


def _check_link_ends(
    lg: Any,
    li: int,
    delta: int,
    family_meta: dict,
    n_segments: int,
    level_rows: dict[int, dict],
    prefix: str,
    report: _Report,
) -> None:
    """Every endpoint of every record names a stored chunk and a row in it."""
    from zarr_vectors.core.arrays import read_link_arrays

    what = f"{prefix}: links[delta={delta}]"
    try:
        chunks, vi = read_link_arrays(lg, delta=delta)
    except Exception as e:
        report.result.add_error(f"{what} cannot be read: {e}")
        return

    # One row per on-disk record (duplicated copies counted), which must
    # match the family's recorded count.
    if "num_physical_records" in family_meta:
        expected = int(family_meta["num_physical_records"])
        if expected != len(vi):
            report.result.add_error(
                f"{what} num_physical_records={expected} != {len(vi)} rows on disk"
            )

    for end in range(vi.shape[1] if len(vi) else 0):
        # Endpoint 0 is the owning level's; the others are ``delta`` away.
        rows = level_rows.get(li if end == 0 else li + delta)
        if rows is None:
            continue   # that level is absent or checked as an octree
        # Chunk coords packed to one integer each: unique over rows is far slower.
        coords = chunks[:, end, :]
        low = coords.min(axis=0)
        dims = coords.max(axis=0) - low + 1
        packed, inverse = np.unique(
            np.ravel_multi_index(tuple((coords - low).T), dims), return_inverse=True,
        )
        inverse = inverse.reshape(-1)
        keys = [
            tuple(k) for k in (np.stack(np.unravel_index(packed, dims), 1) + low).tolist()
        ]
        limit = np.array([rows.get(k, -1) for k in keys], dtype=np.int64)[inverse]
        for k in [k for k in keys if k not in rows]:
            source = "source " if end == 0 else ""
            report.error(
                "link-chunk", f"{what} refs non-existent {source}chunk {k}",
            )
        bad = np.flatnonzero((limit >= 0) & ((vi[:, end] < 0) | (vi[:, end] >= limit)))
        if len(bad):
            r = int(bad[0])
            report.result.add_error(
                f"{what}: {len(bad)} records name a vertex row outside their chunk "
                f"(endpoint {end}), e.g. row {int(vi[r, end])} of chunk "
                f"{keys[inverse[r]]}, which holds {int(limit[r])}"
            )
    report.result.add_pass(
        f"{what} validated ({len(vi)} links across {n_segments} offset arrays)"
    )


def _check_objects(lg: Any, prefix: str, result: ValidationResult) -> None:
    """Object counts, object attribute lengths and group members against the
    object index."""
    from zarr_vectors.core import dense_manifests as dense

    if not lg.array_exists(OBJECT_INDEX):
        return
    try:
        meta = lg.read_array_meta(OBJECT_INDEX)
        if "num_objects" not in meta:
            return
        num_objects = int(meta["num_objects"])
        if dense.is_dense(lg, meta):
            present = dense.present_mask(lg)
        elif lg.array_exists(f"{OBJECT_INDEX}/manifests"):
            _, manifests = read_object_manifest_rows(lg)
            present = np.fromiter((len(m) > 0 for m in manifests), bool, len(manifests))
        else:
            return
        table = read_object_id_table(lg)
    except Exception as e:
        result.add_error(f"{prefix}: object_index cannot be read: {e}")
        return

    if len(present) != num_objects:
        result.add_error(
            f"{prefix}: object_index num_objects={num_objects} but it holds "
            f"{len(present)} manifest rows"
        )
    elif table is not None and len(table) != num_objects:
        result.add_error(
            f"{prefix}: object_index num_objects={num_objects} but object_ids "
            f"holds {len(table)} rows"
        )
    if "num_present" in meta:
        actual = int(present[:num_objects].sum())
        if int(meta["num_present"]) != actual:
            result.add_error(
                f"{prefix}: object_index num_present={meta['num_present']} but "
                f"{actual} manifests are non-empty"
            )

    if OBJECT_ATTRIBUTES in lg:
        for name in sorted(lg[OBJECT_ATTRIBUTES].children()):
            path = f"{OBJECT_ATTRIBUTES}/{name}"
            if not lg.standalone_array_exists(path):
                continue
            length = int(lg.zarr_group[path].shape[0])
            if length != num_objects:
                result.add_error(
                    f"{prefix}: object attribute {name!r} has {length} rows for "
                    f"{num_objects} objects"
                )

    if not lg.array_exists(GROUPS):
        return
    try:
        ranges = lg.read_array_meta(GROUPS).get("group_ranges") or {}
        blobs = lg.read_vlen_array(GROUPS)
    except Exception as e:
        result.add_error(f"{prefix}: groups cannot be read: {e}")
        return
    ids = np.arange(num_objects) if table is None else table[:num_objects]
    ids = np.sort(ids)
    for gid, blob in enumerate(blobs):
        if str(gid) in ranges:
            lo, hi = ranges[str(gid)]
            missing = (hi - lo) - int(np.searchsorted(ids, hi) - np.searchsorted(ids, lo))
        else:
            members = np.frombuffer(blob, dtype=np.int64)
            missing = int((~np.isin(members, ids)).sum())
        if missing:
            result.add_error(
                f"{prefix}: group {gid} has {missing} members that are not "
                f"objects of this level ({num_objects} objects)"
            )


def _validate_octree_level(lg: Any, ndim: int, prefix: str, result: ValidationResult) -> None:
    """Level 3 checks for a level with octree chunks, in place of the uniform ones
    (see ``docs/spec/chunking/octree_chunks.md``, Compatibility)."""
    from zarr_vectors.core.arrays import list_link_deltas
    from zarr_vectors.encoding.octree_marker import OCTREE_MARKER_CODEC, has_marker
    from zarr_vectors.octree_chunks.convert import cell_table, leaf_table, read_octree_link_cells
    from zarr_vectors.octree_chunks.guard import octree_meta, unfinished

    block = octree_meta(lg) or {}
    if "converting" in block:
        result.add_error(f"{prefix}: {unfinished(block)}")
        return
    try:
        table = leaf_table(lg)
        cells = cell_table(lg)
    except Exception as e:
        result.add_error(f"{prefix}: octree chunks: cannot read the leaf and cell tables: {e}")
        return
    _check_octree_shards(lg, table, prefix, result)
    n_leaves = len(table)
    anchors = [tuple(a) for a in table.anchors().tolist()]
    leaf_at = {a: n for n, a in enumerate(anchors)}
    stored = {tuple(int(c) for c in ck) for ck in list_chunk_keys(lg)}
    for what, bad in (
        ("leaf anchors with no vertex chunk", [a for a in anchors if a not in stored]),
        ("vertex chunks at no leaf's anchor", sorted(stored - set(anchors))),
    ):
        if bad:
            result.add_error(f"{prefix}: octree chunks: {len(bad)} {what}, e.g. {bad[0]}")

    leaf_col = cells[:, 3] if len(cells) else np.zeros(0, np.int64)
    if len(cells) and ((leaf_col < 0) | (leaf_col >= n_leaves)).any():
        result.add_error(f"{prefix}: octree chunks: the cell table names leaves that do not exist")
        return
    cell_rows = np.bincount(leaf_col, weights=cells[:, 4], minlength=n_leaves).astype(np.int64)
    cell_frags = np.bincount(leaf_col, weights=cells[:, 5], minlength=n_leaves).astype(np.int64)
    rows = np.zeros(n_leaves, dtype=np.int64)
    frags = np.zeros(n_leaves, dtype=np.int64)
    keys = [".".join(str(c) for c in a) for a in anchors if a in stored]
    with lg.batched_reads([(VERTICES, keys), (VERTEX_FRAGMENTS, keys)]):
        for n, a in enumerate(anchors):
            if a not in stored:
                continue
            try:
                groups = read_chunk_vertices(lg, a, ndim=ndim, _leaf=True)
            except Exception as e:
                result.add_error(f"{prefix}: leaf {n} (chunk {a}) decode failed: {e}")
                continue
            rows[n] = sum(len(g) for g in groups)
            frags[n] = len(groups)
    weight = np.asarray(table.weight, dtype=np.int64)
    for what, other in (("leaf table weight", weight), ("cell table vertices", cell_rows)):
        bad = np.flatnonzero(rows != other)
        if len(bad):
            n = int(bad[0])
            result.add_error(
                f"{prefix}: octree chunks: {len(bad)} leaves hold a different vertex count "
                f"than the {what}, e.g. leaf {n}: {int(rows[n])} vs {int(other[n])}"
            )
    bad = np.flatnonzero(frags != cell_frags)
    if len(bad):
        n = int(bad[0])
        result.add_error(
            f"{prefix}: octree chunks: {len(bad)} leaves hold a different fragment count "
            f"than the cell table, e.g. leaf {n}: {int(frags[n])} vs {int(cell_frags[n])}"
        )
    total = int(rows.sum())
    evc = (lg.attrs.get("zarr_vectors") or {}).get("vertex_count")
    if evc is not None and int(evc) != total:
        result.add_error(f"{prefix}: metadata vertex_count={evc}, actual={total}")
    _check_octree_attribute_rows(lg, anchors, stored, rows, frags, prefix, result)

    try:
        ids, manifests = read_object_manifest_rows(lg)
    except Exception:
        ids, manifests = np.zeros(0, np.int64), []
    for oid, mf in zip(ids.tolist(), manifests):
        for cc, f in mf:
            n = leaf_at.get(tuple(int(c) for c in cc))
            if n is None:
                result.add_error(f"{prefix}: obj {oid} refs {cc}, which is no leaf's anchor")
            elif not 0 <= int(f) < frags[n]:
                result.add_error(f"{prefix}: obj {oid} refs fragment_idx={f} of leaf {n}, "
                                 f"which has {int(frags[n])}")

    _check_objects(lg, prefix, result)

    n_links = 0
    for d in list_link_deltas(lg):
        if d != 0:
            result.add_error(f"{prefix}: links[delta={d}] on a level with octree chunks "
                             f"(links between levels are not supported with them)")
    try:
        src, r_src, oth, r_oth = read_octree_link_cells(lg, table)
    except Exception as e:
        result.add_error(f"{prefix}: octree links unreadable: {e}")
    else:
        n_links = len(src)
        if (oth < 0).any():
            result.add_error(f"{prefix}: octree links: {int((oth < 0).sum())} name a leaf "
                             f"that is not stored")
        ok = oth >= 0
        for end, (leaf, row) in enumerate(((src, r_src), (oth, r_oth))):
            bad = ok & ((row < 0) | (row >= rows[np.where(ok, leaf, 0)]))
            if bad.any():
                result.add_error(f"{prefix}: octree links: {int(bad.sum())} name a row "
                                 f"past the end of their leaf (endpoint {end})")
        family = (lg.read_array_meta("links/0") or {}) if lg.array_exists("links/0") else {}
        if "num_physical_records" in family and int(family["num_physical_records"]) != n_links:
            result.add_error(f"{prefix}: octree links: num_physical_records="
                             f"{family['num_physical_records']} != {n_links} stored")

    try:
        if stored and not has_marker(lg.zarr_group[VERTICES]):
            result.add_warning(
                f"{prefix}: octree chunks, but vertices lacks the {OCTREE_MARKER_CODEC} "
                f"codec: a reader without octree chunks would read its leaves as cells"
            )
    except Exception:
        pass
    result.add_pass(
        f"{prefix}: octree chunks: {n_leaves} leaves, {total} vertices, {n_links} links validated"
    )


def _check_octree_attribute_rows(
    lg: Any, anchors: list[tuple[int, ...]], stored: set, rows: Any, frags: Any,
    prefix: str, result: ValidationResult,
) -> None:
    """Each attribute array holds one row per vertex (or fragment) of every leaf."""
    from zarr_vectors.constants import FRAGMENT_ATTRIBUTES, VERTEX_ATTRIBUTES

    for family, counts in ((VERTEX_ATTRIBUTES, rows), (FRAGMENT_ATTRIBUTES, frags)):
        if not lg.array_exists(family):
            continue
        for name in sorted(lg[family].children()):
            path, size, bad = f"{family}/{name}", 0, []
            for n, a in enumerate(anchors):
                if a not in stored:
                    continue
                try:
                    length = len(lg.read_bytes(path, ".".join(str(c) for c in a)))
                except Exception:
                    length = -1
                count = int(counts[n])
                q, r = divmod(length, count) if count else (0, length)
                if r or (count and (q <= 0 or (size and q != size))):
                    bad.append(n)
                else:
                    size = size or q
            if bad:
                result.add_error(
                    f"{prefix}: octree chunks: {path} does not hold one row per "
                    f"{'vertex' if family == VERTEX_ATTRIBUTES else 'fragment'} in "
                    f"{len(bad)} leaves, e.g. leaf {bad[0]}"
                )


def _check_octree_shards(lg: Any, table: Any, prefix: str, result: ValidationResult) -> None:
    """No leaf wider than the level's ``max_leaf_cells``, nor outside one shard of
    its arrays' current shard grid (a resharding may split leaves): an error
    with a recorded cap, a warning without, unreported with ``fit_shards=False``."""
    from zarr_vectors.octree_chunks.convert import array_shard_grid

    if not len(table):
        return
    cap = table.max_leaf_cells
    sides = table.sides()
    if cap is not None and int(sides.max()) > int(cap):
        n = int(np.argmax(sides))
        result.add_error(
            f"{prefix}: octree chunks: {int((sides > cap).sum())} leaves are wider than the "
            f"level's max_leaf_cells={cap}, e.g. leaf {table.key(n)} "
            f"({int(sides[n])} cells per side)"
        )
    if not table.fit_shards:
        return
    try:
        grid = array_shard_grid(lg)
    except Exception:
        grid = None
    if grid is None or grid[0] is None or len(grid[0]) != 3:
        return
    shard, origin = grid
    bad = table.straddling(shard, origin)
    if not len(bad):
        return
    n = int(bad[0])
    msg = (
        f"{prefix}: octree chunks: {len(bad)} leaves are not inside one shard of "
        f"{list(shard)} cells, e.g. leaf {table.key(n)} ({int(sides[n])} cells per side "
        f"at cell {tuple(table.anchors()[n].tolist())}), so its data sits in its anchor's "
        f"shard and per-shard writes and reads miss it; run zarr_vectors.octree_chunks."
        f"to_uniform, then to_octree, to fit the leaves to these shards"
    )
    if cap is not None:
        fitted = (f"shards of {list(table.shard_shape)} cells" if table.shard_shape is not None
                  else "no shards")
        result.add_error(f"{msg} (it was converted with leaves capped at {cap} cells for "
                         f"{fitted} and has been resharded since)")
    else:
        result.add_warning(f"{msg} (it was converted without a leaf cap)")


def _dense_index_problems(lg: Any) -> list[str]:
    """What is wrong with a dense object index's arrays (spec L1/L2)."""
    from zarr_vectors.core import dense_manifests as dense

    try:
        if not dense.is_dense(lg):
            return []
        meta = lg.read_array_meta("object_index") or {}
    except Exception:
        return []
    problems = []
    for path in (dense.SPANS_PATH, dense.BLOCKS_PATH, "object_index/object_ids"):
        if not lg.array_exists(path):
            problems.append(f"dense object_index is missing {path}")
    if lg.array_exists("object_index/manifests"):
        problems.append("dense object_index also has a vlen manifests array")
    if problems:
        return problems
    spans = np.asarray(lg.read_array(dense.SPANS_PATH))
    blocks_node = lg.zarr_group[dense.BLOCKS_PATH]
    blocks_shape = blocks_node.shape
    blocks_dtype = np.dtype(blocks_node.dtype)
    if spans.dtype != np.int64:
        problems.append(f"manifest_spans is {spans.dtype}; expected int64")
    if blocks_dtype.name not in dense.BLOCK_DTYPES:
        problems.append(
            f"manifest_blocks is {blocks_dtype}; expected one of "
            f"{', '.join(dense.BLOCK_DTYPES)}"
        )
    stamped = meta.get(dense.BLOCK_DTYPE_ATTR)
    if stamped is not None and stamped != blocks_dtype.name:
        problems.append(
            f"object_index says {dense.BLOCK_DTYPE_ATTR}={stamped!r}, but "
            f"manifest_blocks is {blocks_dtype}"
        )
    n, sid = int(meta.get("num_objects", spans.shape[0])), int(meta.get("sid_ndim", 0))
    if spans.ndim != 2 or spans.shape[1] != 2 or spans.shape[0] < n:
        problems.append(f"manifest_spans has shape {spans.shape}; expected ({n}, 2)")
        return problems
    if sid and blocks_shape[1:] != (sid + 1,):
        problems.append(
            f"manifest_blocks has shape {blocks_shape}; expected (n, {sid + 1})"
        )
    used = spans[:n]
    if (used[:, 1] < 0).any():
        problems.append("manifest_spans has a negative count")
    live = used[used[:, 1] > 0]
    if live.size and (
        (live[:, 0] < 0).any() or (live[:, 0] + live[:, 1] > blocks_shape[0]).any()
    ):
        problems.append("manifest_spans reaches past the end of manifest_blocks")
    return problems
