"""Row-level edits: moving, adding and removing single vertex rows.

A chunk's vertices are one buffer cut into fragments, and links address a
vertex by its row in that buffer.  Changing how many rows a fragment holds
therefore shifts every later row, so each such change is made inside
:func:`rows_changing`, which re-points (or drops) every link record that
named a shifted, moved or removed row, together with its link attributes.

Fragment indices never change: a fragment that loses its last row stays as
an empty slot, and new fragments are appended.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from zarr_vectors.constants import (
    LINK_ATTRIBUTES,
    LINKS_EXPLICIT,
    LINKS_IMPLICIT_BRANCHES,
    OBJECT_INDEX,
)
from zarr_vectors.core.paths import (
    link_attributes_group_path,
    links_group_path,
    parse_offsets,
)
from zarr_vectors.exceptions import DamagedDataError, EditError
from zarr_vectors.ops.change_set import LinkCell, link_cell
from zarr_vectors.spatial.boundary import anchor_chunk, apply_perm_inverse
from zarr_vectors.typing import ChunkCoords, ObjectManifest

if TYPE_CHECKING:
    from zarr_vectors.ops.change_set import ChunkChangeBuilder
    from zarr_vectors.ops.edit import EditSession, PropagateTo

_CHAIN_GEOMETRIES = {"polyline", "streamline", "line"}

Entry = tuple[ChunkCoords, int]


def _cc(coords: Sequence[int]) -> ChunkCoords:
    return tuple(int(c) for c in coords)


def _level_group(session: EditSession, level: int):
    from zarr_vectors.core.store import get_resolution_level

    return get_resolution_level(session.root, level)


# ---------------------------------------------------------------------
# Manifests and fragment ownership
# ---------------------------------------------------------------------

def get_manifest(session: EditSession, level: int, oid: int) -> ObjectManifest:
    """``oid``'s manifest, including pending edits of this session."""
    pending = session._manifest_ops.get((level, oid))
    if pending is not None:
        return list(pending.new_manifest or [])
    cached = session._manifest_cache.get((level, oid))
    if cached is None:
        from zarr_vectors.core.arrays import read_object_manifests

        lg = _level_group(session, level)
        found = {}
        if lg.array_exists(OBJECT_INDEX):
            found = read_object_manifests(lg, ids=[int(oid)])
        if int(oid) not in found:
            raise EditError(f"object_id {oid} is not at level {level}")
        cached = [(_cc(c), int(f)) for c, f in found[int(oid)]]
        session._manifest_cache[(level, oid)] = cached
    return list(cached)


def set_manifest(
    session: EditSession, level: int, oid: int, manifest: ObjectManifest,
) -> None:
    """Stage ``oid``'s manifest and keep the ownership table in step."""
    from zarr_vectors.ops.change_set import ManifestOp

    try:
        old = get_manifest(session, level, oid)
    except EditError:
        old = []  # a new object
    new = [(_cc(c), int(f)) for c, f in manifest]
    session._manifest_ops[(level, oid)] = ManifestOp(
        level=level, object_id=oid, new_manifest=new,
    )
    for cc, _f in (*old, *new):
        session._manifest_chunks.add((level, cc))
    owners = session._fragment_owners
    for cc, f in set(old) - set(new):
        if (level, cc) in session._owned_chunks:
            held = owners.get((level, cc, f), [])
            if oid in held:
                held.remove(oid)
    for cc, f in set(new) - set(old):
        if (level, cc) in session._owned_chunks:
            held = owners.setdefault((level, cc, f), [])
            if oid not in held:
                held.append(oid)


def chunk_owners(session: EditSession, level: int, cc: ChunkCoords) -> None:
    """Fill ``session._fragment_owners`` for every fragment of one chunk.

    Read from the ``fragment_attributes/object_id`` column when the level
    has it, else found by one numpy pass over the manifests.
    """
    if (level, cc) in session._owned_chunks:
        return
    lg = _level_group(session, level)
    found: dict[int, list[int]] = {}
    column = _owner_column(lg, cc)
    if column is not None:
        for f, oid in enumerate(column.tolist()):
            if oid >= 0:
                found[f] = [oid]
    elif lg.array_exists(OBJECT_INDEX):
        coords, frags, oids = _manifest_table(session, level)
        if len(frags) and coords.shape[1] == len(cc):
            rows = np.flatnonzero(np.all(coords == np.asarray(cc), axis=1))
            for f, oid in zip(frags[rows].tolist(), oids[rows].tolist()):
                held = found.setdefault(f, [])
                if oid not in held:
                    held.append(oid)
    pending = {
        oid: op for (lv, oid), op in session._manifest_ops.items() if lv == level
    }
    if pending:
        found = {f: [o for o in held if o not in pending] for f, held in found.items()}
        for oid, op in pending.items():
            for c, f in op.new_manifest or []:
                if c == cc and oid not in found.setdefault(f, []):
                    found[f].append(oid)
    for f, held in found.items():
        session._fragment_owners[(level, cc, f)] = held
    session._owned_chunks.add((level, cc))


def _owner_column(lg, cc: ChunkCoords) -> npt.NDArray[np.int64] | None:
    """The stored owner column of one chunk, if it can be trusted."""
    from zarr_vectors.core.arrays import (
        FRAGMENT_OWNER_ATTR,
        FRAGMENT_OWNER_SHARED,
        read_chunk_fragment_attributes,
        read_vertex_fragment_index,
    )

    try:
        column = np.asarray(read_chunk_fragment_attributes(
            lg, FRAGMENT_OWNER_ATTR, cc, dtype=np.int64,
        )).reshape(-1)
        n = read_vertex_fragment_index(lg, cc).num_fragments
    except DamagedDataError:
        raise
    except Exception:
        return None
    if len(column) != n or np.any(column == FRAGMENT_OWNER_SHARED):
        return None
    return column


def _manifest_table(session: EditSession, level: int):
    """``(chunk_coords, fragment, object_id)`` of every stored manifest row."""
    if level not in session._csr:
        from zarr_vectors.core.arrays import read_all_object_manifests_csr

        csr = read_all_object_manifests_csr(_level_group(session, level))
        counts = np.diff(csr.offsets)
        ids = (
            np.arange(len(counts), dtype=np.int64)
            if csr.object_ids is None else np.asarray(csr.object_ids)
        )
        session._csr[level] = (
            np.asarray(csr.chunk_coords), np.asarray(csr.fragment_idx),
            np.repeat(ids, counts),
        )
    return session._csr[level]


def owners_of(session: EditSession, level: int, cc: ChunkCoords, f: int) -> list[int]:
    chunk_owners(session, level, cc)
    return list(session._fragment_owners.get((level, cc, f), ()))


def _replace_entry(
    session: EditSession, level: int, entry: Entry,
    by: list[Entry], oids: Sequence[int],
) -> None:
    for oid in oids:
        manifest = get_manifest(session, level, oid)
        out: ObjectManifest = []
        for e in manifest:
            out.extend(by if e == entry else [e])
        set_manifest(session, level, oid, out)


# ---------------------------------------------------------------------
# Link records
# ---------------------------------------------------------------------

def _stored_link_cells(
    session: EditSession, level: int, delta: int, ndim: int, width: int,
) -> list[tuple[tuple, set[ChunkCoords]]]:
    """``(offsets, source chunks)`` of each stored segment of a link family.

    Listing them reads every cell of the family, so it is done once between
    two flushes.
    """
    known = session._stored_links.get((level, delta))
    if known is None:
        from zarr_vectors.core.arrays import list_link_offsets

        lg = _level_group(session, level)
        with lg.cached_nodes():
            known = [
                (parse_offsets(seg, sid_ndim=ndim, link_width=width), {
                    _cc(k.split("."))
                    for k in lg.list_chunks(f"{links_group_path(delta)}/{seg}")
                })
                for seg in list_link_offsets(lg, delta)
            ]
        session._stored_links[(level, delta)] = known
    return known


def _load_naming_cells(
    session: EditSession, lg, src_level: int, delta: int, width: int,
    level: int, cc: ChunkCoords,
) -> None:
    """Load the cells of one link family that name a row of chunk ``cc``."""
    from zarr_vectors.core.arrays import _link_scales

    wanted: list[tuple[tuple, ChunkCoords]] = []
    for offsets, present in _stored_link_cells(session, src_level, delta, len(cc), width):
        sources: set[ChunkCoords] = set()
        if delta == 0:
            sources.add(cc)
            sources.update(tuple(a - b for a, b in zip(cc, off)) for off in offsets)
        elif src_level == level:
            sources.add(cc)
        else:
            scales = _link_scales(lg, delta, len(cc))
            for s in present:
                anchor = anchor_chunk(s, *scales)
                if any(tuple(a + b for a, b in zip(anchor, off)) == cc for off in offsets):
                    sources.add(s)
        for s in sorted(sources & present):
            loaded = session._builders.get((src_level, s))
            if loaded is None or link_cell(delta, offsets) not in loaded.link_groups:
                wanted.append((offsets, s))
    if not wanted:
        return
    keys = [".".join(map(str, s)) for s in sorted({s for _, s in wanted})]
    arrays = [links_group_path(delta)]
    if lg.array_exists(LINK_ATTRIBUTES):
        arrays += [
            path for path in (
                link_attributes_group_path(name, delta)
                for name in lg[LINK_ATTRIBUTES].children()
            ) if lg.array_exists(path)
        ]
    builders = {s: session._builder(src_level, s) for _, s in wanted}
    with lg.batched_reads([(array, keys) for array in arrays]):
        for offsets, s in wanted:
            builders[s].require_links(
                session.root, delta=delta, link_width=width, offsets=offsets,
                level_group=lg,
            )


def _load_linked(session: EditSession, level: int, cc: ChunkCoords) -> None:
    """Load every link cell, at any level, with an endpoint in this chunk."""
    if (level, cc) in session._linked:
        return
    from zarr_vectors.core.arrays import link_family_policy, list_link_deltas
    from zarr_vectors.core.store import list_resolution_levels

    with session.root.cached_nodes():
        for src_level in list_resolution_levels(session.root):
            lg = _level_group(session, src_level)
            for delta in list_link_deltas(lg):
                if src_level != level and src_level + delta != level:
                    continue
                policy = link_family_policy(lg, delta)
                if policy is None:
                    continue
                width, _sid, _directed, store = policy
                if store == "duplicate":
                    raise EditError(
                        f"links/{delta} is stored in 'duplicate' mode, which "
                        f"vertex edits cannot keep consistent"
                    )
                _load_naming_cells(session, lg, src_level, delta, width, level, cc)
    session._linked.add((level, cc))


def _cell_ends(
    session: EditSession, builder: ChunkChangeBuilder, cell: LinkCell,
) -> list[tuple[int, ChunkCoords]]:
    """``(level, chunk)`` of each endpoint of a cell, in stored order."""
    delta, offsets = cell
    width = builder.link_policy[cell][0]
    src = builder.chunk
    anchor = src
    if delta:
        from zarr_vectors.core.arrays import _link_scales

        scales = _link_scales(_level_group(session, builder.level), delta, len(src))
        anchor = anchor_chunk(src, *scales)
    if offsets is None:
        offsets = ((0,) * len(src),) * (width - 1)
    return [(builder.level, src)] + [
        (builder.level + delta, tuple(a + b for a, b in zip(anchor, off)))
        for off in offsets
    ]


Record = tuple[int, int, list[tuple[ChunkCoords, int]], dict]
"""``(source_level, delta, [(chunk, row), ...], {attribute: rows})``."""


def _input_order(row: npt.NDArray, ends: list, width: int) -> list:
    if len(row) == width:
        return ends
    return apply_perm_inverse(ends, int(row[0]), width)


def _buckets(session: EditSession, level: int, delta: int, record: list):
    """Where ``record`` is stored: ``(builder, cell, packed rows)`` each."""
    from zarr_vectors.core.arrays import (
        _pack_link_rows,
        _partition_links,
        link_family_policy,
        links_has_perm,
    )

    lg = _level_group(session, level)
    ndim = len(record[0][0])
    width = len(record)
    policy = link_family_policy(lg, delta)
    directed, store = (False, "canonical") if policy is None else policy[2:]
    found = _partition_links(
        lg, [record], width, ndim, delta=delta, directed=directed, store=store,
    )
    for (seg, src), entries in sorted(found.items()):
        offsets = parse_offsets(seg, sid_ndim=ndim, link_width=width)
        builder = session._builder(level, src)
        builder.require_links(
            session.root, delta=delta, link_width=width, offsets=offsets,
        )
        rows = _pack_link_rows(
            entries,
            has_perm=links_has_perm(offsets, delta=delta, directed=directed, store=store),
            link_width=width, dtype=np.int64,
        )
        yield builder, link_cell(delta, offsets), rows


def place_record(session: EditSession, rec: Record) -> None:
    """File one link record, with its attributes, in the cell it belongs to."""
    level, delta, record, attrs = rec
    for builder, cell, rows in _buckets(session, level, delta, record):
        group = 0
        if cell[1] is None and delta == 0:
            where = builder.fragment_of(int(record[0][1]))
            group = where[0] if where is not None else 0
        for row in rows:
            builder.append_link_row(cell, group, row, attrs=attrs)


def drop_record(
    session: EditSession, level: int, record: list[tuple[ChunkCoords, int]],
) -> None:
    """Remove the intra-level edge between two rows, whichever way round."""
    for rec in (record, record[::-1]):
        for builder, cell, rows in _buckets(session, level, 0, rec):
            for row in rows:
                for g, group in enumerate(builder.link_groups[cell]):
                    if group.shape[1] != len(row):
                        continue
                    same = np.all(group == row, axis=1)
                    if same.any():
                        builder.keep_link_rows(cell, g, ~same)


# ---------------------------------------------------------------------
# Changing rows
# ---------------------------------------------------------------------

@contextmanager
def rows_changing(
    session: EditSession, level: int, chunks: set[ChunkCoords],
) -> Iterator[list[int]]:
    """Make row changes in ``chunks`` and re-point the links afterwards.

    Every chunk that gains, loses or reorders rows inside the block must be
    in ``chunks``.  Yields a list that holds, once the block has exited, the
    row ids of surviving vertices whose edge to a removed vertex was dropped.
    """
    order = sorted(chunks)
    builders = {}
    for cc in order:
        builders[cc] = session._builder(level, cc)
        builders[cc].require_tiled()
        _load_linked(session, level, cc)
    before = {cc: b.flat_ids() for cc, b in builders.items()}
    orphans: list[int] = []
    yield orphans

    after = {cc: b.flat_ids() for cc, b in builders.items()}
    if all(
        np.array_equal(before[cc], after[cc][:len(before[cc])]) for cc in order
    ):
        return  # rows were only appended: no index moved
    ids = np.concatenate([after[cc] for cc in order])
    code = np.concatenate(
        [np.full(len(after[cc]), i) for i, cc in enumerate(order)],
    )
    idx = np.concatenate([np.arange(len(after[cc])) for cc in order])
    sorter = np.argsort(ids)
    maps = {}
    for cc in order:
        old = before[cc]
        pos = np.minimum(np.searchsorted(ids, old, sorter=sorter), max(len(ids) - 1, 0))
        hit = (
            ids[sorter[pos]] == old if len(ids) else np.zeros(len(old), dtype=bool)
        )
        new_code = np.where(hit, code[sorter[pos]] if len(ids) else -1, -1)
        new_idx = np.where(hit, idx[sorter[pos]] if len(ids) else -1, -1)
        maps[cc] = (new_code, new_idx)
    orphans.extend(_remap_links(session, level, order, maps, after))


def _remap_links(
    session: EditSession, level: int, order: list[ChunkCoords],
    maps: dict, after: dict,
) -> list[int]:
    handles = set()
    for cc in order:
        handles |= session._link_index.get((level, cc), set())
    moved_records: list[Record] = []
    orphans: list[int] = []
    for src_level, src, cell in sorted(handles, key=repr):
        builder = session._builder(src_level, src)
        width = builder.link_policy[cell][0]
        ends = _cell_ends(session, builder, cell)
        attrs = builder.link_attrs.get(cell, {})
        for g, rows in enumerate(list(builder.link_groups[cell])):
            if not len(rows):
                continue
            perm = rows.shape[1] - width
            new = rows.copy()
            dropped = np.zeros(len(rows), dtype=bool)
            moved = np.zeros(len(rows), dtype=bool)
            target = np.full((len(rows), width), -1, dtype=np.int64)
            for k, (lv, c) in enumerate(ends):
                if lv != level or c not in maps:
                    continue
                new_code, new_idx = maps[c]
                v = rows[:, perm + k]
                inside = (v >= 0) & (v < len(new_idx))
                codes = new_code[v[inside]]
                new[inside, perm + k] = new_idx[v[inside]]
                target[inside, k] = codes
                dropped[inside] |= codes < 0
                moved[inside] |= (codes >= 0) & (codes != order.index(c))
            moved &= ~dropped

            def placement(r: int) -> list:
                return [
                    (order[target[r, k]] if target[r, k] >= 0 else ends[k][1],
                     int(new[r, perm + k]))
                    for k in range(width)
                ]

            for r in np.flatnonzero(moved).tolist():
                moved_records.append((
                    src_level, cell[0], _input_order(rows[r], placement(r), width),
                    {n: v[g][r:r + 1].copy() for n, v in attrs.items()},
                ))
            if cell[0] == 0 and src_level == level:
                # A child (first endpoint) that survives its dropped edge.
                for r in np.flatnonzero(dropped).tolist():
                    child = _input_order(rows[r], list(range(width)), width)[0]
                    t = target[r, child]
                    c = order[t] if t >= 0 else ends[child][1]
                    if t >= 0:
                        orphans.append(int(after[c][new[r, perm + child]]))
                    elif ends[child][1] not in maps:
                        orphans.append(int(
                            session._builder(level, c).flat_ids()[rows[r, perm + child]]
                        ))
            keep = ~(dropped | moved)
            if keep.all() and np.array_equal(new, rows):
                continue
            builder.link_groups[cell][g] = new
            builder.keep_link_rows(cell, g, keep)
    for rec in moved_records:
        place_record(session, rec)
    return orphans


def _convention(session: EditSession) -> str:
    return session._root_meta().links_convention or LINKS_EXPLICIT


def _children(session: EditSession, level: int, cc: ChunkCoords) -> set[int]:
    """Rows of this chunk that have a stored parent record."""
    _load_linked(session, level, cc)
    out: set[int] = set()
    for src_level, src, cell in session._link_index.get((level, cc), set()):
        if src_level != level or cell[0] != 0:
            continue
        builder = session._builder(src_level, src)
        width = builder.link_policy[cell][0]
        ends = _cell_ends(session, builder, cell)
        for rows in builder.link_groups[cell]:
            for row in rows:
                k = _input_order(row, list(range(width)), width)[0]
                if ends[k][1] == cc:
                    out.add(int(row[len(row) - width + k]))
    return out


def _materialise_implicit(
    session: EditSession, level: int, cc: ChunkCoords, f: int,
    skip: set[int] = frozenset(),
) -> None:
    """Store the implied ``parent = previous row`` edges of one fragment.

    Only for skeleton-style stores, before the fragment is cut: a stored
    record says the same as the implied edge and survives the cut.
    """
    if _convention(session) != LINKS_IMPLICIT_BRANCHES:
        return
    children = _children(session, level, cc)
    builder = session._builder(level, cc)
    start, n = builder.start_of(f), len(builder.vertex_groups[f])
    for j in range(1, n):
        row = start + j
        if row in children or int(builder.row_ids[f][j]) in skip:
            continue
        place_record(session, (level, 0, [(cc, row), (cc, row - 1)], {}))


def _split_at(
    session: EditSession, level: int, cc: ChunkCoords, f: int, j: int,
) -> None:
    """Move rows ``j:`` of fragment ``f`` into a new fragment."""
    owners = owners_of(session, level, cc, f)
    builder = session._builder(level, cc)
    with rows_changing(session, level, {cc}):
        rows, attrs, ids = builder.rows(f, slice(j, None))
        builder.set_fragment(f, *builder.rows(f, slice(None, j)))
        h = builder.append_fragment(rows, attrs=attrs, ids=ids, source_fragment=f)
    _replace_entry(session, level, (cc, f), [(cc, f), (cc, h)], owners)


def _root_orphans(session: EditSession, level: int, orphans: list[int]) -> None:
    """Make each orphaned vertex start a fragment, so none is implied a parent."""
    if _convention(session) != LINKS_IMPLICIT_BRANCHES:
        return
    pending = set(orphans)
    for row_id in orphans:
        for (lv, cc), builder in list(session._builders.items()):
            if lv != level:
                continue
            hit = [
                (f, int(j)) for f, ids in enumerate(builder.row_ids)
                for j in np.flatnonzero(ids == row_id)
            ]
            if hit and hit[0][1] > 0:
                f, j = hit[0]
                _materialise_implicit(session, level, cc, f, skip=pending)
                _split_at(session, level, cc, f, j)


# ---------------------------------------------------------------------
# Chains: polylines, streamlines and lines
# ---------------------------------------------------------------------

def _is_chain(session: EditSession) -> bool:
    return bool(_CHAIN_GEOMETRIES & set(session._root_meta().geometry_types or ()))


def _chain_pairs(session: EditSession, level: int, oids: Sequence[int]) -> set:
    """Consecutive vertices of each object that need a stored link record.

    Under implicit connectivity only a step between two chunks is stored;
    otherwise every step is.
    """
    every = _convention(session) != "implicit_sequential"
    pairs = set()
    for oid in oids:
        prev = None
        for cc, f in get_manifest(session, level, oid):
            ids = session._builder(level, cc).row_ids[f].tolist()
            if not ids:
                continue
            if every:
                pairs.update(zip(ids[:-1], ids[1:]))
            if prev is not None and (every or prev[1] != cc):
                pairs.add((prev[0], ids[0]))
            prev = (ids[-1], cc)
    return pairs


@contextmanager
def relinking(
    session: EditSession, level: int, oids: Sequence[int],
) -> Iterator[None]:
    """Keep the link records of chain objects equal to their vertex order."""
    if not oids or not _is_chain(session) or not _has_links(session, level):
        yield
        return
    chunks = {cc for oid in oids for cc, _f in get_manifest(session, level, oid)}
    for cc in chunks:
        _load_linked(session, level, cc)
    before = _chain_pairs(session, level, oids)
    yield
    for cc in {cc for oid in oids for cc, _f in get_manifest(session, level, oid)}:
        _load_linked(session, level, cc)
    after = _chain_pairs(session, level, oids)
    if before == after:
        return
    wanted = {i for pair in before ^ after for i in pair}
    where: dict[int, tuple[ChunkCoords, int]] = {}
    for (lv, cc), builder in session._builders.items():
        if lv != level:
            continue
        ids = builder.flat_ids()
        for row in np.flatnonzero(np.isin(ids, list(wanted))).tolist():
            where[int(ids[row])] = (cc, row)
    for a, b in sorted(before - after):
        if a in where and b in where:
            drop_record(session, level, [where[a], where[b]])
    for a, b in sorted(after - before):
        record = [where[a], where[b]]
        if record[0][0] == record[1][0]:
            record = record[::-1]  # [child, parent], as stored within a chunk
        drop_record(session, level, record)
        place_record(session, (level, 0, record, {}))


def _has_links(session: EditSession, level: int) -> bool:
    from zarr_vectors.core.arrays import link_family_policy

    if link_family_policy(_level_group(session, level), 0) is not None:
        return True
    return any(
        cell[0] == 0 for (lv, _cc_), b in session._builders.items()
        if lv == level for cell in b.link_groups
    ) or _convention(session) == "implicit_sequential"


# ---------------------------------------------------------------------
# Bins: point clouds without objects keep fragment k = bin k
# ---------------------------------------------------------------------

def bins_per_chunk(session: EditSession, level: int) -> tuple[int, ...] | None:
    """Bins per chunk per axis, or ``None`` where fragments are not bins."""
    if level in session._bins:
        return session._bins[level]
    from zarr_vectors.core.metadata import get_level_chunk_shape
    from zarr_vectors.core.store import read_level_metadata

    meta = session._root_meta()
    out = None
    if (
        set(meta.geometry_types or ()) == {"point_cloud"}
        and OBJECT_INDEX not in _level_group(session, level)
    ):
        level_meta = read_level_metadata(session.root, level)
        chunk = get_level_chunk_shape(meta, level_meta)
        bins = level_meta.bin_shape or (meta.effective_bin_shape if level == 0 else chunk)
        out = tuple(max(1, int(round(c / b))) for c, b in zip(chunk, bins))
    session._bins[level] = out
    return out


def _bin_of(
    session: EditSession, level: int, cc: ChunkCoords, pos: npt.NDArray,
) -> int | None:
    """The fragment a position belongs to on a binned level, else ``None``."""
    per = bins_per_chunk(session, level)
    if per is None:
        return None
    builder = session._builder(level, cc)
    if len(builder.vertex_groups) > int(np.prod(per)):
        return None
    chunk = session._chunk_shape(level)
    local = 0
    for p, c, s, w in zip(pos, cc[-len(per):], chunk, per):
        local = local * w + int(np.clip(np.floor(p / (s / w)) - c * w, 0, w - 1))
    return local


def _ensure_bins(session: EditSession, level: int, cc: ChunkCoords) -> None:
    builder = session._builder(level, cc)
    empty = np.empty((0, builder.vertex_ndim), builder.vertex_dtype)
    while len(builder.vertex_groups) < int(np.prod(bins_per_chunk(session, level))):
        builder.append_fragment(empty)


# ---------------------------------------------------------------------
# Single-vertex operations, in place
# ---------------------------------------------------------------------

def move_row(
    session: EditSession, level: int, cc: ChunkCoords, f: int, i: int,
    pos: npt.NDArray, attrs: dict[str, npt.ArrayLike] | None,
) -> None:
    """Give row ``i`` of fragment ``f`` a new position, in place."""
    builder = session._builder(level, cc)
    builder._check_row(f, i)
    dest = session._chunk_of(level, pos, like=cc)
    g = _bin_of(session, level, dest, pos)
    if dest == cc and (g is None or g == f):
        builder.overwrite_vertex_row(f, i, pos, new_attrs=attrs)
        return
    builder.require_tiled()
    target = session._builder(level, dest)

    def moved_row():
        rows, values, ids = builder.rows(f, [i])
        rows[0] = pos
        for name, value in (attrs or {}).items():
            values[name] = builder.attribute_rows(name, value, 1)
        return rows, values, ids

    if g is not None:
        with rows_changing(session, level, {cc, dest}):
            row = moved_row()
            builder.drop_fragment_row(f, i)
            _ensure_bins(session, level, dest)
            target.insert_rows(g, len(target.vertex_groups[g]), *row)
        return

    owners = owners_of(session, level, cc, f)
    with relinking(session, level, owners):
        _materialise_implicit(session, level, cc, f)
        with rows_changing(session, level, {cc, dest}):
            rows, values, ids = moved_row()
            head = builder.rows(f, slice(None, i))
            tail = builder.rows(f, slice(i + 1, None))
            new = target.append_fragment(rows, attrs=values, ids=ids)
            for name, column in builder.fragment_attrs.items():
                if name in target.fragment_attrs:
                    target.fragment_attrs[name][new] = column[f]
            entries = [(dest, new)]
            if i == 0:
                builder.set_fragment(f, *tail)
                if len(tail[2]):
                    entries.append((cc, f))
            else:
                builder.set_fragment(f, *head)
                entries.insert(0, (cc, f))
                if len(tail[2]):
                    h = builder.append_fragment(
                        tail[0], attrs=tail[1], ids=tail[2], source_fragment=f,
                    )
                    entries.append((cc, h))
        _replace_entry(session, level, (cc, f), entries, owners)


def remove_row(
    session: EditSession, level: int, cc: ChunkCoords, f: int, i: int,
) -> None:
    """Delete row ``i`` of fragment ``f``, in place."""
    builder = session._builder(level, cc)
    builder.require_tiled()
    builder._check_row(f, i)
    owners = (
        [] if bins_per_chunk(session, level) is not None
        else owners_of(session, level, cc, f)
    )
    with relinking(session, level, owners):
        _materialise_implicit(session, level, cc, f)
        with rows_changing(session, level, {cc}) as orphans:
            builder.drop_fragment_row(f, i)
        if not len(builder.vertex_groups[f]):
            _replace_entry(session, level, (cc, f), [], owners)
        _root_orphans(session, level, orphans)


def add_row(
    session: EditSession, level: int, pos: npt.NDArray,
    attrs: dict[str, npt.ArrayLike] | None,
    object_id: int | None, position: int | None,
) -> tuple[ChunkCoords, int, int]:
    """Add one vertex; returns ``(chunk, fragment, local)``."""
    cc = session._chunk_of(level, pos)
    builder = session._builder(level, cc)
    builder.require_tiled()
    values = {
        k: builder.attribute_rows(k, v, 1) for k, v in (attrs or {}).items()
    }
    g = _bin_of(session, level, cc, pos)
    if g is not None:
        if object_id is not None:
            raise EditError(f"level {level} holds no objects")
        with rows_changing(session, level, {cc}):
            _ensure_bins(session, level, cc)
            local = len(builder.vertex_groups[g])
            rows = np.asarray(pos, builder.vertex_dtype)[np.newaxis, :]
            full = {
                name: values[name] if name in values else builder._fill(
                    1, builder.attr_dtype[name], builder.attr_ncols[name],
                )
                for name in builder.attr_groups
            }
            builder.insert_rows(g, local, rows, full, builder._ids(1))
        return cc, g, local

    if object_id is None:
        if position is not None:
            raise EditError(
                "add_vertex(manifest_position=...) requires object_id= "
                "to identify which manifest to splice into."
            )
        return cc, builder.append_fragment(pos[np.newaxis, :], attrs=values), 0

    manifest = get_manifest(session, level, object_id)
    at = len(manifest) if position is None else position
    if not 0 <= at <= len(manifest):
        raise EditError(
            f"add_vertex(manifest_position={position}): out of range "
            f"[0, {len(manifest)}] for object {object_id}"
        )
    with relinking(session, level, [object_id]):
        new = builder.append_fragment(pos[np.newaxis, :], attrs=values)
        manifest.insert(at, (cc, new))
        set_manifest(session, level, object_id, manifest)
    return cc, new, 0


# ---------------------------------------------------------------------
# Copies and whole objects
# ---------------------------------------------------------------------

def copy_fragments(
    session: EditSession, level: int, entries: Sequence[Entry],
    twins: dict[int, int] | None = None,
) -> dict[Entry, Entry]:
    """Append copies of fragments, with the links among the copied rows.

    ``twins``, if given, receives ``{row id: row id of its copy}``.
    """
    wanted = list(dict.fromkeys(entries))
    chunks = sorted({cc for cc, _f in wanted})
    for cc in chunks:
        session._builder(level, cc).require_tiled()
        _load_linked(session, level, cc)
    handles = set()
    for cc in chunks:
        handles |= session._link_index.get((level, cc), set())

    out: dict[Entry, Entry] = {}
    twin: dict[int, tuple[ChunkCoords, int]] = {}  # old row id -> new address
    old_ids = {cc: session._builder(level, cc).flat_ids() for cc in chunks}
    for cc, f in wanted:
        builder = session._builder(level, cc)
        builder._check_fragment(f)
        rows, attrs, ids = builder.rows(f, slice(None))
        new = builder.append_fragment(rows, attrs=attrs, source_fragment=f)
        out[(cc, f)] = (cc, new)
        start = builder.start_of(new)
        for j, old in enumerate(ids.tolist()):
            twin[old] = (cc, start + j)
        if twins is not None:
            twins.update(zip(ids.tolist(), builder.row_ids[new].tolist()))

    records: list[Record] = []
    for src_level, src, cell in sorted(handles, key=repr):
        if src_level != level or cell[0] != 0:
            continue
        builder = session._builder(src_level, src)
        width = builder.link_policy[cell][0]
        ends = _cell_ends(session, builder, cell)
        if any(c not in old_ids for _lv, c in ends):
            continue
        for g, rows in enumerate(builder.link_groups[cell]):
            for r, row in enumerate(rows):
                perm = len(row) - width
                new_ends = []
                for k, (_lv, c) in enumerate(ends):
                    v = int(row[perm + k])
                    if v >= len(old_ids[c]) or int(old_ids[c][v]) not in twin:
                        break
                    new_ends.append(twin[int(old_ids[c][v])])
                else:
                    records.append((
                        level, 0, _input_order(row, new_ends, width),
                        {n: v[g][r:r + 1].copy()
                         for n, v in builder.link_attrs.get(cell, {}).items()},
                    ))
    for rec in records:
        place_record(session, rec)
    return out


def clone_object(session: EditSession, level: int, oid: int) -> int:
    """Copy an object to a new id; the original is not touched."""
    if (level, oid) in session._clones:
        return session._clones[(level, oid)]
    manifest = get_manifest(session, level, oid)
    copies = copy_fragments(
        session, level, manifest, session._twins.setdefault((level, int(oid)), {}),
    )
    new = session._allocate_atomic_oid(level)
    set_manifest(session, level, new, [copies[e] for e in manifest])
    session._fresh.add((level, new))
    session._clones[(level, oid)] = new
    session._clone_source[(level, new)] = session._clone_source.get((level, oid), oid)
    session._replaced.setdefault(level, {})[int(oid)] = new
    session._report.oid_remap[int(oid)] = int(new)
    return new


def rows_to_edit(
    session: EditSession, level: int, cc: ChunkCoords, f: int, i: int, *,
    atomic: bool, propagate: PropagateTo,
) -> list[tuple[ChunkCoords, int, int]]:
    """The ``(chunk, fragment, local)`` rows an edit of this row changes.

    Copy-on-write copies each targeted object first and returns the row in
    the copy.  In place, a fragment shared with objects that ``propagate``
    leaves out is copied for the targeted ones.
    """
    if bins_per_chunk(session, level) is not None:
        return [(cc, f, i)]
    owners = owners_of(session, level, cc, f)
    if not owners:
        return [(cc, f, i)]
    chosen = session._select_targets(owners, propagate)
    if atomic:
        row_id = int(session._builder(level, cc).row_ids[f][i])
        out = []
        for oid in chosen:
            if (level, oid) in session._fresh:
                out.append((cc, f, i))
                continue
            new = clone_object(session, level, oid)
            out.append(_locate(session, level, new, session._twins[(level, oid)][row_id]))
        return list(dict.fromkeys(out))
    if len(chosen) == len(owners):
        return [(cc, f, i)]
    if not chosen:
        return []
    twin = copy_fragments(session, level, [(cc, f)])[(cc, f)]
    _replace_entry(session, level, (cc, f), [twin], chosen)
    return [(*twin, i)]


def _locate(
    session: EditSession, level: int, oid: int, row_id: int,
) -> tuple[ChunkCoords, int, int]:
    """Where the row ``row_id`` of object ``oid`` is now."""
    for cc, f in get_manifest(session, level, oid):
        hit = np.flatnonzero(session._builder(level, cc).row_ids[f] == row_id)
        if hit.size:
            return cc, f, int(hit[0])
    raise EditError(
        f"that vertex is no longer part of object {oid}, the copy this "
        f"session is editing"
    )


def clear_fragments(
    session: EditSession, level: int, entries: Sequence[Entry],
) -> None:
    """Delete every row of each fragment, leaving empty slots."""
    if not entries:
        return
    chunks = {cc for cc, _f in entries}
    with rows_changing(session, level, chunks) as orphans:
        for cc, f in entries:
            builder = session._builder(level, cc)
            builder.require_tiled()
            builder._check_fragment(f)
            builder.set_fragment(f, *builder.rows(f, slice(0, 0)))
    _root_orphans(session, level, orphans)


def remove_object(session: EditSession, level: int, oid: int) -> None:
    """Delete an object: its manifest, and the rows only it referenced."""
    manifest = get_manifest(session, level, oid)
    sole = [
        e for e in dict.fromkeys(manifest)
        if owners_of(session, level, *e) in ([], [oid])
    ]
    set_manifest(session, level, oid, [])
    # All at once: a row is never re-rooted only to be deleted next.
    clear_fragments(session, level, sole)
    session._removed.setdefault(level, set()).add(int(oid))
