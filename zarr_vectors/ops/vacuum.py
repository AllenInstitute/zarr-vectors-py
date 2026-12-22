"""Post-edit cleanup passes.

Atomic edits accumulate dead weight:

- **Sparse OIDs**: every atomic edit appends a new OID; old ones are
  left as empty manifests scattered between live entries.
- **Empty fragments**: ``remove_fragment(atomic=True)`` empties a
  fragment's row list but keeps the index slot.
- **Parallel rows** after chunk-cross + keep-source: the same logical
  vertex exists in both the source and target chunk for different OID
  populations.

``vacuum(root, ...)`` reclaims this dead weight.  This iteration
implements **OID compaction only**; the other two passes are stubbed
out so the public API stays stable for when they land later.

OID compaction drops the ids that hold geometry at no level, and applies
**one** decision to the whole store: the object index, the object
attributes, the group memberships and the ``object_id`` fragment attribute
of every level are rewritten together, so an id means the same object
everywhere.  A level that holds only some of the objects keeps empty rows
for the rest.  A store with no id that is empty at every level is left
untouched.

Ids numbered ``0..n-1`` are renumbered densely in their original order.
Ids kept in an object-id table (arbitrary, such as segment ids) keep their
values; only the dead rows go.  It refuses a coarser level that does not
keep its parent's ids, which one rewrite cannot cover.

The new contents are first saved inside the store and marked complete,
then written over the old.  If the process dies in between, run
``vacuum`` again: it finishes the recorded rewrite.  Until it has, do not
read or edit the store.

Returns a :class:`VacuumReport`.  External consumers that hold OIDs
must compose them through ``oid_remap`` to stay valid.
"""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import numpy as np

from zarr_vectors.constants import (
    FRAGMENT_ATTRIBUTES,
    GROUPS,
    OBJECT_ATTRIBUTES,
    OBJECT_INDEX,
)
from zarr_vectors.core.arrays import FRAGMENT_OWNER_ATTR
from zarr_vectors.core.metadata import VACUUM_PENDING_KEY
from zarr_vectors.core.store import update_level_metadata
from zarr_vectors.exceptions import DamagedDataError, EditError
from zarr_vectors.ops.change_set import VacuumReport

if TYPE_CHECKING:
    from zarr.storage import StoreLike

    from zarr_vectors.core.group import Group

_JOURNAL = "_vacuum/journal"


def vacuum(
    root: StoreLike | Group,
    *,
    compact_oids: bool = True,
    drop_empty_fragments: bool = False,
    dedup_parallel_rows: bool = False,
    dry_run: bool = False,
    message: str = "vacuum",
) -> VacuumReport:
    """Reclaim dead weight in a ZV store, given as a path or an open group.

    See module docstring for the per-pass contract.  This iteration
    only implements ``compact_oids``; the other two raise
    :class:`NotImplementedError` so callers can pin the kwarg shape
    against the future API.
    """
    if dedup_parallel_rows:
        raise NotImplementedError(
            "vacuum(dedup_parallel_rows=True): parallel-row dedup is "
            "deferred to a future iteration; please run vacuum() with "
            "dedup_parallel_rows=False (the default) for now."
        )

    report = VacuumReport()
    if not compact_oids:
        return report

    from zarr_vectors.core.store import commit, open_store
    from zarr_vectors.octree_chunks.guard import refuse_octree_levels

    root = open_store(root, mode="r+")

    # Every level is rewritten below; refuse before the first one is.
    refuse_octree_levels(root, None, "vacuum")

    if root.attrs.to_dict().get(VACUUM_PENDING_KEY):
        if dry_run:
            raise EditError(
                "an interrupted vacuum is waiting to be finished; run "
                "vacuum() without dry_run"
            )
        report.oid_remap.update(_apply(root))
        commit(root, message)
        return report

    if drop_empty_fragments:
        _report_unreferenced_fragments(root, report, dry_run=dry_run)

    plan = _plan(root)
    report.oid_remap.update(plan.remap)
    if dry_run or not plan.arrays:
        return report

    _record(root, plan)
    _apply(root)
    commit(root, message)
    return report


class _Plan:
    """The final content of everything a compaction rewrites."""

    def __init__(self) -> None:
        self.remap: dict[int, int] = {}
        self.arrays: dict[str, np.ndarray] = {}
        self.facts: dict = {"levels": {}}


def _plan(root: Group) -> _Plan:
    from zarr_vectors.core.arrays import (
        object_ids_for_rows,
        object_row_count,
        read_all_groupings,
        read_all_object_manifests_csr,
        read_chunk_fragment_attributes,
    )
    from zarr_vectors.core.store import (
        get_resolution_level,
        list_resolution_levels,
        read_level_metadata,
    )

    plan = _Plan()
    levels = list_resolution_levels(root)
    tables = {}  # level -> (manifests, id of each row)
    held: set[int] = set()
    keep_ids = False
    for level in levels:
        group = get_resolution_level(root, level)
        if OBJECT_INDEX not in group or not object_row_count(group):
            continue
        csr = read_all_object_manifests_csr(group)
        ids = np.asarray(
            object_ids_for_rows(group, range(len(csr.offsets) - 1)), np.int64,
        )
        keep_ids |= not np.array_equal(ids, np.arange(len(ids)))
        tables[level] = (csr, ids)
        held.update(ids[np.diff(csr.offsets) > 0].tolist())

    live = np.array(sorted(held), dtype=np.int64)
    new_ids = live if keep_ids else np.arange(len(live), dtype=np.int64)
    plan.remap = dict(zip(live.tolist(), new_ids.tolist()))
    if all(np.isin(ids, live).all() for _csr, ids in tables.values()):
        return plan  # no dead row anywhere

    for level in tables:
        if level != levels[0] and not read_level_metadata(root, level).preserves_object_ids:
            raise EditError(
                f"vacuum: level {level} does not keep object ids, so one "
                f"rewrite cannot cover it; remove the coarser levels, "
                f"vacuum, and rebuild them"
            )

    def renamed(old: np.ndarray) -> np.ndarray:
        """New id of each old one, ``-1`` for the dropped."""
        if not len(live):
            return np.full(len(old), -1, np.int64)
        at = np.minimum(np.searchsorted(live, old), len(live) - 1)
        return np.where(live[at] == old, new_ids[at], -1)

    for level, (csr, ids) in tables.items():
        group = get_resolution_level(root, level)
        offsets = np.asarray(csr.offsets, np.int64)
        row_of = dict(zip(ids.tolist(), range(len(ids))))
        rows = np.array([row_of.get(i, -1) for i in live.tolist()], np.int64)
        present = rows >= 0
        counts = np.zeros(len(live), np.int64)
        counts[present] = np.diff(offsets)[rows[present]]
        new_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        blocks = (
            np.repeat(offsets[:-1][rows[present]] - new_offsets[:-1][present],
                      counts[present])
            + np.arange(new_offsets[-1])
        )
        facts: dict = {
            "sid_ndim": int(group.read_array_meta(OBJECT_INDEX)["sid_ndim"]),
            "attributes": [], "owners": [], "groups": None,
        }
        plan.arrays[f"{level}/ids"] = new_ids
        plan.arrays[f"{level}/offsets"] = new_offsets
        plan.arrays[f"{level}/coords"] = np.asarray(csr.chunk_coords, np.int64)[blocks]
        plan.arrays[f"{level}/frags"] = np.asarray(csr.fragment_idx, np.int64)[blocks]

        if OBJECT_ATTRIBUTES in group:
            for name in group[OBJECT_ATTRIBUTES].children():
                node = group.zarr_group[f"{OBJECT_ATTRIBUTES}/{name}"]
                values = np.asarray(node[:])
                if len(values) > len(ids):
                    raise EditError(
                        f"vacuum: object_attributes/{name} at level {level} "
                        f"has more rows than there are objects"
                    )
                out = np.full(
                    (len(live), *values.shape[1:]), node.fill_value, values.dtype,
                )
                have = present & (rows < len(values))
                out[have] = values[rows[have]]
                plan.arrays[f"{level}/attribute/{name}"] = out
                facts["attributes"].append(name)

        if GROUPS in group:
            facts["groups"] = [
                [m for m in renamed(np.asarray(members, np.int64)).tolist() if m >= 0]
                for members in read_all_groupings(group)
            ]

        owner = f"{FRAGMENT_ATTRIBUTES}/{FRAGMENT_OWNER_ATTR}"
        if group.array_exists(owner):
            for key in group.list_chunks(owner):
                cc = tuple(int(c) for c in key.split("."))
                column = np.asarray(read_chunk_fragment_attributes(
                    group, FRAGMENT_OWNER_ATTR, cc,
                )).copy()
                owned = (column >= 0) & (column != np.iinfo(column.dtype).max)
                values = renamed(column[owned].astype(np.int64))
                none = -1 if column.dtype.kind == "i" else np.iinfo(column.dtype).max
                column[owned] = np.where(values < 0, none, values)
                plan.arrays[f"{level}/owner/{key}"] = column
                facts["owners"].append(key)
        plan.facts["levels"][str(level)] = facts

    plan.facts["remap"] = [[old, new] for old, new in plan.remap.items()]
    return plan


def _record(root: Group, plan: _Plan) -> None:
    """Save the plan in the store, then mark it complete."""
    buffer = io.BytesIO()
    np.savez(buffer, facts=np.array(json.dumps(plan.facts)), **plan.arrays)
    root.write_array(
        _JOURNAL, np.frombuffer(buffer.getvalue(), dtype=np.uint8), attributes={},
    )
    root.attrs.update({VACUUM_PENDING_KEY: True})


def _apply(root: Group) -> dict[int, int]:
    """Write the recorded plan over the store.  Safe to repeat."""
    from zarr_vectors.core.arrays import (
        write_chunk_fragment_attributes,
        write_groupings,
        write_object_attributes,
        write_object_index_csr,
    )
    from zarr_vectors.core.store import get_resolution_level, read_level_metadata

    with np.load(io.BytesIO(root.read_array(_JOURNAL).tobytes())) as saved:
        facts = json.loads(str(saved["facts"]))
        n_live = len(facts["remap"])
        for key, level_facts in facts["levels"].items():
            level = int(key)
            group = get_resolution_level(root, level)
            for name in level_facts["attributes"]:
                values = saved[f"{level}/attribute/{name}"]
                fill = group.zarr_group[f"{OBJECT_ATTRIBUTES}/{name}"].fill_value
                write_object_attributes(group, name, values, fill_value=fill)
                group = get_resolution_level(root, level)
            write_object_index_csr(
                group, saved[f"{level}/ids"],
                saved[f"{level}/offsets"], saved[f"{level}/coords"],
                saved[f"{level}/frags"], level_facts["sid_ndim"],
            )
            if level_facts["groups"] is not None:
                write_groupings(group, dict(enumerate(level_facts["groups"])))
            for chunk in level_facts["owners"]:
                column = saved[f"{level}/owner/{chunk}"]
                write_chunk_fragment_attributes(
                    group, FRAGMENT_OWNER_ATTR,
                    tuple(int(c) for c in chunk.split(".")), column,
                    dtype=column.dtype,
                )
            if read_level_metadata(root, level).inherited_num_objects is not None:
                update_level_metadata(group, inherited_num_objects=n_live)
    root.attrs.update({VACUUM_PENDING_KEY: False})
    root.delete_subtree(_JOURNAL.split("/")[0])
    return {old: new for old, new in facts["remap"]}


# Silence unused-import warnings for type-only re-exports.
_ = EditError
__all__ = ["vacuum", "VacuumReport"]


def _report_unreferenced_fragments(
    root: Group,
    report: VacuumReport,
    *,
    dry_run: bool,
) -> None:
    """Record fragments no object references, per level and chunk.

    This pass was `NotImplementedError` for want of a reverse index: the
    question "does anything reference this fragment" could only be
    answered by decoding every manifest in the level. The
    ``fragment_attributes/object_id`` column answers it directly, so the
    pass builds the same inversion once and reports what it finds.

    It reports rather than rewrites. Removing a fragment renumbers every
    later fragment in its chunk, which invalidates every manifest entry
    and every chunk-local link index pointing past it -- a rewrite of
    the level, not a deletion. Naming the dead weight is the useful and
    safe half; reclaiming it belongs with the rechunk path that already
    rewrites levels wholesale.
    """
    from zarr_vectors.core.arrays import (
        FRAGMENT_OWNER_NONE,
        build_fragment_owner_column,
    )
    from zarr_vectors.core.store import get_resolution_level, list_resolution_levels

    for level in list_resolution_levels(root):
        level_group = get_resolution_level(root, level)
        try:
            owners = build_fragment_owner_column(level_group)
        except DamagedDataError:
            raise
        except Exception:
            continue
        for cc, column in sorted(owners.items()):
            dead = np.flatnonzero(np.asarray(column) == FRAGMENT_OWNER_NONE)
            if dead.size:
                report.dropped_fragments_per_chunk[(level, cc)] = [
                    int(i) for i in dead
                ]
