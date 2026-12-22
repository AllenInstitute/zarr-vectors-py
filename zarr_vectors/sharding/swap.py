"""Replace per-level arrays through staged copies, so no run can lose data.

:func:`replace_arrays` builds the new arrays under ``<level>/__set_octree``,
stamps that copy complete, records the arrays being swapped in the level's
``zarr_vectors.swapping`` attribute, puts the copies in place and removes the
record.  Wherever a run stops, either the old arrays are untouched or a
complete copy of each new one is in the store; :func:`finish_interrupted`
discards an incomplete copy and finishes a complete one.  While the record is
there :func:`~zarr_vectors.core.store.get_resolution_level` refuses the
level, so no reader sees half of the arrays switched.

A local store swaps by renaming directories.  Any other store (object
stores, Icechunk) has no rename: each old array is deleted and its copy
written back, the array's ``zarr.json`` first.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.storage import LocalStore

from zarr_vectors.constants import RESOLUTION_PREFIX
from zarr_vectors.core.store import SWAPPING_KEY, list_resolution_levels
from zarr_vectors.exceptions import StoreError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.core.group import Group

SCRATCH = "__set_octree"
"""The group, under a level, that replacement arrays are built in:
``<level>/__set_octree/<array path>``.  Absent except during a replacement,
or after one was interrupted.  Nothing under it is a per-chunk array by
:func:`zarr_vectors.core.arrays._is_per_chunk_array`."""

_STATE = "set_octree"
"""The scratch group's attribute: ``{"arrays": [...], "complete": bool,
"swapped": bool, "after": {...} | None}``."""

_REPLACED = "__replaced"   # where a local swap puts the array it replaces


def raw_level(root: Group, level: int) -> Group:
    """The level group, even part way through a swap."""
    return root[f"{RESOLUTION_PREFIX}{level}"]


def finish_all(root: Group) -> None:
    """:func:`finish_interrupted` for every level of the store."""
    for level in list_resolution_levels(root):
        finish_interrupted(raw_level(root, level), root)


def replace_arrays(
    level: Group,
    names: Sequence[str],
    build: Callable[[str], None],
    *,
    root: Group | None = None,
    after: dict[str, Any] | None = None,
) -> None:
    """Replace ``level``'s arrays ``names`` together.

    ``build(prefix)`` creates each replacement at ``<prefix>/<name>`` under the
    level, reading the originals, which stay untouched until every copy is
    complete.  ``after`` is extra metadata to apply with the swap (see
    :func:`_apply_after`; needs ``root``).  Call :func:`finish_interrupted`
    first; nothing else may write the level meanwhile.
    """
    state = {"arrays": list(names), "complete": False, "swapped": False, "after": after}
    # Never created over an existing scratch group: one there now is another run's.
    scratch = level.zarr_group.create_group(SCRATCH, attributes={_STATE: state})
    build(SCRATCH)
    state["complete"] = True
    scratch.update_attributes({_STATE: state})
    _swap(level, scratch, state, root)


def finish_interrupted(level: Group, root: Group | None = None) -> None:
    """Swap in a copy stamped complete (whatever state the swap reached), else
    drop it (the originals are intact until that stamp)."""
    zg = level.zarr_group
    try:
        scratch = zg[SCRATCH]
        if not isinstance(scratch, zarr.Group):
            raise KeyError(SCRATCH)
    except (KeyError, FileNotFoundError):
        scratch = None
    state = dict(scratch.attrs.get(_STATE) or {}) if scratch is not None else {}
    if state.get("array"):   # the single-array form of earlier scratch groups
        state["arrays"] = [state["array"]]
    if state.get("complete") and state.get("arrays"):
        _swap(level, scratch, state, root)
    else:
        _drop_scratch(level)


def _swap(level: Group, scratch: Any, state: dict[str, Any], root: Group | None) -> None:
    zg = level.zarr_group
    store = zg.store
    names = state["arrays"]
    after = state.get("after")
    if after and root is None:
        raise StoreError(
            f"{zg.path!r} has an interrupted rebin_level; run rebin_level or "
            f"shard_store again to finish it"
        )
    for name in names:
        level._invalidate_node(name)
    level._invalidate_node(SCRATCH)
    if not state.get("swapped"):
        staged = [n for n in names
                  if _exists(store, _join(zg.path, SCRATCH, n, "zarr.json"))]
        for name in set(names) - set(staged):
            # Only a local swap gets here, after its rename: the copy IS the
            # array.  If the array is missing too, refuse rather than report success.
            if not _exists(store, _join(zg.path, name, "zarr.json")):
                raise StoreError(
                    f"{_join(zg.path, name)!r} and its staged copy under "
                    f"{_join(zg.path, SCRATCH)!r} are both missing; the store "
                    f"needs restoring from a backup"
                )
        _record(level, names)
        if isinstance(store, LocalStore):
            for name in staged:
                _rename_in(Path(store.root), zg.path, name)
        else:
            for name in staged:
                _copy_in(store, _join(zg.path, SCRATCH, name), _join(zg.path, name))
            scratch.update_attributes({_STATE: {**state, "swapped": True}})
    if after:
        _apply_after(root, after)
    _record(level, None)
    _drop_scratch(level)


def _rename_in(base: Path, level_path: str, name: str) -> None:
    src = base / _join(level_path, SCRATCH, name)
    target = base / _join(level_path, name)
    if target.exists():
        aside = base / _join(level_path, SCRATCH, _REPLACED, name)
        shutil.rmtree(aside, ignore_errors=True)  # an earlier, interrupted swap's
        aside.parent.mkdir(parents=True, exist_ok=True)
        os.replace(target, aside)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, target)


def _copy_in(store: Any, src: str, dst: str) -> None:
    async def _copy() -> None:
        proto = default_buffer_prototype()
        await store.delete_dir(dst)
        keys = [k async for k in store.list_prefix(f"{src}/")]
        # zarr.json first: Icechunk takes chunk keys only under an existing array.
        keys.sort(key=lambda k: k != f"{src}/zarr.json")
        for key in keys:
            value = await store.get(key, prototype=proto)
            if value is not None:
                await store.set(f"{dst}/{key[len(src) + 1:]}", value)

    sync(_copy())


def _record(level: Group, names: Sequence[str] | None) -> None:
    """Write (``None``: remove) the level's record of the arrays being swapped."""
    zg = level.zarr_group
    # A fresh handle: the metadata applied with a swap rewrites these attributes.
    fresh = zarr.open_group(zg.store, path=zg.path, mode="r+", zarr_format=3)
    block = dict(fresh.attrs.get("zarr_vectors") or {})
    if names is None:
        if block.pop(SWAPPING_KEY, None) is None:
            return
    else:
        block.setdefault("kind", "level")
        block[SWAPPING_KEY] = list(names)
    fresh.update_attributes({"zarr_vectors": block})


def _apply_after(root: Group, after: dict[str, Any]) -> None:
    """Apply the metadata that goes with a swap; safe to repeat."""
    from zarr_vectors.rechunk.rebin import apply_bin_shape

    rebin = after["rebin"]
    apply_bin_shape(root, int(rebin["level"]), tuple(rebin["bin_shape"]))


def _drop_scratch(level: Group) -> None:
    zg = level.zarr_group
    level._invalidate_node(SCRATCH)
    sync(zg.store.delete_dir(_join(zg.path, SCRATCH)))


def _join(*parts: str) -> str:
    return "/".join(p.strip("/") for p in parts if p and p.strip("/"))


def _exists(store: Any, key: str) -> bool:
    return bool(sync(store.exists(key)))
