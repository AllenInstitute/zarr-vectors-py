"""In-place migrations of older stores.

:func:`migrate_metadata_0_10` (0.9.x to 0.10.0) moves metadata and touches no
cell.  :func:`migrate_0_11` (0.10.x to 0.11.0) joins the arrays under each
``links/<delta>`` into one and shortens long presence lists; the bytes of the
link records themselves do not change, and no other array's cells are touched.

Both rewrite the root last.  A migration interrupted part-way therefore leaves
a store of the old version, and running it again finishes it: every step skips
what is already in the new layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import zarr

from zarr_vectors.constants import FORMAT_VERSION, LINK_ATTRIBUTES, LINKS
from zarr_vectors.core import convention as zvc
from zarr_vectors.core._consolidated import open_write_group
from zarr_vectors.core._zarr_compat import quiet_unstable_dtype

__all__ = ["migrate_0_11", "migrate_metadata_0_10"]

_LEGACY_LEVEL_KEY = "zarr_vectors_level"
_LEGACY_PRESENCE_KEY = "zarr_vectors_presence"


def migrate_metadata_0_10(
    store: str | Path | zarr.Group,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Rewrite a 0.9.x store's metadata in the 0.10.0 layout, in place.

    Args:
        store: Path or URL of the store, or its open root group.
        dry_run: Count what would change without writing anything.

    The result is a 0.10.0 store; :func:`migrate_0_11` takes it further, and
    runs this first when given a 0.9.x store.

    Returns:
        Counts of the nodes rewritten, by role: ``root``, ``levels``,
        ``arrays`` and ``other``.  All zero for a store already at 0.10.0.

    Raises:
        ValueError: If ``store`` is not a Zarr Vectors store.
    """
    if isinstance(store, zarr.Group):
        root = store
    elif dry_run:
        root = zarr.open_group(str(store), mode="r", zarr_format=3)
    else:
        root = open_write_group(str(store), zarr_format=3)
    root_attrs = dict(root.attrs)
    zv = root_attrs.get(zvc.ZV_KEY)
    if not isinstance(zv, dict):
        raise ValueError(f"{store!r} is not a Zarr Vectors store (no root 'zarr_vectors')")
    counts = {"root": 0, "levels": 0, "arrays": 0, "other": 0}
    if zv.get("kind") == "root":
        return counts

    # Coarse levels whose bins live only in the old NGFF entry (stores
    # older than the per-level bin fields) get them copied into their own
    # block first; the new multiscales layout carries no bin geometry.
    ngff_bins = _ngff_bins(root_attrs)

    for path, node in root.members(max_depth=None):
        attrs = dict(node.attrs)
        new, role = _migrate_node(path, attrs, ngff_bins)
        if new is None:
            continue
        counts[role] += 1
        if not dry_run:
            with quiet_unstable_dtype():
                node.attrs.put(new)

    new_root = _migrate_root(root_attrs)
    counts["root"] = 1
    if not dry_run:
        root.attrs.put(new_root)
    return counts


def _migrate_node(
    path: str, attrs: dict[str, Any], ngff_bins: dict[str, dict[str, list[float]]],
) -> tuple[dict[str, Any] | None, str]:
    if _LEGACY_LEVEL_KEY in attrs:
        return _migrate_level(path, attrs, ngff_bins.get(path)), "levels"
    if "zv_array" in attrs or "zvf_array" in attrs:
        flat = dict(attrs)
        if "zvf_array" in flat and "zv_array" not in flat:
            flat["zv_array"] = flat["zvf_array"]
        return zvc.wrap_array_meta(flat), "arrays"
    if "parametric_types" in attrs:
        out = {k: v for k, v in attrs.items() if k != "parametric_types"}
        out[zvc.ZV_KEY] = {"kind": "parametric", "parametric_types": attrs["parametric_types"]}
        return zvc.with_registration(out), "other"
    return None, "other"


def _migrate_level(
    path: str, attrs: dict[str, Any], bins: dict[str, list[float]] | None,
) -> dict[str, Any]:
    out = dict(attrs)
    block = dict(out.pop(_LEGACY_LEVEL_KEY) or {})
    presence = out.pop(_LEGACY_PRESENCE_KEY, None)
    if presence is not None:
        block["presence"] = presence
    if bins and not (block.get("bin_shape") or block.get("bin_ratio")):
        block.update(bins)
    out[zvc.ZV_KEY] = {"kind": "level", **block}
    return zvc.with_registration(out)


def _ngff_bins(root_attrs: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    """``{level path: {bin_ratio, bin_shape}}`` for coarse levels whose NGFF
    entry differs from level 0's (the pre-per-level-bins encoding)."""
    ms = root_attrs.get("multiscales")
    if not (isinstance(ms, list) and ms):
        return {}
    transforms: dict[str, tuple[list[float] | None, list[float] | None]] = {}
    for ds in ms[0].get("datasets") or []:
        scale = translation = None
        for t in ds.get("coordinateTransformations") or []:
            if t.get("type") == "scale":
                scale = [float(x) for x in t.get("scale") or []]
            elif t.get("type") == "translation":
                translation = [float(x) for x in t.get("translation") or []]
        transforms[str(ds.get("path"))] = (scale, translation)
    level0 = transforms.get("0")
    out: dict[str, dict[str, list[float]]] = {}
    for path, (scale, translation) in transforms.items():
        if path == "0" or scale is None or (scale, translation) == level0:
            continue
        entry: dict[str, list[float]] = {"bin_ratio": scale}
        if translation is not None:
            entry["bin_shape"] = [2.0 * t for t in translation]
        out[path] = entry
    return out


def _migrate_root(attrs: dict[str, Any]) -> dict[str, Any]:
    out = dict(attrs)
    zv = dict(out.pop(zvc.ZV_KEY))
    ms = out.pop("multiscales", None)

    axes: list[dict[str, Any]] = []
    levels: list[str] = []
    if isinstance(ms, list) and ms:
        axes = [dict(a) for a in ms[0].get("axes") or []]
        levels = [str(ds.get("path")) for ds in ms[0].get("datasets") or [] if "path" in ds]
    if not levels:
        levels = ["0"]

    crs = zv.pop("crs", None)
    zv = {"kind": "root", **zv, "zv_version": "0.10.0", "axes": axes}
    out[zvc.ZV_KEY] = zv
    out["multiscales"] = {"layout": [{"asset": lv} for lv in sorted(levels, key=int)]}
    extra: tuple[dict[str, str], ...] = (zvc.MULTISCALES_CMO,)
    if crs is not None:
        out[zvc.PROJ_PROJJSON_KEY] = crs
        extra += (zvc.PROJ_CMO,)
    return zvc.with_registration(out, full=True, extra=extra)


# ------------------------------------------------------------------
# 0.10 to 0.11
# ------------------------------------------------------------------

#: Source chunks repacked at a time.
_CHUNKS_PER_BATCH = 2048


def migrate_0_11(
    store: Any,
    *,
    dry_run: bool = False,
    backend: str | None = None,
    storage_options: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Bring a store written by format 0.10 (or 0.9) to 0.11, in place.

    Every ``links/<delta>`` and ``link_attributes/<name>/<delta>``, one array
    per neighbour offset until now, becomes one array.  Each is built beside
    the old ones and switched in when complete, so an interrupted run loses
    nothing; run it again to finish.  Presence lists of more than 256 chunks
    are stored compressed.  A store without links has only metadata rewritten.

    Nothing else may write the store meanwhile.  Readers older than 0.11
    cannot read the result.

    Args:
        store: Path or URL of the store.
        dry_run: Count what would change without writing anything.
        backend, storage_options: As for :func:`~zarr_vectors.core.store.open_store`.

    Returns:
        ``links`` (link and link-attribute arrays built), ``merged`` (arrays
        they replace), ``presence`` (presence lists compressed) and ``root``.
        All zero for a store that needs nothing.
    """
    from zarr_vectors.core.metadata import _version_tuple
    from zarr_vectors.core.store import (
        _finalize_write,
        _open_store,
        list_resolution_levels,
    )
    from zarr_vectors.sharding.swap import finish_all, raw_level

    def reopen(**kwargs: Any) -> Any:
        return _open_store(
            store, mode="r" if dry_run else "r+", backend=backend,
            storage_options=storage_options, **kwargs,
        )

    counts = {"links": 0, "merged": 0, "presence": 0, "root": 0}
    root = reopen(check_layout=False)
    zv = dict(root.attrs.get(zvc.ZV_KEY) or {})
    if zv.get("kind") is None:
        if dry_run:
            # Its links cannot be counted before its metadata has moved.
            migrate_metadata_0_10(root.zarr_group, dry_run=True)
            return {**counts, "root": 1}
        migrate_metadata_0_10(root.zarr_group)
        root = reopen()
        zv = dict(root.attrs.get(zvc.ZV_KEY) or {})
    if _version_tuple(str(zv.get("zv_version", "")))[:2] >= _version_tuple(FORMAT_VERSION)[:2]:
        return counts

    if not dry_run:
        finish_all(root)
    for index in list_resolution_levels(root):
        level = raw_level(root, index)
        for family in _unpacked_families(level):
            counts["links"] += 1
            counts["merged"] += len(level[family].child_names())
            if not dry_run:
                _pack_family(level, family, root)
        counts["presence"] += _compact_presence(level, dry_run=dry_run)
    counts["root"] = 1
    if not dry_run:
        zv = dict(reopen().attrs.get(zvc.ZV_KEY) or {})
        root.attrs.update({zvc.ZV_KEY: {**zv, "zv_version": FORMAT_VERSION}})
        _finalize_write(root, "migrate to format 0.11")
    return counts


def _unpacked_families(level: Any) -> list[str]:
    """The level's ``links/<delta>`` and ``link_attributes/<name>/<delta>``
    that are still groups of one array per offset."""
    from zarr_vectors.core.link_cells import is_link_array_path

    found: list[str] = []

    def walk(path: str) -> None:
        if is_link_array_path(path):
            if not level.standalone_array_exists(path):
                found.append(path)
            return
        for name in level[path].child_names():
            child = f"{path}/{name}"
            if is_link_array_path(child) or not level.standalone_array_exists(child):
                walk(child)

    for top in (LINKS, LINK_ATTRIBUTES):
        if level.array_exists(top):
            walk(top)
    return found


def _pack_family(level: Any, family: str, root: Any) -> None:
    """Replace the arrays below ``family`` with one array at ``family``."""
    from zarr_vectors.core.arrays import _parse_chunk_key, link_segment_fields
    from zarr_vectors.core.link_cells import LINK_CELL_ENCODING, pack_link_cell
    from zarr_vectors.sharding.io import (
        _cell_compressors,
        _repacking,
        _stored_cells,
    )
    from zarr_vectors.sharding.swap import replace_arrays

    segments = sorted(level[family].child_names())
    nodes = {seg: level.zarr_group[f"{family}/{seg}"] for seg in segments}
    metas = {seg: level.read_array_meta(f"{family}/{seg}") for seg in segments}
    holders: dict[str, list[str]] = {}
    for seg, node in nodes.items():
        for key in _stored_cells(level, f"{family}/{seg}", node):
            holders.setdefault(key, []).append(seg)

    # Laid out as the segment arrays are; where they differ, as a sharded one.
    template = next(
        (n for n in nodes.values() if n.shards is not None),
        next(iter(nodes.values()), None),
    )
    if template is None:
        template = level.zarr_group["vertices"]
    raw_origin = zvc.get_field(template.attrs, "chunk_grid_origin")
    origin = tuple(int(o) for o in raw_origin) if raw_origin else None
    shards = tuple(int(s) for s in template.shards) if template.shards else None

    policy = dict(level.read_array_meta(family))
    parts = family.split("/")
    policy["zv_array"] = "links" if parts[0] == LINKS else "link_attribute"
    if parts[0] != LINKS:
        policy["name"] = "/".join(parts[1:-1])
    attributes = {
        "level_delta": int(parts[-1]), **policy,
        "encoding": LINK_CELL_ENCODING, "segments": {},
    }

    def shard_of(key: str) -> tuple[int, ...]:
        rel = [c - o for c, o in zip(_parse_chunk_key(key), origin or (0,) * 99)]
        return tuple(r // s for r, s in zip(rel, shards)) if shards else tuple(rel)

    # Whole shards at a time, so that none is written twice.
    batches: list[list[str]] = [[]]
    last = None
    for key in sorted(holders, key=lambda k: (shard_of(k), k)):
        shard = shard_of(key)
        if len(batches[-1]) >= _CHUNKS_PER_BATCH and shard != last:
            batches.append([])
        batches[-1].append(key)
        last = shard

    def build(prefix: str) -> None:
        target = f"{prefix}/{family}"
        level.create_sharded_chunk_array(
            target, grid_shape=tuple(int(s) for s in template.shape), shard_shape=shards,
            origin=origin, compressors=_cell_compressors(template, None),
            attributes=attributes,
        )
        level.declare_link_segments(
            target, {seg: link_segment_fields(meta) for seg, meta in metas.items()},
        )
        for keys in batches:
            wanted: dict[str, list[str]] = {}
            for key in keys:
                for seg in holders[key]:
                    wanted.setdefault(seg, []).append(key)
            cells: dict[str, dict[str, bytes]] = {key: {} for key in keys}
            with level.batched_reads([(f"{family}/{s}", ks) for s, ks in wanted.items()]):
                for seg, ks in wanted.items():
                    for key in ks:
                        cells[key][seg] = level.read_bytes(f"{family}/{seg}", key)
            packed = [(key, pack_link_cell(segs)) for key, segs in cells.items()]
            with _repacking(level), level.batched_writes():
                level.write_cells(target, [(k, c) for k, c in packed if c])

    replace_arrays(level, [family], build, root=root)


def _compact_presence(level: Any, *, dry_run: bool) -> int:
    """Compress the level's long presence lists; the number of them."""
    from zarr_vectors.building import per_chunk_array_paths
    from zarr_vectors.core.presence import LIST_MAX

    done = 0
    for name in per_chunk_array_paths(level):
        node = level.zarr_group[name]
        stored = zvc.stored_field(node.attrs, "nonempty_chunks")
        if not isinstance(stored, list) or len(stored) <= LIST_MAX:
            continue
        done += 1
        if not dry_run:
            zvc.set_field(node.attrs, "nonempty_chunks", stored)
            level._invalidate_node(name)
    return done
