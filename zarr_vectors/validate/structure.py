"""Level 1 structural validation — verify the store layout on disk."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import zarr

from zarr_vectors.constants import (
    FRAGMENT_ATTRIBUTES,
    GROUPS,
    LINKS,
    OBJECT_ATTRIBUTES,
    OBJECT_INDEX,
    PARAMETRIC_GROUP,
    VERTEX_ATTRIBUTES,
    VERTEX_FRAGMENTS,
    VERTICES,
)
from zarr_vectors.core.metadata import EDIT_PENDING_KEY, VACUUM_PENDING_KEY
from zarr_vectors.core.paths import format_delta

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.core.group import Group


@dataclass
class ValidationResult:
    """Accumulated validation outcome."""

    level: int
    passed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def add_pass(self, msg: str) -> None:
        self.passed.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)

    def merge(self, other: ValidationResult) -> None:
        self.passed.extend(other.passed)
        self.warnings.extend(other.warnings)
        self.errors.extend(other.errors)

    def summary(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        parts = [
            f"Level {self.level} validation: {status}",
            f"  {len(self.passed)} passed, "
            f"{len(self.warnings)} warnings, {len(self.errors)} errors",
        ]
        for e in self.errors:
            parts.append(f"  ERROR: {e}")
        for w in self.warnings:
            parts.append(f"  WARN:  {w}")
        return "\n".join(parts)


def validate_structure(store_path: str | Path | Group) -> ValidationResult:
    """Level 1: verify the store's structure.

    Asked of the store, not of a filesystem.  This used to be pure
    ``pathlib`` -- ``Path(store_path).exists()`` and ``iterdir()`` -- which
    made level 1 the one validator that could only ever see a local
    directory.  Worse, it could not see the local ones either when reached
    through the api: ``Dataset.validate()`` passes ``Group.url``, and
    ``Path("file:///C:/...")`` does not exist, so every api-driven
    validation failed at level 1 and returned before doing anything else.

    Accepts a path, a URL or an open :class:`~zarr_vectors.core.group.Group`.
    """
    result = ValidationResult(level=1)

    from zarr_vectors.core.store import (
        incomplete_marker,
        list_resolution_levels,
        open_store,
    )

    # ``require_zv=False``: reporting a missing root marker is this
    # validator's job, so it must not be pre-empted by open_store raising
    # on the same condition.
    try:
        root = open_store(store_path, require_zv=False)
    except Exception as e:
        result.add_error(f"Cannot open store: {e}")
        return result
    result.add_pass("Store root opened")

    if root.attrs.get(EDIT_PENDING_KEY):
        result.add_error(
            "an edit was interrupted; open the store for writing to complete it"
        )
    if root.attrs.get(VACUUM_PENDING_KEY):
        result.add_error("a vacuum was interrupted; run vacuum again to complete it")

    if "zarr_vectors" in root.attrs:
        result.add_pass("Root metadata file found")
    else:
        result.add_error(
            "No root metadata found (expected a 'zarr_vectors' block in the "
            "root attributes)"
        )

    # A warning, not an error: the block is additive (0.9.2), so a store
    # without one is valid and fully readable.  What it cannot do is be
    # resolved by an OME collection that names it by path -- a failure
    # that otherwise surfaces in someone else's resolver, with nothing
    # here to point at.
    from zarr_vectors.core.ome import OME_ATTRS_KEY
    if OME_ATTRS_KEY in root.attrs:
        result.add_pass("RFC 8 'ome' node found")
    else:
        result.add_warning(
            "No RFC 8 'ome' node in the root attributes; the store is valid "
            "but cannot be resolved as a member of an OME collection. "
            "Run zarr_vectors.building.stamp_ome_node(store) to add one "
            "(metadata-only, no data is rewritten)."
        )

    # Resolution levels are bare integer group names (``0``, ``1``, ...)
    # under the 0.4.1+ layout; anything else at the root is some other
    # entity (``parametric``, ``headers``).
    levels = list_resolution_levels(root)
    if not levels:
        result.add_error("No resolution level directories found")
        return result
    result.add_pass(f"Found {len(levels)} resolution level(s)")

    for lv in levels:
        ln = str(lv)
        try:
            level = root[ln]
        except Exception as e:
            result.add_error(f"{ln}/ cannot be opened: {e}")
            continue

        # Report unparseable zarr.json nodes by name, not as a raw error.
        broken = _unreadable_nodes(level)
        for path, err in broken:
            result.add_error(f"{ln}/{path} metadata cannot be read: {err}")
        if broken:
            continue
        unfinished = incomplete_marker(level)
        if unfinished is not None:
            result.add_error(
                f"{ln}/ is incomplete: {unfinished} did not finish writing it"
            )
            continue
        try:
            _check_level(root, lv, level, result)
        except Exception as e:
            result.add_error(f"{ln}/ cannot be checked: {type(e).__name__}: {e}")

    if root.array_exists(PARAMETRIC_GROUP):
        result.add_pass("parametric/ group exists")

    return result


def _check_level(
    root: Group, lv: int, level: Group, result: ValidationResult,
) -> None:
    """The per-level structural checks of :func:`validate_structure`."""
    from zarr_vectors.core.arrays import list_link_deltas

    ln = str(lv)
    if level.array_exists(VERTICES):
        result.add_pass(f"{ln}/vertices/ exists")
    else:
        result.add_error(f"{ln}/vertices/ missing")

    if level.array_exists(VERTEX_FRAGMENTS):
        result.add_pass(f"{ln}/vertex_fragments/ exists")
    else:
        result.add_warning(f"{ln}/vertex_fragments/ missing")

    if level.attrs.to_dict():
        result.add_pass(f"{ln}/ has metadata")
    else:
        result.add_warning(f"{ln}/ has no metadata file")

    for opt in [VERTEX_ATTRIBUTES, FRAGMENT_ATTRIBUTES,
                OBJECT_INDEX, OBJECT_ATTRIBUTES, GROUPS]:
        if level.array_exists(opt):
            result.add_pass(f"{ln}/{opt}/ exists")

    # Multiscale link layout (0.4+): list every <delta> segment.  All
    # connectivity lives under the single ``links/`` family since 0.9.0.
    if level.array_exists(LINKS):
        deltas = list_link_deltas(level)
        if deltas:
            names = ",".join(format_delta(d) for d in deltas)
            result.add_pass(f"{ln}/links/ exists (deltas: {names})")
        else:
            result.add_warning(f"{ln}/links/ exists but has no <delta> array")

    _check_chunk_ranks(root, lv, level, result)


def _unreadable_nodes(level: Group) -> list[tuple[str, str]]:
    """``(path, error)`` for every node under ``level`` that fails to open
    or holds data but no ``zarr.json``: readers take that one for absent."""
    from zarr_vectors.core._zarr_compat import sync
    from zarr_vectors.sharding.swap import SCRATCH

    zg = level.zarr_group
    store_path = zg.store_path
    store = store_path.store
    base = store_path.path.strip("/")
    out: list[tuple[str, str]] = []

    async def _names(prefix: str) -> list[str]:
        return [n async for n in store.list_dir(prefix)]

    async def _holds_data(prefix: str) -> bool:
        async for _ in store.list_prefix(prefix):
            return True
        return False

    def _walk(rel: str) -> None:
        prefix = "/".join(p for p in (base, rel) if p)
        try:
            names = sync(_names(f"{prefix}/" if prefix else ""))
        except Exception:
            return
        for raw in sorted({n.rstrip("/") for n in names}):
            if not raw or raw == "zarr.json":
                continue
            child = f"{rel}/{raw}" if rel else raw
            try:
                node = zg[child]
            except KeyError:
                # The working copy of an interrupted rewrite is not the level's
                # data: no reader opens it, and the next run removes it.
                at = f"{prefix}/{raw}/" if prefix else f"{raw}/"
                if child.split("/")[0] != SCRATCH and sync(_holds_data(at)):
                    out.append((child, "it holds data but has no zarr.json"))
                continue
            except Exception as e:
                out.append((child, f"{type(e).__name__}: {e}"))
                continue
            if isinstance(node, zarr.Group):
                _walk(child)

    _walk("")
    return out


def _check_chunk_ranks(
    root: Group, lv: int, level: Group, result: ValidationResult,
) -> None:
    """Every per-chunk array in a level shares one rank, and so do its keys.

    The rank is the spatial rank, plus one on an attribute-chunked level;
    a rank-short array aliases cells. Presence-key arity is checked against
    the array's rank, and each array's rank against ``vertices`` (a rebuilt
    manifest agrees with a mis-ranked array).
    """
    from zarr_vectors.building import per_chunk_array_paths

    ln = str(lv)
    try:
        paths = per_chunk_array_paths(level)
    except Exception as e:
        result.add_warning(f"{ln}/ per-chunk arrays cannot be listed: {e}")
        return

    ranks: dict[str, int] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    for path in paths:
        bounds = level.chunk_grid_bounds(path)
        if bounds is None:
            continue
        shapes[path] = bounds[1]
        rank = ranks[path] = len(bounds[1])
        # A missing manifest lists empty: that is the legitimate state of
        # a ``record_presence=False`` write awaiting its rebuild.
        bad = [
            k for k in level.list_chunks(path) if len(k.split(".")) != rank
        ]
        if bad:
            result.add_error(
                f"{ln}/{path} has rank {rank} but {len(bad)} of its "
                f"presence keys do not (e.g. {bad[0]!r})"
            )

    ref = ranks.get(VERTICES)
    if ref is None:
        return
    skewed = sorted(p for p, r in ranks.items() if r != ref)
    for path in skewed:
        result.add_error(
            f"{ln}/{path} has rank {ranks[path]} but {ln}/{VERTICES} has "
            f"rank {ref}; every per-chunk array in a level shares one "
            f"chunk grid"
        )
    if not skewed:
        result.add_pass(
            f"{ln}/ per-chunk arrays share rank {ref} ({len(ranks)} arrays)"
        )

    # A level chunked by an attribute has a leading bin axis with one
    # entry per bin. Read loosely: metadata is level 2's to judge, and a
    # level whose metadata does not parse is reported there.
    from zarr_vectors.core.store import read_level_metadata, read_root_metadata

    try:
        sid_ndim = read_root_metadata(root).sid_ndim
        values = read_level_metadata(root, lv).chunk_attribute_values
    except Exception:
        return
    if values is None:
        return
    if ref != sid_ndim + 1:
        result.add_error(
            f"{ln}/ is chunked by attribute, so its arrays need rank "
            f"{sid_ndim + 1} (a leading bin axis), but {ln}/{VERTICES} has "
            f"rank {ref}"
        )
    elif shapes[VERTICES][0] != len(values):
        result.add_error(
            f"{ln}/{VERTICES} has {shapes[VERTICES][0]} bins on its leading "
            f"axis but chunk_attribute_values names {len(values)}; a reader "
            f"resolves a value to a bin by its position in that list"
        )
