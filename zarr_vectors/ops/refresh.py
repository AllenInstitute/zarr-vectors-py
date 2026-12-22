"""Pyramid refresh after edits.

:func:`rebuild_pyramid_from_level` re-runs the existing
:func:`zarr_vectors.multiresolution.coarsen.coarsen_level` engine for every level
*above* ``source_level`` with the parameters each level was built with: the
level's ``coarsen_request`` record when it has one, else what its metadata
says, relative to its parent level.  A level built by a method it does not
record cannot be rebuilt, and the refresh is refused before any level is
removed.  Cross-level links are rebuilt as the root metadata declares them.

A level that drops objects draws them again at random unless the build
recorded a ``sparsity_seed``.

Note: ``coarsen_level`` takes the handle it is given, so it sees
whatever that handle has written.  It used to re-open the store from a
URL and spawn its own backend session, which is why the caller had to
commit first -- and why the refresh was unreachable on any store whose
``Group.url`` is not an openable path.  :meth:`EditSession.flush` still
issues a pre-refresh commit on icechunk-backed stores; it is now a
checkpoint before the destructive level removal rather than a
correctness requirement.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from zarr_vectors.exceptions import EditError

if TYPE_CHECKING:
    from zarr_vectors.core.group import Group


_DEFAULT_METHOD = "per_object"
_REQUEST_KEYS = (
    "sparsity_strategy", "sparsity_seed", "sparsity_attribute",
    "sparsity_attribute_mode",
)


def rebuild_pyramid_from_level(
    root: Group,
    source_level: int,
) -> list[dict[str, Any]]:
    """Re-coarsen every level above ``source_level`` from scratch.

    Returns the list of per-level coarsening summaries.

    Raises:
        EditError: When a level's build parameters cannot be recovered.
            Nothing has been removed at that point.
    """
    from zarr_vectors.core.store import (
        commit,
        list_resolution_levels,
        read_root_metadata,
        remove_resolution_level,
        session_for,
    )
    from zarr_vectors.multiresolution.coarsen import (
        _finalize_cross_level_for_store,
        coarsen_level,
    )

    levels = list_resolution_levels(root)
    above = [lv for lv in levels if lv > source_level]
    if not above:
        return []

    if source_level not in levels:
        raise EditError(
            f"source_level={source_level} not present in store "
            f"(have {levels})"
        )

    root_meta = read_root_metadata(root)
    block = root.attrs.to_dict().get("zarr_vectors", {})
    storage = block.get("cross_level_storage") or "none"
    depth = int(block.get("cross_level_depth") or 0)

    # Read every target's parameters *before* deleting; deleting wipes the
    # group's attrs along with everything else.
    plan = [_level_request(root, root_meta, lv) for lv in sorted(above)]

    # A checkpoint before a destructive level removal.  No-op on
    # non-transactional backends.
    if session_for(root) is not None:
        commit(root, "pre-refresh commit")
    # Drop levels coarsest first (only the top one can go), clearing
    # their cross-level links before anything is rebuilt.
    for level in sorted(above, reverse=True):
        remove_resolution_level(root, level)
        if session_for(root) is not None:
            commit(root, f"drop level {level} for refresh")
    summaries = [
        coarsen_level(root, cross_level_storage=storage, **request)
        for request in plan
    ]
    if storage != "none" and depth:
        _finalize_cross_level_for_store(
            root, cross_level_depth=depth, cross_level_storage=storage,
        )
    return summaries


def _level_request(root: Group, root_meta: Any, level: int) -> dict[str, Any]:
    """The ``coarsen_level`` arguments that built ``level``."""
    from zarr_vectors.core.metadata import get_level_chunk_shape
    from zarr_vectors.core.store import get_resolution_level, read_level_metadata

    meta = read_level_metadata(root, level)
    parent = meta.parent_level if meta.parent_level is not None else level - 1
    parent_meta = read_level_metadata(root, parent)

    scale = []
    for size, base in zip(
        get_level_chunk_shape(root_meta, meta),
        get_level_chunk_shape(root_meta, parent_meta),
    ):
        ratio = size / base
        if round(ratio) < 1 or abs(ratio - round(ratio)) > 1e-6:
            raise EditError(
                f"cannot refresh level {level}: its chunks are not a whole "
                f"multiple of level {parent}'s"
            )
        scale.append(int(round(ratio)))
    request: dict[str, Any] = {
        "source_level": parent,
        "target_level": level,
        "chunk_scale_factor": tuple(scale),
    }

    attrs = get_resolution_level(root, level).attrs.to_dict()
    recorded = (attrs.get("zarr_vectors") or {}).get(
        "coarsen_request", attrs.get("coarsen_request"),
    )
    if recorded:
        method = recorded.get("method", _DEFAULT_METHOD)
        request.update(
            method=method,
            coarsen_factor=float(recorded["factor"]),
            sparsity_factor=float(recorded.get("sparsity_factor", 1.0)),
        )
        options = dict(recorded.get("options") or {})
        for key in _REQUEST_KEYS:
            value = options.pop(key, recorded.get(key))
            if value is not None:
                request[key] = value
        if options:
            request["options"] = options
        if method != _DEFAULT_METHOD:
            from zarr_vectors.multiresolution.registry import (
                require_coarsen_strategy,
            )

            require_coarsen_strategy(method)  # installed?
        return request

    if meta.coarsening_method != _DEFAULT_METHOD:
        raise EditError(
            f"cannot refresh level {level}: it was built by "
            f"{meta.coarsening_method!r} and records no parameters; rebuild "
            f"it with build_pyramid"
        )
    bins = meta.bin_shape
    parent_bins = parent_meta.bin_shape or root_meta.effective_bin_shape
    if not bins or not parent_bins:
        raise EditError(f"cannot refresh level {level}: it records no bin shape")
    factors = [b / p for b, p in zip(bins, parent_bins)]
    if max(factors) - min(factors) > 1e-6 * max(factors):
        raise EditError(
            f"cannot refresh level {level}: its bins are not one multiple of "
            f"level {parent}'s on every axis"
        )
    request.update(
        coarsen_factor=float(factors[0]),
        sparsity_factor=(
            1.0 / meta.object_sparsity if meta.object_sparsity else 1.0
        ),
    )
    return request
