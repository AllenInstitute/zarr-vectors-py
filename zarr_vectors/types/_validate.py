"""Input checks shared by the ``write_*`` functions.

Every failure is an :class:`~zarr_vectors.exceptions.ArrayError` naming the
argument, what was expected and what was given.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from zarr_vectors.exceptions import ArrayError


def check_finite(array: npt.NDArray, name: str) -> None:
    """Raise unless every coordinate is finite."""
    if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
        row = int(np.argmin(np.isfinite(array).reshape(len(array), -1).all(axis=1)))
        raise ArrayError(f"{name} must be finite; row {row} is {array[row].tolist()}")


def positions_array(value: Any, name: str, dtype: np.dtype) -> npt.NDArray:
    """``value`` as a finite ``(N, D)`` array of ``dtype``."""
    try:
        array = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ArrayError(f"{name} must have shape (N, D) and be numeric: {exc}") from exc
    if array.ndim != 2 or array.shape[1] == 0:
        raise ArrayError(f"{name} must have shape (N, D), got {array.shape}")
    check_finite(array, name)
    return array


def _integers(value: Any, name: str) -> npt.NDArray:
    array = np.asarray(value)
    if array.size and array.dtype.kind not in "iu":
        raise ArrayError(f"{name} must have an integer dtype, got {array.dtype}")
    return array


def index_array(
    value: Any, name: str, n: int, *, width: int | None = None,
    root_parent: bool = False,
) -> npt.NDArray[np.int64]:
    """``value`` as ``(M, L)`` int64 vertex indices in ``[0, n)``.

    ``width`` fixes ``L``; without it any ``L >= 3`` is a face.
    ``root_parent`` leaves negative values to the caller, since a tree
    writer gives ``-1`` in column 1 a meaning (an SWC root row).
    """
    expected = f"(M, {width})" if width else "(M, L) with L >= 3"
    array = _integers(value, name)
    if array.ndim == 1 and array.size == 0:
        return np.zeros((0, width or 3), dtype=np.int64)
    if array.ndim != 2 or (array.shape[1] != width if width else array.shape[1] < 3):
        raise ArrayError(f"{name} must have shape {expected}, got {array.shape}")
    bad = (array >= n) if array.size else np.zeros(array.shape, bool)
    if array.size and not root_parent:  # a tree's negatives are the caller's to judge
        bad |= array < 0
    if bad.any():
        row = int(np.argmax(bad.any(axis=1)))
        raise ArrayError(
            f"{name} row {row} is {array[row].tolist()}: indices must be in "
            f"[0, {n})"
        )
    return array.astype(np.int64, copy=False)


def id_array(value: Any, name: str, n: int) -> npt.NDArray[np.int64]:
    """``value`` as ``(n,)`` non-negative int64 object ids."""
    array = _integers(value, name)
    if array.shape != (n,):
        raise ArrayError(f"{name} must have shape ({n},), got {array.shape}")
    if n and array.min() < 0:
        row = int(np.argmin(array))
        raise ArrayError(f"{name} must not be negative; row {row} is {int(array[row])}")
    return array.astype(np.int64, copy=False)


def check_groups(groups: dict[int, Any] | None, known: npt.NDArray) -> None:
    """Raise unless group ids are non-negative and every member is in ``known``."""
    for group_id, members in (groups or {}).items():
        if int(group_id) < 0:
            raise ArrayError(f"groups keys must not be negative, got {group_id}")
        array = _integers(members, f"groups[{group_id}]")
        unknown = array[~np.isin(array, known)]
        if unknown.size:
            raise ArrayError(
                f"groups[{group_id}] names object {int(unknown[0])}, which this "
                f"write does not create"
            )


def declared_bounds(
    target: Any, backend: str | None,
) -> tuple[list[float], list[float]]:
    """The bounds of the store already at ``target``.

    For a write of no rows, which has no data to infer them from.
    """
    from zarr_vectors.core.group import Group
    from zarr_vectors.core.store import _target_is_empty, open_store

    if isinstance(target, Group) or not _target_is_empty(target, backend=backend):
        root = open_store(target, backend=backend)
        bounds = root.attrs.to_dict()["zarr_vectors"]["bounds"]
        return list(bounds[0]), list(bounds[1])
    raise ArrayError(
        "writing no rows needs bounds=(min_corner, max_corner): there is no "
        "data to infer them from"
    )
