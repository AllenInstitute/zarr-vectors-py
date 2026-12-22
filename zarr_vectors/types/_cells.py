"""Per-chunk vertex and attribute cells, checked against each other.

A chunk whose cells disagree raises rather than losing a column or returning
arrays of unequal length.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from zarr_vectors.constants import VERTEX_ATTRIBUTES, VERTICES
from zarr_vectors.core.arrays import attribute_layout, fragment_rows
from zarr_vectors.core.store import read_level_metadata
from zarr_vectors.exceptions import ArrayError, DamagedDataError, StoreError


def vertex_rows(
    level_group: Any, key: str, fi: Any, dtype: np.dtype, ndim: int, level: int,
) -> int:
    """Rows in the ``vertices`` cell ``key``, which must cover every fragment."""
    raw = level_group.read_bytes(VERTICES, key)
    width = np.dtype(dtype).itemsize * ndim
    n_rows = len(raw) // width
    if len(raw) % width or fi.vertex_extent > n_rows:
        raise DamagedDataError(
            f"level {level}: {VERTICES} chunk {key} holds {len(raw)} bytes "
            f"({n_rows} rows) but its fragments index {fi.vertex_extent} rows"
        )
    return n_rows


def attribute_cell(
    level_group: Any,
    name: str,
    key: str,
    n_rows: int,
    dtype: np.dtype,
    ncols: int,
    level: int,
) -> npt.NDArray[Any]:
    """The ``(n_rows, width)`` rows of vertex attribute ``name`` in chunk
    ``key``, whose ``vertices`` cell holds ``n_rows`` rows.

    The width comes from the cell's length: some writers declare 1 for a
    multi-column attribute.  A declared width above 1 must match.
    """
    array = f"{VERTEX_ATTRIBUTES}/{name}"
    try:
        raw = level_group.read_bytes(array, key)
    except (ArrayError, StoreError) as e:
        raise DamagedDataError(f"level {level}: cannot read {array} chunk {key}: {e}") from e
    row = n_rows * dtype.itemsize
    width = len(raw) // row if row else ncols
    if len(raw) != width * row or (n_rows and (not width or (ncols > 1 and width != ncols))):
        raise DamagedDataError(
            f"level {level}: {array} chunk {key} holds {len(raw)} bytes, not "
            f"{n_rows} rows of {ncols} {dtype}, one per vertex. Read without "
            f"this attribute to get the rest."
        )
    return np.frombuffer(raw, dtype=dtype).reshape(n_rows, width)


def attribute_layouts(level_group: Any, names: list[str]) -> dict[str, tuple[np.dtype, int]]:
    """``{name: (dtype, ncols)}`` for those of ``names`` the level holds."""
    out: dict[str, tuple[np.dtype, int]] = {}
    for name in names:
        if level_group.array_exists(f"{VERTEX_ATTRIBUTES}/{name}"):
            out[name] = attribute_layout(level_group, name)
    return out


def fragment_order(buf: npt.NDArray[Any], fi: Any) -> npt.NDArray[Any]:
    """``buf`` as ``read_chunk_vertices`` orders rows: fragment by fragment."""
    if fi.tiles(len(buf)):
        return buf
    if not fi.num_fragments:
        return buf[:0]
    return np.concatenate([fragment_rows(buf, fi, f) for f in range(fi.num_fragments)])


def columns(parts: list[npt.NDArray[Any]], dtype: np.dtype, ncols: int) -> npt.NDArray[Any]:
    """Per-chunk ``(n, width)`` rows as one column, flat when scalar;
    ``ncols`` is the width of an empty one."""
    whole = np.concatenate(parts) if parts else np.empty((0, ncols), dtype=dtype)
    return whole.reshape(-1) if whole.shape[1] == 1 else whole


def empty_columns(
    layouts: dict[str, tuple[np.dtype, int]],
) -> dict[str, npt.NDArray[Any]]:
    """The columns of a result with no rows."""
    return {name: columns([], *layout) for name, layout in layouts.items()}


def chunk_attributes(
    level_group: Any,
    layouts: dict[str, tuple[np.dtype, int]],
    key: str,
    fi: Any,
    n_rows: int,
    level: int,
) -> dict[str, npt.NDArray[Any]]:
    """One chunk's attribute rows, in the order of its vertex fragments."""
    return {
        name: fragment_order(
            attribute_cell(level_group, name, key, n_rows, dtype, ncols, level), fi,
        )
        for name, (dtype, ncols) in layouts.items()
    }


def require_vertices(root: Any, level_group: Any, level: int) -> None:
    """Raise when the level counts vertices but holds no ``vertices`` array."""
    if level_group.array_exists(VERTICES):
        return
    if read_level_metadata(root, level).vertex_count > 0:
        raise DamagedDataError(
            f"level {level}: its metadata counts vertices but it has no {VERTICES} array"
        )
