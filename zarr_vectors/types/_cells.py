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
from zarr_vectors.exceptions import ArrayError, StoreError


def vertex_rows(
    level_group: Any, key: str, fi: Any, dtype: np.dtype, ndim: int, level: int,
) -> int:
    """Rows in the ``vertices`` cell ``key``, which must cover every fragment."""
    raw = level_group.read_bytes(VERTICES, key)
    width = np.dtype(dtype).itemsize * ndim
    n_rows = len(raw) // width
    if len(raw) % width or fi.vertex_extent > n_rows:
        raise StoreError(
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
    """The ``(n_rows, ncols)`` rows of vertex attribute ``name`` in chunk
    ``key``, whose ``vertices`` cell holds ``n_rows`` rows."""
    array = f"{VERTEX_ATTRIBUTES}/{name}"
    try:
        raw = level_group.read_bytes(array, key)
    except (ArrayError, StoreError) as e:
        raise StoreError(f"level {level}: cannot read {array} chunk {key}: {e}") from e
    if len(raw) != n_rows * ncols * dtype.itemsize:
        raise StoreError(
            f"level {level}: {array} chunk {key} holds {len(raw)} bytes, not the "
            f"{n_rows} rows of {ncols} {dtype} its vertices have. Read without "
            f"this attribute to get the rest."
        )
    return np.frombuffer(raw, dtype=dtype).reshape(n_rows, ncols)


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
    """Per-chunk ``(n, ncols)`` rows as one column, flat when scalar."""
    whole = np.concatenate(parts) if parts else np.empty((0, ncols), dtype=dtype)
    return whole.reshape(-1) if ncols == 1 else whole
