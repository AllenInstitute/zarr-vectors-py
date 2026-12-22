"""Edge attribute values in the order a graph read returns its edges."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from zarr_vectors.core.arrays import read_link_arrays, read_link_attributes
from zarr_vectors.core.paths import link_attributes_group_path
from zarr_vectors.exceptions import DamagedDataError


def empty_edge_columns(level_group: Any, names: list[str]) -> dict[str, npt.NDArray[Any]]:
    """:func:`edge_columns` for no edges, from the arrays' metadata alone."""
    out: dict[str, npt.NDArray[Any]] = {}
    for name in names:
        meta = level_group.read_array_meta(link_attributes_group_path(name, 0))
        out[name] = np.zeros((0, *meta.get("row_shape", ())), dtype=np.dtype(meta["dtype"]))
    return out


def edge_columns(
    level_group: Any,
    names: list[str],
    row_maps: dict[Any, npt.NDArray[np.int64]],
    edges: npt.NDArray[np.int64],
    n_rows: int,
    level: int,
) -> dict[str, npt.NDArray[Any]]:
    """``{name: (len(edges), ...)}`` for ``edges`` given as output rows.

    ``row_maps`` takes ``{chunk: rows}`` as the reader built it.  Each edge
    takes the value of the stored link with the same two rows, so the order
    the reader assembled the edges in does not matter.  This reads the whole
    link family, which is the alignment :func:`read_link_attributes` keeps.
    """
    from zarr_vectors.types.meshes import _endpoints_through_row_maps

    chunks, vi = read_link_arrays(level_group, delta=0)
    if chunks.shape[0]:
        ends = _endpoints_through_row_maps(chunks, vi, row_maps)
    else:
        ends = np.empty((0, 2), dtype=np.int64)
    ours = np.flatnonzero((ends >= 0).all(axis=1))
    keys = ends[ours, 0] * n_rows + ends[ours, 1]
    order = np.argsort(keys, kind="stable")
    keys, ours = keys[order], ours[order]

    want = edges[:, 0] * n_rows + edges[:, 1]
    # The k-th of several edges between two rows takes the k-th such link.
    by_key = np.argsort(want, kind="stable")
    ordered = want[by_key]
    nth = np.empty_like(want)
    nth[by_key] = np.arange(len(want)) - np.searchsorted(ordered, ordered)
    at = np.searchsorted(keys, want) + nth
    found = at < len(keys)
    found[found] = keys[at[found]] == want[found]
    if not found.all():
        raise DamagedDataError(
            f"level {level}: {int((~found).sum())} edges have no stored link to take "
            f"{names} from"
        )

    out: dict[str, npt.NDArray[Any]] = {}
    for name in names:
        values = read_link_attributes(level_group, name, delta=0)
        if len(values) != len(vi):
            raise DamagedDataError(
                f"level {level}: link_attributes/{name} holds {len(values)} rows "
                f"for {len(vi)} links"
            )
        out[name] = values[ours[at]]
    return out
