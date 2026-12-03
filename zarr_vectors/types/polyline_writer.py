"""Batch-by-batch writing of polylines and streamlines.

:func:`~zarr_vectors.types.polylines.write_polylines` takes every polyline
at once: one array per polyline, concatenated to find the bounds and
planned in memory.  For a tractogram of millions of streamlines that is
millions of small arrays plus a full copy of the positions.

:class:`PolylineWriter` takes the same data in batches of whole
polylines, as flat arrays (``positions`` plus ``lengths``, the layout
TRX already uses).  Each batch is planned on its own and its pieces are
spooled to a scratch directory, so appending holds one batch in memory.
Closing holds one chunk's vertices at a time, plus the fragment index (a
few integers per run) and the object attributes.
Nothing is written to the store until :meth:`PolylineWriter.close`,
which writes level 0 through the same code as ``write_polylines``: the
same polylines give the same store, whatever the batch sizes.

Usually reached through :meth:`zarr_vectors.Dataset.polyline_writer`::

    ds = zv.create(path, schema=schema)
    with ds.polyline_writer(streamlines=True) as w:
        for positions, lengths, vertex_attrs, object_attrs in batches:
            w.append(positions, lengths,
                     vertex_attributes=vertex_attrs,
                     object_attributes=object_attrs)
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from zarr_vectors.constants import (
    CROSS_CHUNK_EXPLICIT,
    GEOM_STREAMLINE,
    LINKS_IMPLICIT_SEQUENTIAL,
    OBJIDX_STANDARD,
)
from zarr_vectors.core.store import (
    _apply_out_of_bounds_policy,
    _create_or_open_store,
    _ensure_root_metadata_for_write,
)
from zarr_vectors.exceptions import ArrayError
from zarr_vectors.types.polylines import (
    _chunk_order,
    _plan_fragments,
    _write_polyline_level,
)

if TYPE_CHECKING:
    from zarr_vectors.core.group import Group
    from zarr_vectors.typing import BinShape, ChunkCoords, ChunkShape


class _Column:
    """One attribute column's dtype and row shape, fixed by the first batch."""

    __slots__ = ("dtype", "tail")

    def __init__(self, arr: npt.NDArray) -> None:
        self.dtype = arr.dtype
        self.tail = tuple(arr.shape[1:])

    def check(self, what: str, arr: npt.NDArray) -> None:
        if arr.dtype != self.dtype:
            raise ArrayError(
                f"{what} is {arr.dtype} in this batch but {self.dtype} in the "
                f"first; every batch must use the same dtype."
            )
        if tuple(arr.shape[1:]) != self.tail:
            raise ArrayError(
                f"{what} has row shape {tuple(arr.shape[1:])} in this batch "
                f"but {self.tail} in the first."
            )


class PolylineWriter:
    """Write polylines to level 0 of a store in batches of whole polylines.

    Args:
        root: The store's root group.  Level 0 must not exist yet.
        chunk_shape, bin_shape, shard_shape, compressor: The layout, as
            :func:`~zarr_vectors.types.polylines.write_polylines` takes it.
        dtype: Position dtype in the store.  Positions are cast to it.
        geometry_type: ``"streamline"`` or ``"polyline"``.
        spool_dir: Where to keep the scratch directory.  It holds about one
            copy of everything appended, so give a disk with room for it;
            the default is the system temporary directory.
        check: Called with each batch's ``{"vertex_attributes": ...,
            "object_attributes": ...}`` before it is accepted.
        on_close: Called with the summary after the store is written.

    Positions outside the store's bounds raise, batch by batch.  Polylines
    are numbered in the order they are appended.  Not supported here, but
    supported by ``write_polylines``: ``chunk_by_attribute`` (its bins
    need every value first) and fragment attributes.

    Not thread-safe; one writer per store.
    """

    def __init__(
        self,
        root: Group,
        *,
        chunk_shape: ChunkShape,
        bin_shape: BinShape | None = None,
        dtype: str = "float32",
        geometry_type: str = GEOM_STREAMLINE,
        compressor: Any = None,
        shard_shape: int | tuple[int, ...] | None | Literal["inherit"] = "inherit",
        spool_dir: str | Path | None = None,
        check: Callable[[Mapping[str, Any]], None] | None = None,
        on_close: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        # Refuses an octree level 0 now, not after an hour of appending.
        self._root = _create_or_open_store(root, level=0)
        self._chunk_shape = tuple(chunk_shape)
        self._bin_shape = bin_shape
        self._dtype = np.dtype(dtype).name
        self._np_dtype = np.dtype(dtype)
        self._geometry_type = geometry_type
        self._compressor = compressor
        self._shard_shape = shard_shape
        self._check = check
        self._on_close = on_close

        self._spool = Path(tempfile.mkdtemp(prefix="zv-polylines-", dir=spool_dir))
        self._closed = False
        self._summary: dict[str, Any] | None = None

        self._ndim: int | None = None
        self._n_polylines = 0
        self._n_vertices = 0
        # Running min / max of every position, for the write session's
        # grid, as write_polylines computes it from the concatenation.
        self._lo: npt.NDArray[np.float64] | None = None
        self._hi: npt.NDArray[np.float64] | None = None
        # Per chunk, in order of first sight: its key, and how many
        # fragments and rows earlier batches gave it.
        self._chunk_ids: dict[ChunkCoords, int] = {}
        self._chunk_keys: list[ChunkCoords] = []
        self._chunk_frags: list[int] = []
        self._chunk_rows: list[int] = []
        self._vertex_columns: dict[str, _Column] | None = None
        self._object_columns: dict[str, _Column] | None = None
        self._groups: dict[int, list[int]] | None = None
        self._group_attributes: dict[str, npt.NDArray] | None = None

    # ---------------- appending ----------------

    def append(
        self,
        positions: npt.ArrayLike,
        lengths: npt.ArrayLike,
        *,
        vertex_attributes: Mapping[str, npt.ArrayLike] | None = None,
        object_attributes: Mapping[str, npt.ArrayLike] | None = None,
    ) -> range:
        """Add a batch of whole polylines.

        Args:
            positions: ``(N, D)`` vertices of every polyline in the batch,
                one polyline after another.
            lengths: ``(P,)`` vertex count of each polyline; sums to ``N``.
                A zero-length polyline is kept, with an empty manifest.
            vertex_attributes: ``{name: (N,) or (N, C)}``, one row per
                vertex, aligned with ``positions``.
            object_attributes: ``{name: (P,) or (P, C)}``, one row per
                polyline.

        Every batch must carry the same attribute names, each with the
        dtype and row shape of the first batch.

        Returns:
            The object ids given to this batch's polylines.
        """
        self._require_open()
        pos = np.asarray(positions)
        lens = np.asarray(lengths, dtype=np.int64).reshape(-1)
        if pos.ndim != 2:
            raise ArrayError(f"positions must be (N, D), got shape {pos.shape}")
        if self._ndim is None:
            self._ndim = int(pos.shape[1])
        elif pos.shape[1] != self._ndim:
            raise ArrayError(
                f"positions have {pos.shape[1]} columns in this batch but "
                f"{self._ndim} in the first"
            )
        if len(lens) == 0:
            if len(pos):
                raise ArrayError(f"lengths is empty but positions has {len(pos)} rows")
            return range(self._n_polylines, self._n_polylines)
        if (lens < 0).any():
            raise ArrayError("lengths must not be negative")
        if int(lens.sum()) != len(pos):
            raise ArrayError(
                f"lengths sum to {int(lens.sum())} but positions has "
                f"{len(pos)} rows"
            )
        vattrs = {k: np.asarray(v) for k, v in (vertex_attributes or {}).items()}
        oattrs = {k: np.asarray(v) for k, v in (object_attributes or {}).items()}
        self._vertex_columns = self._check_columns(
            "vertex_attributes", vattrs, len(pos), "vertices", self._vertex_columns,
        )
        self._object_columns = self._check_columns(
            "object_attributes", oattrs, len(lens), "polylines", self._object_columns,
        )
        if self._check is not None:
            self._check({"vertex_attributes": vattrs, "object_attributes": oattrs})

        first_id = self._n_polylines
        flat = np.ascontiguousarray(pos, dtype=self._np_dtype)
        if len(flat):
            _apply_out_of_bounds_policy(self._root, pos, policy="raise")
            lo = pos.min(axis=0).astype(np.float64)
            hi = pos.max(axis=0).astype(np.float64)
            self._lo = lo if self._lo is None else np.minimum(self._lo, lo)
            self._hi = hi if self._hi is None else np.maximum(self._hi, hi)
            self._spool_batch(flat, lens, vattrs)
        else:
            # Only empty polylines: each has a manifest with no fragments.
            self._write("counts", np.zeros(len(lens), dtype=np.int64))
        for j, name in enumerate(self._object_columns):
            self._write(f"o{j}", oattrs[name])
        self._n_polylines += len(lens)
        self._n_vertices += len(pos)
        return range(first_id, self._n_polylines)

    def set_groups(
        self,
        groups: Mapping[int, Sequence[int]],
        group_attributes: Mapping[str, npt.ArrayLike] | None = None,
    ) -> None:
        """Record group memberships, written on close.

        Args:
            groups: ``{group_id: [object_id, ...]}``, ids as returned by
                :meth:`append`.  Group ids are contiguous from 0.
            group_attributes: ``{name: (G,) or (G, C)}``.  A row of a
                ``numpy.ma`` masked array that is masked throughout is
                stored as absent.
        """
        self._require_open()
        self._groups = {int(g): list(m) for g, m in groups.items()}
        self._group_attributes = (
            {
                k: v if np.ma.isMaskedArray(v) else np.asarray(v)
                for k, v in group_attributes.items()
            }
            if group_attributes else None
        )

    def _check_columns(
        self,
        what: str,
        given: dict[str, npt.NDArray],
        rows: int,
        of: str,
        known: dict[str, _Column] | None,
    ) -> dict[str, _Column]:
        for name, arr in given.items():
            if arr.ndim == 0 or arr.shape[0] != rows:
                got = arr.shape[0] if arr.ndim else "no"
                raise ArrayError(
                    f"{what}[{name!r}] has {got} rows but the batch has "
                    f"{rows} {of}"
                )
        if known is None:
            return {name: _Column(arr) for name, arr in given.items()}
        if set(given) != set(known):
            raise ArrayError(
                f"{what} names are {sorted(given)} in this batch but "
                f"{sorted(known)} in the first; every batch needs the same"
            )
        for name, col in known.items():
            col.check(f"{what}[{name!r}]", given[name])
        return known

    def _spool_batch(
        self,
        flat: npt.NDArray,
        lens: npt.NDArray[np.int64],
        vattrs: dict[str, npt.NDArray],
    ) -> None:
        plan = _plan_fragments(flat, lens, self._chunk_shape)
        chunk_verts = flat[plan.rows]
        vertex_rows = {
            name: vattrs[name][plan.rows] for name in self._vertex_columns or {}
        }

        # Where each of this batch's chunks resumes: fragment and row
        # numbers are chunk-local, so they continue from earlier batches.
        ids = np.empty(len(plan.chunk_keys), dtype=np.int64)
        for c, key in enumerate(plan.chunk_keys.tolist()):
            key = tuple(key)
            idx = self._chunk_ids.get(key)
            if idx is None:
                idx = self._chunk_ids[key] = len(self._chunk_keys)
                self._chunk_keys.append(key)
                self._chunk_frags.append(0)
                self._chunk_rows.append(0)
            ids[c] = idx
        frag_base = np.asarray(self._chunk_frags, dtype=np.int64)[ids]
        row_base = np.asarray(self._chunk_rows, dtype=np.int64)[ids]
        # Each fragment's chunk, as an index into plan.chunk_keys.
        uniq, inverse = np.unique(plan.seg_key, axis=0, return_inverse=True)
        position = {tuple(k): c for c, k in enumerate(plan.chunk_keys.tolist())}
        seg_chunk = np.fromiter(
            (position[tuple(k)] for k in uniq.tolist()), dtype=np.int64, count=len(uniq),
        )[np.asarray(inverse).reshape(-1)]
        frag = plan.frag + frag_base[seg_chunk]
        first = plan.first + row_base[seg_chunk]

        chunk_rows = plan.chunk_rows.tolist()
        chunk_frags = plan.chunk_frags.tolist()
        for c, idx in enumerate(ids.tolist()):
            r0, r1 = chunk_rows[c], chunk_rows[c + 1]
            f0, f1 = chunk_frags[c], chunk_frags[c + 1]
            self._write(f"c{idx}.v", chunk_verts[r0:r1])
            self._write(f"c{idx}.r", plan.sorted_len[f0:f1])
            for j, name in enumerate(vertex_rows):
                self._write(f"c{idx}.a{j}", vertex_rows[name][r0:r1])
            self._chunk_frags[idx] += f1 - f0
            self._chunk_rows[idx] += r1 - r0

        self._write("seg_key", plan.seg_key.astype(np.int64))
        self._write("seg_frag", frag.astype(np.int64))
        self._write(
            "counts", np.bincount(plan.seg_poly, minlength=len(lens)).astype(np.int64),
        )
        # Bridges join consecutive fragments of one polyline; a polyline
        # never spans batches, so every bridge is inside this one.
        bridge = np.flatnonzero(plan.seg_poly[1:] == plan.seg_poly[:-1])
        if len(bridge):
            self._write(
                "bridge_chunks",
                np.stack([plan.seg_key[bridge], plan.seg_key[bridge + 1]], axis=1)
                .astype(np.int64),
            )
            self._write(
                "bridge_rows",
                np.stack(
                    [first[bridge] + plan.seg_len[bridge] - 1, first[bridge + 1]],
                    axis=1,
                ).astype(np.int64),
            )

    # ---------------- spool ----------------

    def _write(self, name: str, arr: npt.NDArray) -> None:
        with open(self._spool / name, "ab") as f:
            f.write(np.ascontiguousarray(arr).tobytes())

    def _read(
        self, name: str, dtype: np.dtype | type, tail: tuple[int, ...] = (),
    ) -> npt.NDArray:
        path = self._spool / name
        if not path.exists():
            return np.empty((0, *tail), dtype=dtype)
        return np.fromfile(path, dtype=dtype).reshape(-1, *tail)

    def _chunks(
        self, order: npt.NDArray[np.int64],
    ) -> Iterator[tuple[ChunkCoords, npt.NDArray, npt.NDArray, dict[str, npt.NDArray]]]:
        ndim = self._ndim or 0
        for idx in order.tolist():
            yield (
                self._chunk_keys[idx],
                self._read(f"c{idx}.v", self._np_dtype, (ndim,)),
                self._read(f"c{idx}.r", np.int64),
                {
                    name: self._read(f"c{idx}.a{j}", col.dtype, col.tail)
                    for j, (name, col) in enumerate((self._vertex_columns or {}).items())
                },
            )

    # ---------------- finishing ----------------

    def close(self) -> dict[str, Any]:
        """Write level 0 from everything appended, and remove the spool.

        Returns:
            The summary :func:`write_polylines` returns.

        Raises:
            ArrayError: If nothing was appended.
        """
        if self._summary is not None:
            return self._summary
        self._require_open()
        try:
            if self._n_polylines == 0:
                raise ArrayError("Cannot write empty polyline list")
            summary = self._finish()
        finally:
            self._closed = True
            shutil.rmtree(self._spool, ignore_errors=True)
        self._summary = summary
        if self._on_close is not None:
            self._on_close(summary)
        return summary

    def abort(self) -> None:
        """Discard everything appended.  The store is left as it was."""
        self._closed = True
        shutil.rmtree(self._spool, ignore_errors=True)

    def _finish(self) -> dict[str, Any]:
        ndim = int(self._ndim or len(self._chunk_shape))
        root_meta = _ensure_root_metadata_for_write(
            self._root,
            inferred_ndim=ndim,
            geometry_type=self._geometry_type,
            base_bin_shape=self._bin_shape,
            links_convention=LINKS_IMPLICIT_SEQUENTIAL,
            object_index_convention=OBJIDX_STANDARD,
            cross_chunk_strategy=CROSS_CHUNK_EXPLICIT,
        )
        if self._lo is None or self._hi is None:
            raise ArrayError("Cannot compute bounds of empty positions")
        counts = self._read("counts", np.int64)
        manifest_offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(counts, out=manifest_offsets[1:])
        keys = np.asarray(self._chunk_keys, dtype=np.int64).reshape(-1, ndim)
        object_attributes = {
            name: self._read(f"o{j}", col.dtype, col.tail)
            for j, (name, col) in enumerate((self._object_columns or {}).items())
        }
        return _write_polyline_level(
            self._root,
            ndim=ndim,
            axes=root_meta.spatial_index_dims,
            dtype=self._dtype,
            total_vertices=self._n_vertices,
            n_polylines=self._n_polylines,
            chunks=self._chunks(_chunk_order(keys)),
            n_chunks=len(self._chunk_keys),
            seg_key=self._read("seg_key", np.int64, (ndim,)),
            seg_frag=self._read("seg_frag", np.int64),
            manifest_offsets=manifest_offsets,
            bridge_chunks=self._read("bridge_chunks", np.int64, (2, ndim)),
            bridge_rows=self._read("bridge_rows", np.int64, (2,)),
            vertex_attr_dtypes={
                name: col.dtype for name, col in (self._vertex_columns or {}).items()
            },
            object_attributes=object_attributes or None,
            fragment_attributes=None,
            groups=self._groups or None,
            group_attributes=self._group_attributes,
            chunk_by_attribute=None,
            attr_bin_values=None,
            idx_ndim=ndim,
            compressor=self._compressor,
            shard_shape=self._shard_shape,
            bounds_list=(self._lo.tolist(), self._hi.tolist()),
            chunk_shape=self._chunk_shape,
        )

    def _require_open(self) -> None:
        if self._closed:
            raise ArrayError("this PolylineWriter is closed")

    def __enter__(self) -> PolylineWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self.abort()
        elif not self._closed:
            self.close()

    def __del__(self) -> None:
        # A writer dropped without close() must not leave its spool behind.
        spool = getattr(self, "_spool", None)
        if spool is not None and not getattr(self, "_closed", True):
            shutil.rmtree(spool, ignore_errors=True)

    @property
    def polyline_count(self) -> int:
        """Polylines appended so far."""
        return self._n_polylines

    @property
    def vertex_count(self) -> int:
        """Vertices appended so far."""
        return self._n_vertices
