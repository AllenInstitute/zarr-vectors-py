"""Device-side decode for :func:`zarr_vectors.core.cells.read_cells`.

A device read fetches the cells' stored bytes (:mod:`~zarr_vectors.gpu._fetch`),
checks and decompresses zstd frames in one batch (:mod:`~zarr_vectors.gpu._codecs`),
unframes every vlen frame in one kernel and gathers the payloads into the
output buffer, with no host copy of the data. The result equals the host
path's :class:`~zarr_vectors.core.cells.CellColumn` element for element, and
a cell that fails a check is reported as the host path would and reads empty.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cupy as cp
import numpy as np

from zarr_vectors.gpu import _codecs, _fetch, _kernels

if TYPE_CHECKING:  # pragma: no cover
    from zarr_vectors.core.cells import _Layout
    from zarr_vectors.core.group import Group


@dataclass
class Payloads:
    """One array's decoded cell payloads, by unique chunk key."""

    index: dict[str, int]          # chunk key -> row in the arrays below
    ptrs: np.ndarray               # (U,) uint64 device addresses, on the host
    lengths: np.ndarray            # (U,) int64 payload bytes
    errors: dict[str, str]         # chunk key -> reason
    keepalive: list[Any] = field(default_factory=list)
    path: str = ""                 # how the stored bytes were read (RawCells.path)
    stored_bytes: int = 0          # stored bytes read, before decompression

    def length(self, key: str) -> int:
        i = self.index.get(key)
        return 0 if i is None else int(self.lengths[i])


def supports(
    level_group: Group, name: str, lay: _Layout | None, *, zstd: bool,
) -> _fetch.CellSource | None:
    """The array's cell source, if its cells can be decoded on the device.

    ``zstd`` admits zstd-compressed arrays (nvCOMP); callers set it only
    for ``decode="device"`` (see :mod:`zarr_vectors.gpu._codecs`).
    """
    if lay is not None and not lay.dtype.isnative:
        return None
    if level_group._split_segment(name) is not None:
        return None  # one segment of a packed links cell: taken apart on the host
    node = level_group._sharded_chunk_array(name)
    src = _fetch.cell_source(name, node)
    if src is None or (src.zstd and (not zstd or _codecs.nvcomp() is None)):
        return None
    return src


def fetch_payloads(
    items: list[tuple[_fetch.CellSource, list[str], np.ndarray, bool]],
    *,
    io: _fetch.IO = "auto",
    seconds: dict[str, float] | None = None,
) -> list[Payloads]:
    """Fetch, decompress and unframe many arrays' cells as one job.

    ``items`` is ``[(source, chunk_keys, chunk_coords, ragged), ...]``;
    ``ragged`` marks a ragged links array. ``seconds``, if given, gains the
    time spent fetching (``fetch``) and decoding (``decode``).
    """
    t0 = time.perf_counter()
    requests = []
    for src, keys, coords, _ in items:
        cells = np.asarray(coords, dtype=np.int64).reshape(len(keys), len(src.shape))
        if src.origin is not None:
            cells = cells - np.asarray(src.origin, dtype=np.int64)
        requests.append((src, cells))
    raws = _fetch.fetch_many(requests, io=io)
    t1 = time.perf_counter()

    # One flat table of every cell of every array.
    counts = [len(keys) for _, keys, _, _ in items]
    bounds = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    total = int(bounds[-1])
    ptrs = np.zeros(total, dtype=np.uint64)
    sizes = np.zeros(total, dtype=np.int64)
    zstd = np.zeros(total, dtype=bool)
    ragged = np.zeros(total, dtype=np.uint8)
    errors: dict[int, str] = {}
    keepalive: list[Any] = []
    for r, ((src, _, _, is_ragged), raw) in enumerate(zip(items, raws)):
        lo, hi = int(bounds[r]), int(bounds[r + 1])
        keepalive.append(raw.data)
        base = int(raw.data.data.ptr) if raw.data.size else 0
        size = raw.sizes.copy()
        for i, message in raw.errors.items():
            errors[lo + i] = message
            size[i] = 0
        sizes[lo:hi] = size
        ptrs[lo:hi] = np.where(size > 0, base + raw.starts, 0).astype(np.uint64)
        zstd[lo:hi] = src.zstd
        ragged[lo:hi] = is_ragged

    live = np.flatnonzero(zstd & (sizes > 0))
    if live.size:
        decoded, bad = _codecs.decode_frames(ptrs[live], sizes[live])
        keepalive.append(decoded)
        for j, message in bad.items():
            errors[int(live[j])] = message
        for j, out in enumerate(decoded):
            if out is not None:
                ptrs[live[j]] = _codecs.device_pointer(out)
                sizes[live[j]] = _codecs.device_nbytes(out)
    for i in errors:
        ptrs[i], sizes[i] = 0, 0

    payload, lengths, status = _kernels.unframe(cp.asarray(ptrs), cp.asarray(sizes), ragged)
    for i in np.flatnonzero(status).tolist():
        errors[i] = _kernels.UNFRAME_ERRORS[int(status[i])]
    lengths = np.where(status == 0, lengths, 0)
    for i in errors:
        lengths[i] = 0

    out = []
    for r, (_, keys, _, _) in enumerate(items):
        lo, hi = int(bounds[r]), int(bounds[r + 1])
        out.append(Payloads(
            index={k: i for i, k in enumerate(keys)},
            ptrs=payload[lo:hi],
            lengths=lengths[lo:hi],
            errors={keys[i - lo]: m for i, m in errors.items() if lo <= i < hi},
            keepalive=keepalive,
            path=raws[r].path,
            stored_bytes=int(raws[r].sizes.sum()),
        ))
    if seconds is not None:
        seconds["fetch"] = seconds.get("fetch", 0.0) + (t1 - t0)
        seconds["decode"] = seconds.get("decode", 0.0) + (time.perf_counter() - t1)
    return out


def column(
    name: str,
    payloads: Payloads,
    keys: list[str],
    lay: _Layout,
    vertex_rows: dict[str, int],
    on_error: str,
    errors: list[Any],
) -> Any:
    """The array's :class:`CellColumn` over ``keys``, in request order."""
    from zarr_vectors.core.cells import CellColumn, CellReadError
    from zarr_vectors.exceptions import ArrayError

    itemsize = lay.dtype.itemsize
    n = len(keys)
    lengths = np.array([payloads.length(k) for k in keys], dtype=np.int64)
    bad = np.zeros(n, dtype=bool)

    def fail(i: int, message: str) -> None:
        if on_error == "raise":
            raise ArrayError(f"{lay.kind} cell {keys[i]}: {message}")
        errors.append(CellReadError(name, keys[i], f"ArrayError: {message}"))
        bad[i] = True

    if lay.kind == "links":
        tail: tuple[int, ...] = (lay.ncols,)
    elif lay.row_shape is None:
        # Width is whatever divides each cell against its vertex rows.
        widths = set()
        for i, key in enumerate(keys):
            elems = lengths[i] // itemsize
            if lengths[i] % itemsize:
                fail(i, f"{lengths[i]} bytes are not whole {lay.dtype} elements")
                continue
            if elems == 0:
                continue
            rows = vertex_rows.get(key, 0)
            if not rows or elems % rows:
                fail(i, f"{elems} attribute elements do not divide into this "
                        f"cell's {rows} vertex rows")
                continue
            widths.add(int(elems // rows))
        if len(widths) > 1:
            raise ArrayError(f"cells disagree on attribute width: {sorted(widths)}")
        tail = (widths.pop() if widths else 1,)
    else:
        tail = lay.row_shape
    row_bytes = itemsize * int(np.prod(tail, dtype=np.int64))
    uneven = (lengths % row_bytes != 0) & ~bad
    for i in np.flatnonzero(uneven).tolist():
        fail(i, f"{lengths[i]} bytes do not divide into rows of {row_bytes} bytes")
    lengths = np.where(bad, 0, lengths)

    counts = lengths // row_bytes
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    dest = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    ptrs = np.zeros(n, dtype=np.uint64)
    for i, key in enumerate(keys):
        j = payloads.index.get(key)
        if j is not None and lengths[i]:
            ptrs[i] = payloads.ptrs[j]
    out = _kernels.gather(cp.asarray(ptrs), lengths, dest, int(lengths.sum()))
    data = out.view(lay.dtype).reshape(-1, *tail)
    if lay.kind == "links":
        data = data.astype(cp.int64, copy=False)
    return CellColumn(data=data, offsets=cp.asarray(offsets), _host_offsets=offsets)


def fragment_column(
    name: str,
    payloads: Payloads,
    keys: list[str],
    on_error: str,
    errors: list[Any],
) -> Any:
    """The fragment indices of the cells ``keys`` as a :class:`FragmentColumn`.

    The device form of ``cells._fragment_column``: each ZVFG blob
    (:mod:`zarr_vectors.encoding.fragments`) is checked by one thread, then
    every fragment is decoded by its own, and the explicit indices are
    gathered cell by cell. A malformed blob is reported with the host's
    message and reads as no fragments.
    """
    from zarr_vectors.core.cells import CellReadError, FragmentColumn
    from zarr_vectors.encoding.fragments import fragment_index_problem
    from zarr_vectors.exceptions import ArrayError

    head, status = _kernels.fragment_headers(
        cp.asarray(payloads.ptrs, dtype=cp.uint64),
        cp.asarray(payloads.lengths, dtype=cp.int64),
    )
    good = status == 0
    for key in dict.fromkeys(keys):
        j = payloads.index.get(key)
        if j is None or good[j]:
            continue
        magic, version, flags, f, r, _ = (int(v) for v in head[j])
        message = fragment_index_problem(
            int(status[j]), nbytes=int(payloads.lengths[j]), magic=magic,
            version=version, flags=flags, num_fragments=f, num_ranges=r,
        )
        if on_error == "raise":
            raise ArrayError(message)
        errors.append(CellReadError(name, key, f"ArrayError: {message}"))

    rows = np.array([payloads.index.get(k, -1) for k in keys], dtype=np.int64)
    live = rows >= 0
    if not len(head):
        head, good = np.zeros((1, 6), dtype=np.int64), np.zeros(1, dtype=bool)
    live[live] = good[rows[live]]
    pick = np.where(live, rows, 0)
    num = np.where(live, head[pick, 3], 0)
    num_ranges = np.where(live, head[pick, 4], 0)
    total = np.where(live, head[pick, 5], 0)
    base = np.where(live, payloads.ptrs[pick], 0).astype(np.uint64)
    # Section addresses, per the v1 layout.
    bitmap = base + np.uint64(16)
    table = bitmap + (((num + 7) // 8 + 7) & ~7).astype(np.uint64)
    offsets = table + (16 * num_ranges).astype(np.uint64)
    indices = offsets + (4 * (num - num_ranges + 1)).astype(np.uint64)

    first = np.concatenate([[0], np.cumsum(num)]).astype(np.int64)
    starts, counts, index_counts = _kernels.fragment_rows(
        cp.asarray(first), cp.asarray(bitmap), cp.asarray(table), cp.asarray(offsets),
        int(first[-1]),
    )
    index_offsets = cp.concatenate([
        cp.zeros(1, dtype=cp.int64), cp.cumsum(index_counts, dtype=cp.int64),
    ])
    nbytes = 8 * total
    dest = np.concatenate([[0], np.cumsum(nbytes)[:-1]]).astype(np.int64)
    flat = _kernels.gather(
        cp.asarray(np.where(nbytes > 0, indices, 0).astype(np.uint64)),
        nbytes, dest, int(nbytes.sum()),
    )
    return FragmentColumn(
        cell_offsets=cp.asarray(first),
        starts=starts,
        counts=counts,
        index_offsets=index_offsets,
        indices=flat.view(cp.int64),
    )
