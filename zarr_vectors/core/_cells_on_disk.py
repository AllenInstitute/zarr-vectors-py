"""Where a per-chunk array's cells are stored, and reading them raw.

Locates each cell's *stored* bytes (a file, or a byte range of a shard given
by that shard's index, read once) and reads many in one pooled pass, opening
each file once. Used by the host prefetch (:mod:`zarr_vectors.core._batch_reader`)
and the device reader (:mod:`zarr_vectors.gpu._fetch`). :func:`cell_source`
returns None for any layout it does not positively recognise (codec, chunk
shape, key encoding, shard index codec); the caller then reads through zarr.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from zarr_vectors.core import convention as _zvc
from zarr_vectors.core._concurrency import gather
from zarr_vectors.core._zarr_compat import async_array

# Windows has no os.pread, and os.open there defaults to text mode.
_O_READ = os.O_RDONLY | getattr(os, "O_BINARY", 0)


def _pread(fd: int, size: int, offset: int) -> bytes:
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    parts = []
    while size > 0 and (part := os.read(fd, size)):
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


_EMPTY = np.uint64(2**64 - 1)


@dataclass(frozen=True)
class CellSource:
    """Where one array's cells are stored, and how they are encoded."""

    name: str
    store: Any
    path: str                              # the array's key prefix in the store
    shape: tuple[int, ...]                 # the array's shape, in cells
    origin: tuple[int, ...] | None         # chunk coords of cell 0
    shard_shape: tuple[int, ...] | None    # cells per shard; None: unsharded
    index_at_end: bool
    index_crc: bool
    zstd: bool
    metadata: Any                          # for encode_chunk_key
    local_root: str | None                 # filesystem root of a LocalStore
    index_format: str = "dense"            # "dense" (sharding_indexed) or "zarr_octree"


def cell_source(name: str, node: Any, *, any_codecs: bool = False) -> CellSource | None:
    """How to fetch ``node``'s cells undecoded, or None to leave them to zarr.

    ``any_codecs`` accepts any byte codecs a host decode can run (those
    with a synchronous decoder), rather than only none or zstd, which is
    what the device can decode.
    """
    import zarr

    if not isinstance(node, zarr.Array):
        return None
    meta = node.metadata
    if getattr(meta, "zarr_format", None) != 3 or getattr(meta, "storage_transformers", ()):
        return None
    if meta.chunk_key_encoding.to_dict().get("name") not in ("default", "v2"):
        return None
    grid = getattr(meta.chunk_grid, "chunk_shape", None)
    if grid is None:
        return None
    codecs = tuple(meta.codecs)
    shard_shape: tuple[int, ...] | None = None
    index_at_end, index_crc = True, False
    index_format = "dense"
    if len(codecs) == 1 and type(codecs[0]).__name__ == "OctreeShardingCodec":
        # zarr-octree's sharding: a sparse index at the end, read as dense rows.
        shard = codecs[0]
        if any(int(c) != 1 for c in shard.chunk_shape):
            return None
        shard_shape = tuple(int(c) for c in grid)
        index_format = "zarr_octree"
        codecs = tuple(shard.codecs)
    elif len(codecs) == 1 and type(codecs[0]).__name__ == "ShardingCodec":
        shard = codecs[0]
        if any(int(c) != 1 for c in shard.chunk_shape):
            return None
        shard_shape = tuple(int(c) for c in grid)
        names = [type(c).__name__ for c in shard.index_codecs]
        if names not in (["BytesCodec"], ["BytesCodec", "Crc32cCodec"]):
            return None
        endian = getattr(shard.index_codecs[0], "endian", None)
        if endian is not None and getattr(endian, "value", endian) != "little":
            return None
        index_crc = len(names) == 2
        index_at_end = getattr(shard.index_location, "value", shard.index_location) == "end"
        codecs = tuple(shard.codecs)
    elif any(int(c) != 1 for c in grid):
        return None
    if not codecs or type(codecs[0]).__name__ != "VLenBytesCodec":
        return None
    # The octree marker codec is the identity on bytes: skip it.
    byte_codecs = [c for c in codecs[1:] if type(c).__name__ != "OctreeChunksMarker"]
    rest = [type(c).__name__ for c in byte_codecs]
    if any_codecs:
        if not all(hasattr(c, "_decode_sync") for c in byte_codecs):
            return None
    elif rest not in ([], ["ZstdCodec"]):
        return None
    store = node.store_path.store
    origin = _zvc.get_field(node.attrs, "chunk_grid_origin")
    return CellSource(
        name=name,
        store=store,
        path=node.store_path.path,
        shape=tuple(int(s) for s in meta.shape),
        origin=tuple(int(o) for o in origin) if origin else None,
        shard_shape=shard_shape,
        index_at_end=index_at_end,
        index_crc=index_crc,
        zstd=rest == ["ZstdCodec"],
        metadata=meta,
        local_root=str(store.root) if type(store).__name__ == "LocalStore" else None,
        index_format=index_format,
    )


# --------------------------------------------------------------------
# Locating cells


def _key(src: CellSource, coords: tuple[int, ...]) -> str:
    key = src.metadata.encode_chunk_key(coords)
    return f"{src.path}/{key}" if src.path else key


@dataclass
class _Range:
    key: str
    offset: int
    size: int      # -1: the whole object (unsharded)
    run: int = -1  # the zarr-octree run holding the cell; -1: none


def _index_nbytes(src: CellSource) -> int:
    n = int(np.prod(src.shard_shape))
    return 16 * n + (4 if src.index_crc else 0)


def _parse_index(src: CellSource, raw: bytes | None) -> np.ndarray | None:
    """``(n_inner, 2)`` uint64 (offset, nbytes) rows, or None if absent."""
    if raw is None:
        return None
    n = int(np.prod(src.shard_shape))
    body = raw[: 16 * n]
    if len(body) != 16 * n:
        raise ValueError("shard index is truncated")
    if src.index_crc:
        import google_crc32c

        want = int.from_bytes(raw[16 * n: 16 * n + 4], "little")
        if google_crc32c.value(body) != want:
            raise ValueError("shard index fails its crc32c check")
    return np.frombuffer(body, dtype="<u8").reshape(n, 2)


def _locate(
    src: CellSource, cells: np.ndarray, read_indexes: Any,
) -> tuple[list[_Range | None], dict[int, str]]:
    """The byte range holding each cell (None: nothing stored)."""
    errors: dict[int, str] = {}
    if src.shard_shape is None:
        return [_Range(_key(src, tuple(c)), 0, -1) for c in cells.tolist()], errors
    shard_shape = np.asarray(src.shard_shape, dtype=np.int64)
    shards = cells // shard_shape
    inner = cells % shard_shape
    flat_inner = np.ravel_multi_index(inner.T, src.shard_shape) if len(cells) else inner[:, 0]
    keys = [_key(src, tuple(s)) for s in shards.tolist()]
    indexes = read_indexes(sorted(set(keys)))
    out: list[_Range | None] = []
    for i, (key, j) in enumerate(zip(keys, flat_inner.tolist())):
        index = indexes.get(key)
        if isinstance(index, Exception):
            errors[i] = f"{type(index).__name__}: {index}"
            out.append(None)
            continue
        if index is None:
            out.append(None)
            continue
        offset, nbytes = index[j, 0], index[j, 1]
        if offset == _EMPTY and nbytes == _EMPTY:
            out.append(None)
        else:
            run = int(index[j, 2]) if index.shape[1] > 2 else -1
            out.append(_Range(key, int(offset), int(nbytes), run))
    return out, errors


# --------------------------------------------------------------------
# Reading


#: Files read per pool task. One task per file spends more on futures
#: than on ``open`` for a warm cache; this many keeps every worker busy
#: without that overhead.
_BATCH = 64


def _batched(fn: Any, items: list[Any]) -> list[Any]:
    """``[fn(x) for x in items]``, spread over the shared read pool."""
    from zarr_vectors.core._batch_reader import _PARALLEL_READ_MIN, _read_pool

    if len(items) < _PARALLEL_READ_MIN:
        return [fn(x) for x in items]
    batches = [items[i:i + _BATCH] for i in range(0, len(items), _BATCH)]
    out: list[Any] = []
    for part in _read_pool().map(lambda b: [fn(x) for x in b], batches):
        out.extend(part)
    return out


def _batched_groups(fn: Any, items: list[Any]) -> list[Any]:
    """``fn(batch)`` over consecutive batches of ``items``, pooled, flattened."""
    from zarr_vectors.core._batch_reader import _PARALLEL_READ_MIN, _read_pool

    if len(items) < _PARALLEL_READ_MIN:
        return fn(items)
    batches = [items[i:i + _BATCH] for i in range(0, len(items), _BATCH)]
    out: list[Any] = []
    for part in _read_pool().map(fn, batches):
        out.extend(part)
    return out


def _file(src: CellSource, key: str) -> str:
    return os.path.join(src.local_root or "", *key.split("/"))


def _read_ranges(items: list[tuple[str, int, int]]) -> list[bytes | None | Exception]:
    """``size`` bytes of ``path`` at ``offset`` for each item (``size < 0``:
    the whole file), opening each file once however many ranges it holds."""
    out: list[bytes | None | Exception] = []
    fds: dict[str, int | None] = {}
    try:
        for path, offset, size in items:
            if path not in fds:
                try:
                    fds[path] = os.open(path, _O_READ)
                except FileNotFoundError:
                    fds[path] = None
                except Exception as exc:  # noqa: BLE001 - reported per cell
                    out.append(exc)
                    fds[path] = None
                    continue
            fd = fds[path]
            if fd is None:
                out.append(None)
                continue
            try:
                if size < 0:
                    size = os.fstat(fd).st_size
                data = _pread(fd, size, offset)
            except Exception as exc:  # noqa: BLE001 - reported per cell
                out.append(exc)
                continue
            out.append(data if len(data) == size else ValueError("short read"))
    finally:
        for fd in fds.values():
            if fd is not None:
                os.close(fd)
    return out


#: Longest first read of a zarr-octree shard's index; a longer index takes a
#: second read.  Real indexes are about 1 kB, far under the codec's bound.
_OCTREE_INDEX_GUESS = 16 << 10


def _octree_index_guess(shard_shape: tuple[int, ...]) -> int:
    from zarr_octree.codec import index_read_nbytes

    return min(index_read_nbytes(shard_shape), _OCTREE_INDEX_GUESS)


def _read_octree_index(src: CellSource, path: str) -> Any:
    """A zarr-octree shard's sparse index as dense rows plus each cell's run:
    one tail read, a second if it is larger."""
    from zarr_octree.codec import dense_rows, index_tail_nbytes

    with open(path, "rb") as fh:
        size = fh.seek(0, os.SEEK_END)
        n = min(size, _octree_index_guess(src.shard_shape))
        fh.seek(size - n)
        tail = fh.read(n)
        need = index_tail_nbytes(tail)
        if need > len(tail):
            fh.seek(size - need)
            tail = fh.read(need)
    return dense_rows(tail, src.shard_shape, runs=True)


def _read_index(item: tuple[CellSource, str]) -> Any:
    src, path = item
    if src.index_format == "zarr_octree":
        try:
            return _read_octree_index(src, path)
        except FileNotFoundError:
            return None
        except Exception as exc:  # noqa: BLE001 - reported per cell
            return exc
    try:
        with open(path, "rb") as fh:
            n = _index_nbytes(src)
            if src.index_at_end:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                if size < n:
                    raise ValueError("shard is shorter than its index")
                fh.seek(size - n)
            return _parse_index(src, fh.read(n))
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 - reported per cell
        return exc


def locate_local(
    requests: list[tuple[CellSource, np.ndarray]],
) -> tuple[list[tuple[int, int, str, int, int]], list[dict[int, str]]]:
    """Where every requested cell of every local array is stored; see :func:`_locate_local`."""
    flat, errors_of = _locate_local(requests)
    return [f[:5] for f in flat], errors_of


def _locate_local(
    requests: list[tuple[CellSource, np.ndarray]],
) -> tuple[list[tuple[int, int, str, int, int, int]], list[dict[int, str]]]:
    """Where every requested cell of every local array is stored.

    ``requests`` pairs each array with ``(C, K)`` cell indices into it.
    Every shard index the cells need is read once, in one pooled pass.
    Returns the stored ranges as ``(request, cell, path, offset, size, run)``
    rows (``size < 0``: the whole file; ``run`` -1 but in a zarr-octree
    shard), sorted by file so a batch opens
    each shard once, and per-request errors keyed by cell. A cell with
    nothing stored has no row.
    """
    wanted: dict[tuple[int, str], None] = {}
    plans = []
    for r, (src, cells) in enumerate(requests):
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, len(src.shape))
        plans.append(cells)
        if src.shard_shape is not None and len(cells):
            shards = cells // np.asarray(src.shard_shape, dtype=np.int64)
            for s in shards.tolist():
                wanted[(r, _key(src, tuple(s)))] = None
    index_keys = list(wanted)
    indexes = dict(zip(index_keys, _batched(
        _read_index, [(requests[r][0], _file(requests[r][0], k)) for r, k in index_keys],
    )))
    by_request: list[dict[str, Any]] = [{} for _ in requests]
    for (r, key), index in indexes.items():
        by_request[r][key] = index
    flat: list[tuple[int, int, str, int, int, int]] = []
    errors_of: list[dict[int, str]] = []
    for r, ((src, _), cells, mine) in enumerate(zip(requests, plans, by_request)):
        ranges, errors = _locate(src, cells, lambda _keys, mine=mine: mine)
        errors_of.append(dict(errors))
        for i, rng in enumerate(ranges):
            if rng is not None:
                flat.append((r, i, _file(src, rng.key), rng.offset, rng.size, rng.run))
    flat.sort(key=lambda f: (f[2], f[3]))
    return flat, errors_of


def read_local(
    requests: list[tuple[CellSource, np.ndarray]],
) -> list[list[bytes | None | Exception]]:
    """The stored bytes of every requested cell, per request, in cell order.

    ``None`` is a cell with nothing stored; an exception is a cell whose
    location or bytes could not be read.
    """
    return read_cells(requests)


def _coalescing(src: CellSource | None = None) -> tuple[str, int, int]:
    """``ZARR_VECTORS_COALESCE``: how neighbouring cells of a shard of ``src``
    share a read when that array is read by the optimised reader (see
    ``_batch_reader.shard_reader_for``: under the default ``auto``, every
    array); an array read by the standard reader reads one range per cell.

    ``auto`` (the default): as ``gap:65536:1048576``, except that in a
    zarr-octree shard the wanted cells of one run always share a read and
    whole runs are what the gap and span rule joins.  ``runs``: by run in
    zarr-octree shards, one range per cell elsewhere.  ``none``: one range
    per cell everywhere.  ``gap:<bytes>:<span>``: any shard's cells in offset
    order share a range while the gap to the next is at most ``bytes`` and
    the range at most ``span``.
    """
    from zarr_vectors.core._batch_reader import shard_reader_for

    if shard_reader_for(src) != "optimised":  # the standard reader: one range per cell, as always
        return "none", 0, 0
    mode = os.environ.get("ZARR_VECTORS_COALESCE", "auto")
    if mode == "auto":
        return "auto", _AUTO_GAP, _AUTO_SPAN
    if mode.startswith("gap:"):
        _, gap, span = mode.split(":")
        return "gap", int(gap), int(span)
    if mode not in ("runs", "none"):
        raise ValueError(
            f"ZARR_VECTORS_COALESCE={mode!r}: expected auto, runs, none or gap:<bytes>:<span>"
        )
    return mode, 0, 0


_AUTO_GAP, _AUTO_SPAN = 64 << 10, 1 << 20


def _spans(
    rows: list[tuple[int, Any, int, int, int, tuple[str, int, int]]],
) -> list[tuple[int, int, list[int]]]:
    """Group ``rows`` -- (row id, object, offset, size, run, :func:`_coalescing`),
    sorted by object then offset -- into ``(start, stop, row ids)`` reads."""
    # The cells that stay together whatever their span: those of one run.
    units: list[tuple[Any, int, int, list[int], str, int, int]] = []
    prev_obj, prev_run = None, -1
    for row, obj, off, size, run, (mode, gap, span) in rows:
        if (
            units and size >= 0 and obj == prev_obj
            and mode in ("runs", "auto") and run >= 0 and run == prev_run
        ):
            _, lo, hi, members, *_rest = units[-1]
            units[-1] = (obj, lo, max(hi, off + size), members + [row], mode, gap, span)
        else:
            units.append((obj, off, off + size, [row], mode, gap, span))
        prev_obj, prev_run = obj, run
    out: list[tuple[int, int, list[int]]] = []
    prev_obj = None
    for obj, off, end, members, mode, gap, span in units:
        if out and obj == prev_obj and end >= off and mode in ("gap", "auto"):
            lo, hi, joined = out[-1]
            if off - hi <= gap and end - lo <= span:
                out[-1] = (lo, max(hi, end), joined + members)
                continue
        out.append((off, end, members))
        prev_obj = obj
    return out


def read_cells(
    requests: list[tuple[CellSource, np.ndarray]],
) -> list[list[bytes | None | Exception]]:
    """:func:`read_local` for local and store-backed arrays alike.

    Each shard's index is read once (pooled from files, gathered from a
    store), then the cells' ranges, coalesced per :func:`_coalescing` of
    each array -- decided once per array, so one batch may coalesce one
    array's cells and read another's one range per cell.
    """
    out: list[list[Any]] = [
        [None] * int(np.asarray(cells).reshape(-1, len(src.shape)).shape[0])
        for src, cells in requests
    ]
    local = [r for r, (src, _) in enumerate(requests) if src.local_root is not None]
    rows: list[
        tuple[int, int, Any, str, int, int, int]
    ] = []  # request, cell, store, where, offset, size, run
    if local:
        flat, errors_of = _locate_local([requests[r] for r in local])
        for r, errors in zip(local, errors_of):
            for i, message in errors.items():
                out[r][i] = ValueError(message)
        rows += [(local[lr], i, None, path, off, size, run) for lr, i, path, off, size, run in flat]
    indexes = _prefetch_indexes(requests)
    for r, (src, cells) in enumerate(requests):
        if src.local_root is not None:
            continue
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, len(src.shape))
        ranges, errors = _locate(src, cells, lambda keys, src=src, got=indexes.get(r): (
            dict(zip(keys, read_indexes(src, keys))) if got is None else {k: got[k] for k in keys}
        ))
        for i, message in errors.items():
            out[r][i] = ValueError(message)
        rows += [
            (r, i, src.store, rng.key, rng.offset, rng.size, rng.run)
            for i, rng in enumerate(ranges)
            if rng is not None
        ]
    rows.sort(key=lambda f: (id(f[2]), f[3], f[4]))
    how = [_coalescing(src) for src, _ in requests]
    spans = _spans([(j, (id(f[2]), f[3]), f[4], f[5], f[6], how[f[0]]) for j, f in enumerate(rows)])
    on_disk = [s for s in spans if rows[s[2][0]][2] is None]
    in_store = [s for s in spans if rows[s[2][0]][2] is not None]
    blobs = _batched_groups(_read_ranges, [(rows[m[0]][3], lo, hi - lo) for lo, hi, m in on_disk])
    by_store: dict[int, list[int]] = {}
    for k, (_, _, m) in enumerate(in_store):
        by_store.setdefault(id(rows[m[0]][2]), []).append(k)
    store_blobs: list[Any] = [None] * len(in_store)
    if in_store:
        from zarr.abc.store import RangeByteRequest

        for ks in by_store.values():
            store = rows[in_store[ks[0]][2][0]][2]
            got = _store_get_many(
                store,
                [
                    (
                        rows[in_store[k][2][0]][3],
                        RangeByteRequest(in_store[k][0], in_store[k][1])
                        if in_store[k][1] >= in_store[k][0]
                        else None,
                    )
                    for k in ks
                ],
            )
            for k, g in zip(ks, got):
                store_blobs[k] = g
    for (lo, hi, members), blob in zip(on_disk + in_store, blobs + store_blobs):
        for j in members:
            r, i, _, _, off, size, _ = rows[j]
            if blob is None or isinstance(blob, Exception):
                out[r][i] = blob
            elif size < 0:
                out[r][i] = blob
            else:
                part = blob[off - lo: off - lo + size]
                out[r][i] = part if len(part) == size else ValueError("short read")
    return out


def _prefetch_indexes(
    requests: list[tuple[CellSource, np.ndarray]],
) -> dict[int, dict[str, Any]]:
    """The shard indexes every store-backed request needs, read in one round:
    ``{request: {shard key: index}}``, empty when at most one array reads any."""
    wanted: list[tuple[int, CellSource, list[str]]] = []
    for r, (src, cells) in enumerate(requests):
        if src.local_root is not None or src.shard_shape is None:
            continue
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, len(src.shape))
        shards = cells // np.asarray(src.shard_shape, dtype=np.int64)
        wanted.append((r, src, sorted({_key(src, tuple(s)) for s in shards.tolist()})))
    if len(wanted) < 2:
        return {}
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(len(wanted)) as pool:
        got = list(pool.map(lambda w: dict(zip(w[2], read_indexes(w[1], w[2]))), wanted))
    return {r: g for (r, _, _), g in zip(wanted, got)}
def _span_starts(
    src: CellSource, shard: np.ndarray, off: np.ndarray, end: np.ndarray, run: np.ndarray | None,
) -> np.ndarray:
    """Which stored cells (sorted by shard, then offset) start a read, as
    :func:`_spans` groups them under :func:`_coalescing` of ``src``, but
    vectorised; a gap is measured from the previous cells' furthest end."""
    mode, gap, span = _coalescing(src)
    new = np.ones(len(off), dtype=bool)
    if mode == "none" or not len(off):
        return new
    if mode in ("runs", "auto") and run is not None:  # zarr-octree: by run
        new[1:] = (shard[1:] != shard[:-1]) | (run[1:] != run[:-1])
    if mode == "runs":
        return new
    # What the gap and span rule joins: whole runs, else single cells.
    first = np.flatnonzero(new)
    shard, off = shard[first], off[first]
    end = np.maximum.reduceat(end, first)
    joins = np.ones(len(first), dtype=bool)
    # The furthest end so far, within each shard: lifted by shard so a
    # running maximum does not carry over from one shard to the next.
    lift = shard * (int(end.max()) + 1)
    reach = np.maximum.accumulate(end + lift) - lift
    joins[1:] = ~((shard[1:] == shard[:-1]) & (off[1:] - reach[:-1] <= gap))
    starts = np.flatnonzero(joins).tolist() + [len(off)]
    for lo, hi in zip(starts[:-1], starts[1:]):  # then no read longer than span
        if int(reach[hi - 1]) - int(off[lo]) <= span:
            continue
        ends = np.maximum.accumulate(end[lo:hi])
        i = lo
        while i < hi:
            joins[i] = True
            i = max(i + 1, lo + int(np.searchsorted(ends, int(off[i]) + span, side="right")))
    new[:] = False
    new[first[joins]] = True
    return new


def read_cell_spans(
    requests: list[tuple[CellSource, np.ndarray]],
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, Exception]]], list[Any]]:
    """:func:`read_cells` for sharded arrays, with cells located as arrays.

    Same reads and coalesced ranges, but no cell's bytes are cut out of
    their read.  Returns, per request, ``(read, start, stop, errors)`` -- cell ``i``'s stored
    bytes are ``reads[read[i]][start[i]:stop[i]]``; ``read[i]`` -1 is a
    cell with nothing stored, -2 one whose shard index could not be read,
    its error in ``errors[i]`` -- and the ``reads``: bytes, None for an
    object gone since its index was read, or an exception.
    """
    located: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, Exception]]] = []
    on_disk: list[tuple[int, tuple[str, int, int]]] = []
    in_store: dict[int, list[tuple[int, Any, str, int, int]]] = {}
    n_reads = 0
    prefetched = _prefetch_indexes(requests)
    for r, (src, cells) in enumerate(requests):
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, len(src.shape))
        read = np.full(len(cells), -1, dtype=np.int64)
        start = np.zeros(len(cells), dtype=np.int64)
        stop = np.zeros(len(cells), dtype=np.int64)
        errors: dict[int, Exception] = {}
        located.append((read, start, stop, errors))
        if not len(cells):
            continue
        shard_shape = np.asarray(src.shard_shape, dtype=np.int64)
        grid = -(-np.asarray(src.shape, dtype=np.int64) // shard_shape)
        shards, which = np.unique(
            np.ravel_multi_index((cells // shard_shape).T, grid), return_inverse=True,
        )
        inner = np.ravel_multi_index((cells % shard_shape).T, src.shard_shape)
        shard_coords = np.stack(np.unravel_index(shards, grid), axis=1)
        keys = [_key(src, tuple(s)) for s in shard_coords.tolist()]
        if r in prefetched:
            indexes = [prefetched[r][k] for k in keys]
        else:
            indexes = read_indexes(src, keys)
        width = 3 if src.index_format == "zarr_octree" else 2
        rows = np.full((len(cells), width), _EMPTY, dtype=np.uint64)
        bad = np.zeros(len(cells), dtype=bool)
        by_shard = np.argsort(which, kind="stable")
        bounds = np.searchsorted(which[by_shard], np.arange(len(keys) + 1))
        for s, index in enumerate(indexes):  # each shard's cells at once
            mine = by_shard[bounds[s]:bounds[s + 1]]
            if isinstance(index, Exception):
                bad[mine] = True
            elif index is not None:
                rows[mine] = index[inner[mine]]
        for i in np.flatnonzero(bad).tolist():
            index = indexes[which[i]]
            errors[i] = ValueError(f"{type(index).__name__}: {index}")
            read[i] = -2
        stored = np.flatnonzero(~bad & ~((rows[:, 0] == _EMPTY) & (rows[:, 1] == _EMPTY)))
        if not len(stored):
            continue
        stored = stored[np.lexsort((rows[stored, 0], which[stored]))]
        shard, off = which[stored], rows[stored, 0].astype(np.int64)
        end = off + rows[stored, 1].astype(np.int64)
        new = _span_starts(src, shard, off, end, rows[stored, 2] if width == 3 else None)
        firsts = np.flatnonzero(new)
        number = np.cumsum(new) - 1
        lo = off[firsts]
        hi = np.maximum.reduceat(end, firsts)
        read[stored] = n_reads + number
        start[stored] = off - lo[number]
        stop[stored] = end - lo[number]
        for k, (s, a, b) in enumerate(zip(shard[firsts].tolist(), lo.tolist(), hi.tolist())):
            if src.local_root is not None:
                on_disk.append((n_reads + k, (_file(src, keys[s]), a, b - a)))
            else:
                item = (n_reads + k, src.store, keys[s], a, b)
                in_store.setdefault(id(src.store), []).append(item)
        n_reads += len(firsts)
    reads: list[Any] = [None] * n_reads
    for (k, _), blob in zip(on_disk, _batched_groups(_read_ranges, [item for _, item in on_disk])):
        reads[k] = blob
    if in_store:
        from zarr.abc.store import RangeByteRequest

        for items in in_store.values():
            got = _store_get_many(
                items[0][1], [(key, RangeByteRequest(a, b)) for _, _, key, a, b in items],
            )
            for (k, *_), blob in zip(items, got):
                reads[k] = blob
    return located, reads


# --------------------------------------------------------------------
# Presence from shard indexes


#: A stored inner cell this size or smaller is read and decoded before it
#: counts as present: an empty payload can be stored (a writer with
#: ``write_empty_chunks`` on), and encodes in tens of bytes under every
#: codec chain zarr-vectors writes. Anything larger holds a payload.
SMALL_CELL_BYTES = 128


def _store_get_many(store: Any, items: list[tuple[str, Any]]) -> list[bytes | None | Exception]:
    """``store.get(key, byte_range=...)`` for each item, gathered."""
    from zarr_vectors.core._zarr_compat import default_buffer_prototype, sync

    prototype = default_buffer_prototype()

    async def one(key: str, request: Any) -> bytes | None | Exception:
        try:
            buf = await store.get(key, prototype=prototype, byte_range=request)
        except Exception as exc:  # noqa: BLE001 - reported per object
            return exc
        return None if buf is None else buf.to_bytes()

    async def run() -> list[Any]:
        return await gather(one(k, r) for k, r in items)

    return sync(run())


def read_indexes(src: CellSource, keys: list[str]) -> list[np.ndarray | None | Exception]:
    """Each shard's index alone, by one byte-range read of the object.

    The last (or first) ``16 * cells + 4`` bytes, never the cells: from
    the file on a local store (pooled), else through the store's own
    ranged ``get`` -- a suffix request -- gathered. ``None`` for an object
    that is not there; an exception for one too short for its index, or
    failing its checksum.
    """
    if src.local_root is not None:
        return _batched(_read_index, [(src, _file(src, k)) for k in keys])
    from zarr_vectors._query_nodes import keep_shard_index, shard_index

    held = [shard_index(src.store, k) for k in keys]
    missing = [k for k, index in zip(keys, held) if index is None]
    if not missing:
        return held
    got = dict(zip(missing, _fetch_indexes(src, missing)))
    for key, index in got.items():
        if isinstance(index, np.ndarray):
            keep_shard_index(src.store, key, index)
    return [got[k] if index is None else index for k, index in zip(keys, held)]


def _fetch_indexes(src: CellSource, keys: list[str]) -> list[np.ndarray | None | Exception]:
    """:func:`read_indexes` through the store."""
    from zarr.abc.store import RangeByteRequest, SuffixByteRequest

    if src.index_format == "zarr_octree":
        from zarr_octree.codec import dense_rows, index_tail_nbytes

        guess = SuffixByteRequest(_octree_index_guess(src.shard_shape))
        tails = _store_get_many(src.store, [(k, guess) for k in keys])
        longer = [
            i for i, t in enumerate(tails) if isinstance(t, bytes) and index_tail_nbytes(t) > len(t)
        ]
        if longer:
            more = _store_get_many(
                src.store,
                [(keys[i], SuffixByteRequest(index_tail_nbytes(tails[i]))) for i in longer],
            )
            for i, t in zip(longer, more):
                tails[i] = t
        rows: list[np.ndarray | None | Exception] = []
        for t in tails:
            try:
                rows.append(
                    t
                    if t is None or isinstance(t, Exception)
                    else dense_rows(t, src.shard_shape, runs=True)
                )
            except Exception as exc:  # noqa: BLE001 - reported per object
                rows.append(exc)
        return rows

    n = _index_nbytes(src)
    request = SuffixByteRequest(n) if src.index_at_end else RangeByteRequest(0, n)
    out: list[np.ndarray | None | Exception] = []
    for raw in _store_get_many(src.store, [(k, request) for k in keys]):
        if raw is None or isinstance(raw, Exception):
            out.append(raw)
            continue
        try:
            out.append(_parse_index(src, raw))
        except Exception as exc:  # noqa: BLE001 - reported per object
            out.append(exc)
    return out


def _read_cell_ranges(src: CellSource, items: list[tuple[str, int, int]]) -> list[Any]:
    """The stored bytes at ``(key, offset, size)`` for each item."""
    if src.local_root is not None:
        return _batched_groups(_read_ranges, [(_file(src, k), off, size) for k, off, size in items])
    from zarr.abc.store import RangeByteRequest

    return _store_get_many(src.store, [
        (k, RangeByteRequest(off, off + size)) for k, off, size in items
    ])


def shard_cells(
    node: Any, shard_indices: list[tuple[int, ...]],
) -> dict[tuple[int, ...], np.ndarray | None] | None:
    """The cells each shard holds with a payload, from the shard indexes.

    For a sharded per-chunk array: ``{shard_index: (C, K) cell indices}``
    -- array indices, not absolute coordinates -- read from each shard's
    index rather than its cells, so a shard costs ``16 * cells + 4``
    bytes however much it holds. A cell the index says is stored counts
    when it is larger than :data:`SMALL_CELL_BYTES`; a smaller one is
    read and decoded, so an empty payload stored as such does not.

    A shard maps to ``None`` when its index could not be read (truncated,
    a failed checksum): the caller reads that shard whole. Returns
    ``None`` for an array whose layout this does not recognise.
    """
    from zarr_vectors.core._batch_reader import _decode_direct, _is_icechunk_store, shard_reader

    if shard_reader() == "zarr":
        return None
    src = cell_source("", node, any_codecs=True)
    if src is None or src.shard_shape is None or _is_icechunk_store(src.store):
        return None
    try:
        decoder = _inner_decoder(node)
    except Exception:  # noqa: BLE001 - not a layout this can decode
        return None
    ndim = len(src.shape)
    shard_shape = np.asarray(src.shard_shape, dtype=np.int64)
    shape = np.asarray(src.shape, dtype=np.int64)
    keys = [_key(src, s) for s in shard_indices]
    out: dict[tuple[int, ...], np.ndarray | None] = {}
    large: dict[tuple[int, ...], np.ndarray] = {}
    small: list[tuple[tuple[int, ...], list[int], str, int, int]] = []
    for s, key, index in zip(shard_indices, keys, read_indexes(src, keys)):
        if isinstance(index, Exception):
            out[s] = None
            continue
        if index is None:  # gone since it was listed: nothing in it
            out[s] = np.empty((0, ndim), dtype=np.int64)
            continue
        flat = np.nonzero(~((index[:, 0] == _EMPTY) & (index[:, 1] == _EMPTY)))[0]
        cells = np.asarray(s, dtype=np.int64) * shard_shape + np.stack(
            np.unravel_index(flat, src.shard_shape), axis=1,
        ).reshape(-1, ndim)
        inside = np.all(cells < shape, axis=1)
        flat, cells = flat[inside], cells[inside]
        is_small = index[flat, 1].astype(np.int64) <= SMALL_CELL_BYTES
        large[s] = cells[~is_small]
        for cell, j in zip(cells[is_small].tolist(), flat[is_small].tolist()):
            small.append((s, cell, key, int(index[j, 0]), int(index[j, 1])))
    raws = _read_cell_ranges(src, [(k, off, size) for *_c, k, off, size in small]) if small else []
    found: dict[tuple[int, ...], list[list[int]]] = {}
    failed: set[tuple[int, ...]] = set()
    for (s, cell, *_rest), raw in zip(small, raws):
        try:
            if isinstance(raw, Exception):
                raise raw
            data = _decode_direct(decoder, raw)
        except Exception:  # noqa: BLE001 - that shard is read whole instead
            failed.add(s)
            continue
        if data:
            found.setdefault(s, []).append(cell)
    for s, cells in large.items():
        if s in failed:
            out[s] = None
        elif s in found:
            out[s] = np.concatenate([cells, np.asarray(found[s], dtype=np.int64)])
        else:
            out[s] = cells
    return out


def _inner_decoder(node: Any) -> Any:
    """What :func:`~zarr_vectors.core._batch_reader._decode_direct` needs
    to decode one inner cell of ``node``."""
    from zarr_vectors.core._batch_reader import _BUFFER_PROTOTYPE, _ShardedSpec
    from zarr_vectors.core._zarr_compat import ArraySpec

    meta = node.metadata
    return _ShardedSpec(
        source=None,
        codecs=tuple(meta.codecs[0].codecs[1:]),
        spec=ArraySpec(
            shape=(1,) * len(meta.shape),
            dtype=meta.data_type,
            fill_value=meta.fill_value,
            config=async_array(node).config,
            prototype=_BUFFER_PROTOTYPE,
        ),
    )
