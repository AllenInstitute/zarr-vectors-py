"""The packed links cell: every neighbour offset of one chunk in one cell.

``links/<delta>`` and ``link_attributes/<name>/<delta>`` are each one
per-chunk array.  A record's cell is its source chunk; where its other
endpoints lie relative to that chunk is its *segment*, named as
:func:`zarr_vectors.core.paths.format_offsets` names it (``0.0.0`` for
links inside the chunk, ``0.0.+1`` for links to the next chunk along the
last axis).  One cell holds the segments its chunk has records in:

.. code-block:: text

    payload[0] payload[1] ... payload[n-1]
    offsets   int8 | int16 | int32   [n, (L-1) * D]  (+ 1 with depths)
    lengths   uint32 | uint64        [n]
    trailer   8 bytes: n (uint32), L-1 (uint8), D (uint8), widths (uint8), version (uint8)

All little-endian.  ``widths`` is ``offset_bytes | 8 if depths | length_bytes << 4``.
Octree chunks name how many depths coarser the other leaf is
(``+1.0.0^1``); when a segment of the cell does, every offsets row ends
with that number.
Segments are ordered with the all-zero one first and the rest by name, so
rows of links inside a chunk start at byte 0 of the cell and can be read
as a byte range without the directory.  A segment without rows is left
out; a cell without segments is empty.

Inside the package a segment is addressed by the path
``links/<delta>/<segment>``, which no longer names a node:
:class:`~zarr_vectors.core.group.Group` resolves it to this directory.
Format 0.10 stored each segment as an array at that path, with the same
payload bytes, and is still read that way.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache

import numpy as np

from zarr_vectors.core.paths import SELF_OFFSETS_SEGMENT, format_offsets
from zarr_vectors.exceptions import ArrayError

#: ``encoding`` of an array whose cells are packed this way.
LINK_CELL_ENCODING = "link_segments_v1"

_VERSION = 1
_DEPTHS = 8
_TRAILER = 8
_OFFSET_DTYPES = {1: np.dtype("<i1"), 2: np.dtype("<i2"), 4: np.dtype("<i4")}
_LENGTH_DTYPES = {4: np.dtype("<u4"), 8: np.dtype("<u8")}

# ``.../links/<delta>/<segment>`` or ``.../link_attributes/<name>/<delta>/<segment>``;
# an attribute's name may itself contain slashes.
_MEMBER = re.compile(r"^((?:.*/)?(?:links/[^/]+|link_attributes/.+/[^/]+))/([^/]+)$")
_FAMILY = re.compile(r"^(?:.*/)?(?:links/[^/]+|link_attributes/.+/[^/]+)$")
_DELTA = re.compile(r"^(?:0|[+-]\d+)$")


@lru_cache(maxsize=65536)
def split_segment(path: str) -> tuple[str, str] | None:
    """``(array path, segment)`` when ``path`` addresses a segment of a links
    or link-attributes array, else ``None``."""
    m = _MEMBER.match(path)
    if m is None or not _DELTA.match(m[1].rpartition("/")[2]):
        return None
    return m[1], m[2]


@lru_cache(maxsize=4096)
def is_link_array_path(path: str) -> bool:
    """Whether ``path`` is a ``links/<delta>`` or
    ``link_attributes/<name>/<delta>`` path."""
    return bool(_FAMILY.match(path)) and bool(_DELTA.match(path.rpartition("/")[2]))


@lru_cache(maxsize=65536)
def _segment_offsets(segment: str) -> tuple[tuple[int, ...], ...]:
    if segment == SELF_OFFSETS_SEGMENT:
        return ()
    try:
        out = tuple(
            tuple(int(c) for c in part.split("."))
            for part in segment.partition("^")[0].split("_")
        )
    except ValueError:
        raise ArrayError(f"{segment!r} is not a link offsets segment") from None
    if len({len(o) for o in out}) != 1:
        raise ArrayError(f"{segment!r}: offsets of different rank")
    return out


def segment_depth(segment: str) -> int:
    """The depth difference an octree segment names; 0 elsewhere."""
    depth = segment.partition("^")[2]
    try:
        return int(depth) if depth else 0
    except ValueError:
        raise ArrayError(f"{segment!r} is not a link offsets segment") from None


@lru_cache(maxsize=65536)
def _segment_name(raw: bytes, width: int, m: int, ndim: int, depths: bool) -> str:
    values = np.frombuffer(raw, dtype=_OFFSET_DTYPES[width])
    name = format_offsets([tuple(o) for o in values[:m * ndim].reshape(m, ndim).tolist()])
    return f"{name}^{int(values[-1])}" if depths and values[-1] else name


def is_intra_segment(segment: str) -> bool:
    """Whether every endpoint of the segment's records is in the source chunk."""
    return not segment_depth(segment) and not any(map(any, _segment_offsets(segment)))


def _order(segment: str) -> tuple[bool, str]:
    return (not is_intra_segment(segment), segment)


def pack_link_cell(segments: Mapping[str, bytes]) -> bytes:
    """One cell from ``{segment: payload}``; empty payloads are left out."""
    names = sorted((s for s, data in segments.items() if data), key=_order)
    if not names:
        return b""
    parsed = [_segment_offsets(s) for s in names]
    m = len(parsed[0])
    ndim = len(parsed[0][0]) if m else 0
    if any(len(p) != m or any(len(o) != ndim for o in p) for p in parsed):
        raise ArrayError(f"one link cell cannot hold segments of different arity: {names}")
    if m > 255 or ndim > 255:
        raise ArrayError(f"link cells hold at most 255 offsets of rank 255, got {m} of {ndim}")
    offsets = np.asarray(parsed, dtype=np.int64).reshape(len(names), m * ndim)
    depths = [segment_depth(s) for s in names]
    if any(depths):
        offsets = np.column_stack([offsets, depths])
    lengths = np.fromiter((len(segments[s]) for s in names), dtype=np.uint64, count=len(names))
    peak = int(np.abs(offsets).max()) if offsets.size else 0
    if peak > np.iinfo(np.int32).max:
        raise ArrayError(f"link offset {peak} does not fit a 32-bit integer")
    owidth = 1 if peak <= 127 else 2 if peak <= 32767 else 4
    lwidth = 4 if int(lengths.max()) <= np.iinfo(np.uint32).max else 8
    trailer = np.uint32(len(names)).tobytes() + bytes(
        (m, ndim, owidth | (_DEPTHS if any(depths) else 0) | (lwidth << 4), _VERSION)
    )
    return b"".join((
        *(bytes(segments[s]) for s in names),
        offsets.astype(_OFFSET_DTYPES[owidth]).tobytes(),
        lengths.astype(_LENGTH_DTYPES[lwidth]).tobytes(),
        trailer,
    ))


def link_cell_spans(cell: bytes) -> dict[str, tuple[int, int]]:
    """``{segment: (start, stop)}`` byte spans of a cell's payloads."""
    if not cell:
        return {}
    size = len(cell)
    if size < _TRAILER:
        raise ArrayError(f"link cell of {size} bytes is too short to hold a directory")
    n = int.from_bytes(cell[-8:-4], "little")
    m, ndim, widths, version = cell[-4:]
    if version != _VERSION:
        raise ArrayError(f"link cell version {version} is not supported (expected {_VERSION})")
    owidth, depths, lwidth = widths & 7, bool(widths & _DEPTHS), widths >> 4
    if owidth not in _OFFSET_DTYPES or lwidth not in _LENGTH_DTYPES:
        raise ArrayError(f"link cell has invalid field widths {widths:#x}")
    row = (m * ndim + depths) * owidth
    at_lengths = size - _TRAILER - n * lwidth
    at_offsets = at_lengths - n * row
    if at_offsets < 0:
        raise ArrayError(f"link cell of {size} bytes cannot hold {n} segments")
    stops = np.cumsum(
        np.frombuffer(cell, _LENGTH_DTYPES[lwidth], n, at_lengths).astype(np.uint64)
    ).tolist()
    if (stops[-1] if n else 0) != at_offsets:
        raise ArrayError(
            f"link cell payloads end at byte {stops[-1] if n else 0}, "
            f"its directory starts at {at_offsets}"
        )
    raw = bytes(cell[at_offsets:at_lengths])
    out: dict[str, tuple[int, int]] = {}
    start = 0
    for i, stop in enumerate(stops):
        out[_segment_name(raw[i * row:(i + 1) * row], owidth, m, ndim, depths)] = (start, stop)
        start = stop
    if len(out) != n:
        raise ArrayError("link cell names a segment twice")
    return out


def unpack_link_cell(cell: bytes) -> dict[str, bytes]:
    """``{segment: payload}`` of a cell written by :func:`pack_link_cell`."""
    return {seg: cell[a:b] for seg, (a, b) in link_cell_spans(cell).items()}


def merge_link_cell(cell: bytes, updates: Mapping[str, bytes]) -> bytes:
    """``cell`` with each segment in ``updates`` replaced (or, when its new
    payload is empty, removed)."""
    return pack_link_cell({**unpack_link_cell(cell), **updates})


def without_segments(cell: bytes, drop: Iterable[str]) -> bytes:
    """``cell`` without the segments in ``drop``."""
    gone = set(drop)
    segments = unpack_link_cell(cell)
    if gone.isdisjoint(segments):
        return cell
    return pack_link_cell({s: d for s, d in segments.items() if s not in gone})
