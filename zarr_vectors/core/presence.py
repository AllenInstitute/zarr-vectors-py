"""How ``nonempty_chunks`` is stored.

The field names the cells of a per-chunk array that hold data.  In memory
it is a list of dotted chunk keys.  On disk it is that list while it is
short, and above :data:`LIST_MAX` keys one compressed object:

.. code-block:: json

    {"encoding": "ravel_delta_zlib", "count": 91125,
     "origin": [0, 0, 0], "shape": [45, 45, 45],
     "dtype": "uint8", "data": "<base64>"}

``origin`` and ``shape`` are the bounding box of the keys.  Each key's
C-order index in that box is taken, the indices are sorted, and ``data``
is the first index and then the differences, as little-endian ``dtype``,
zlib-compressed and base64-encoded.  A list costs about nine bytes a key
in every array's ``zarr.json``; this costs a few bytes in all for a filled
box and one or two a key for a scattered one.
"""

from __future__ import annotations

import base64
import zlib
from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

from zarr_vectors.exceptions import MetadataError

ENCODING = "ravel_delta_zlib"

#: Most keys stored as a plain list.
LIST_MAX = 256


def encode_presence(keys: Iterable[str]) -> list[str] | dict[str, Any]:
    """The stored form of ``keys``: a sorted list, or the compressed object."""
    keys = sorted(set(keys))
    if len(keys) <= LIST_MAX:
        return keys
    try:
        coords = np.array([k.split(".") for k in keys], dtype=np.int64)
    except ValueError:  # keys that are not coordinates of one rank
        return keys
    origin = coords.min(axis=0)
    shape = coords.max(axis=0) - origin + 1
    if float(np.prod(shape.astype(np.float64))) >= 2.0**62:
        return keys
    index = np.sort(np.ravel_multi_index(tuple((coords - origin).T), tuple(shape)))
    steps = np.diff(index, prepend=0)
    dtype = np.min_scalar_type(int(steps.max())).newbyteorder("<")
    return {
        "encoding": ENCODING,
        "count": len(keys),
        "origin": origin.tolist(),
        "shape": shape.tolist(),
        "dtype": dtype.name,
        "data": base64.b64encode(
            zlib.compress(steps.astype(dtype).tobytes(), 6)
        ).decode("ascii"),
    }


def presence_coords(stored: dict[str, Any]) -> npt.NDArray[np.int64]:
    """The chunk coordinates of the compressed object, ``(n, D)``, in C order."""
    if stored.get("encoding") != ENCODING:
        raise MetadataError(
            f"nonempty_chunks encoding {stored.get('encoding')!r} is not supported "
            f"(expected {ENCODING!r})"
        )
    try:
        shape = tuple(int(s) for s in stored["shape"])
        count = int(stored["count"])
        dtype = np.dtype(stored["dtype"]).newbyteorder("<")
        if dtype.kind != "u":
            raise ValueError(f"dtype {stored['dtype']!r}")
        # Bounded by what the header declares, so a damaged field cannot
        # make this allocate more than the array it describes.
        size = count * dtype.itemsize
        raw = zlib.decompressobj().decompress(base64.b64decode(stored["data"]), size + 1)
        if len(raw) != size:
            raise ValueError(f"{len(raw)} bytes for {count} keys")
        index = np.cumsum(np.frombuffer(raw, dtype=dtype).astype(np.int64))
        coords = np.stack(np.unravel_index(index, shape), axis=1)
        return coords.astype(np.int64) + np.asarray(stored["origin"], dtype=np.int64)
    except (KeyError, TypeError, ValueError, zlib.error) as e:
        raise MetadataError(f"nonempty_chunks is damaged: {e}") from e


def decode_presence(stored: Any) -> list[str]:
    """Sorted chunk keys from either stored form."""
    if isinstance(stored, dict):
        return sorted(".".join(map(str, c)) for c in presence_coords(stored).tolist())
    return stored
