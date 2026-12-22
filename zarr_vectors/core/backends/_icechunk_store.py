"""An icechunk store that answers byte ranges the way other stores do.

Asked for the last 4096 bytes of a 164-byte object, HTTP, a local file and
zarr's own stores return the 164 bytes.  Icechunk (2.6) raises instead, and
does the same for a range that ends after the object, which its own
documentation says it shortens.  Readers that do not know an object's size
in advance -- the index at the end of an octree shard is read this way --
depend on the usual rule.

Imports icechunk, so only :mod:`.icechunk_backend` may import this module.
"""

from __future__ import annotations

from typing import Any

import icechunk
from zarr.abc.store import RangeByteRequest, SuffixByteRequest


class IcechunkStore(icechunk.IcechunkStore):
    """Keeps the parent's name: code here and elsewhere tells icechunk
    stores by it."""

    def with_read_only(self, read_only: bool = False) -> Any:
        parent = super().with_read_only(read_only)
        out = type(self).__new__(type(self))
        out.__dict__.update(parent.__dict__)
        return out

    async def get(self, key: str, prototype: Any, byte_range: Any = None) -> Any:
        try:
            return await super().get(key, prototype, byte_range)
        except Exception:
            if not isinstance(byte_range, (SuffixByteRequest, RangeByteRequest)):
                raise
            whole = await super().get(key, prototype)
            if whole is None:
                return None
            # Only a range reaching outside the object is answered here;
            # anything else that failed keeps its own error.
            if isinstance(byte_range, SuffixByteRequest):
                if byte_range.suffix <= len(whole):
                    raise
                return whole
            if not byte_range.start < len(whole) < byte_range.end:
                raise
            return whole[byte_range.start :]
