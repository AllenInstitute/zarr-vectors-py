"""Octree codecs known to :mod:`zarr_vectors`: the chunk marker, and a stand-in for zarr-octree.

``zarr_vectors_octree_chunks`` is carried by an octree level's per-chunk arrays.

An identity bytes-to-bytes codec: a zarr reader that does not know octree
chunks fails to open the arrays (``UnknownCodecError``) instead of reading
leaves as uniform cells.  Importing :mod:`zarr_vectors` registers it.  See
``docs/spec/chunking/octree_chunks.md`` (Compatibility).

Without the zarr-octree package, its codec names are registered to
:class:`MissingOctreeCodec`, so that opening an octree-sharded array says
what to install.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

from zarr.abc.codec import BytesBytesCodec
from zarr.errors import UnknownCodecError
from zarr.registry import register_codec

from zarr_vectors.constants import OCTREE_CODEC_NAMES
from zarr_vectors.core._zarr_compat import parse_named_configuration

if TYPE_CHECKING:
    from zarr_vectors.core._zarr_compat import ArraySpec, Buffer

#: The codec's name in ``zarr.json``.
OCTREE_MARKER_CODEC = "zarr_vectors_octree_chunks"

OCTREE_INSTALL = (
    "this store is marked octree (zarr-octree's octree codec): pip install "
    "git+https://github.com/Andrew-Keenlyside/zarr-octree"
)


class MissingOctreeCodec(BytesBytesCodec):
    """Stands for zarr-octree's codec where the package is not installed."""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MissingOctreeCodec:
        # Not a plain ValueError, which reads as damaged metadata.
        raise UnknownCodecError(OCTREE_INSTALL)


@dataclass(frozen=True)
class OctreeChunksMarker(BytesBytesCodec):
    """Identity bytes-to-bytes codec marking an octree level's arrays."""

    is_fixed_size = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OctreeChunksMarker:
        parse_named_configuration(data, OCTREE_MARKER_CODEC, require_configuration=False)
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return {"name": OCTREE_MARKER_CODEC}

    def _decode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return chunk_bytes

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return chunk_bytes

    def _encode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer | None:
        return chunk_bytes

    async def _encode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer | None:
        return chunk_bytes

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length


def is_marker(codec: Any) -> bool:
    """Whether ``codec`` (a codec object, or its ``zarr.json`` dict) is the marker."""
    if isinstance(codec, dict):
        return codec.get("name") == OCTREE_MARKER_CODEC
    return isinstance(codec, OctreeChunksMarker)


def cell_codecs(array: Any) -> list[Any]:
    """The codec objects ``array``'s cells pass through (inside its sharding codec, if any)."""
    codecs = list(array.metadata.codecs)
    if codecs and codecs[0].to_dict().get("name") in ("sharding_indexed", *OCTREE_CODEC_NAMES):
        codecs = list(getattr(codecs[0], "codecs", ()))
    return codecs


def array_compressors(array: Any) -> list[dict[str, Any]]:
    """The compressors of ``array``'s cells, as codec specs a ``compressor=``
    argument takes."""
    return [
        c.to_dict() for c in cell_codecs(array)
        if isinstance(c, BytesBytesCodec) and not is_marker(c)
    ]


def has_marker(array: Any) -> bool:
    """Whether ``array``'s cell codecs hold the marker."""
    return any(is_marker(c) for c in cell_codecs(array))


def _zarr_octree_installed() -> bool:
    """Whether zarr-octree can be found, without importing it."""
    try:
        return find_spec("zarr_octree") is not None
    except (ImportError, ValueError):   # blocked, or already in sys.modules as absent
        return False


register_codec(OCTREE_MARKER_CODEC, OctreeChunksMarker)
if not _zarr_octree_installed():
    for _name in OCTREE_CODEC_NAMES:
        register_codec(_name, MissingOctreeCodec)

__all__ = [
    "OCTREE_INSTALL",
    "OCTREE_MARKER_CODEC",
    "MissingOctreeCodec",
    "OctreeChunksMarker",
    "cell_codecs",
    "has_marker",
    "is_marker",
]
