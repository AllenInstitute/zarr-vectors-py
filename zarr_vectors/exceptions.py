"""Custom exceptions for the zarr-vectors package.

All exceptions inherit from :class:`ZVError` so callers can catch broadly
or narrowly as needed.

``ZVFError`` is kept as a deprecated alias for one release for code that
imported the old name.  Subclasses still inherit from :class:`ZVError`
directly.
"""


class ZVError(Exception):
    """Base exception for all zarr-vectors errors."""


class StoreError(ZVError):
    """Raised when a ZV store cannot be created, opened, or is structurally invalid."""


class DamagedDataError(ZVError):
    """Stored bytes do not decode, or contradict what the store says of them.

    Not a :class:`StoreError`: that one also means "there is no such array",
    which readers answer with an empty result.
    """


class ShardedPresenceError(StoreError):
    """Presence was asked to be derived for a natively-sharded array.

    A shard packs many cells into one storage object whose inner index is
    not derivable from key names, so the listing a presence rebuild walks
    finds nothing and the manifest would be rewritten to (almost) empty --
    turning a stale manifest into a destroyed one, with every packed cell
    silently invisible to ``list_chunks``.

    Its own subclass rather than a bare :class:`StoreError` so a caller
    looping over a level's mixed arrays can skip this one case without
    also swallowing a genuine store failure.
    """


class PresenceMismatchError(StoreError):
    """Supplied presence does not match what the store holds.

    Raised by ``set_presence(..., verify=...)`` before anything is
    written. ``mismatches`` maps each array that failed to what was found:
    ``{"missing": [...], "extra": [...], "extra_objects": [...]}`` --
    claimed cells the store does not hold, held cells no claim names
    (chunk keys), and stored objects holding no claimed cell (store keys).
    """

    def __init__(self, mismatches: dict) -> None:
        self.mismatches = mismatches
        parts = []
        for name, found in sorted(mismatches.items()):
            counts = ", ".join(f"{len(v)} {k}" for k, v in found.items() if v)
            parts.append(f"{name} ({counts})")
        super().__init__(
            f"set_presence: the claims of {len(mismatches)} array(s) do not match "
            f"the store: {'; '.join(parts[:5])}{'; ...' if len(parts) > 5 else ''}"
        )


class ShardOwnershipError(StoreError):
    """A shard transaction was asked to write a cell outside its shard.

    Raised by :func:`zarr_vectors.building.shard_transaction` for a cell of
    another shard, or of an array the transaction was not opened over.
    """


class MetadataError(ZVError):
    """Raised when metadata is missing, malformed, or fails schema validation."""


class UnsupportedFormatVersionError(MetadataError):
    """The store's format version is not one this package reads.

    Raised on open, before any other metadata is interpreted, so a store
    written by another format version fails with this rather than with a
    missing-key error from wherever the layouts first disagree.
    """


class ArrayError(ZVError):
    """Raised when an array has wrong shape, dtype, or cannot be read/written."""


class ChunkingError(ZVError):
    """Raised when spatial chunk assignment fails or produces invalid results."""


class ConventionError(ZVError):
    """Raised when convention flags are inconsistent with the store contents.

    For example, using object_index_convention='identity' with multiple
    spatial chunks, or links_convention='implicit_sequential' on a mesh.
    """


class ValidationError(ZVError):
    """Raised when a store fails conformance or consistency validation."""


class IngestError(ZVError):
    """Raised when reading from an external format fails during ingest."""


class ExportError(ZVError):
    """Raised when writing to an external format fails during export."""


class CoarseningError(ZVError):
    """Raised when multi-resolution pyramid construction fails."""


class DracoError(ZVError):
    """Raised when Draco encoding or decoding fails."""


class EditError(ZVError):
    """Raised when an edit cannot be applied: unresolved reference,
    invalid option combination, or a constraint violation in the
    change-set engine (e.g. ``refresh_pyramid`` outside the accepted
    set ``{True, False, "batch"}``).
    """


class ConcurrentEditError(ZVError):
    """Raised when the edit API cannot guarantee single-writer
    semantics on the current backend.  Edit on shared datasets is
    supported only under icechunk; non-transactional backends
    (``LocalStore``, plain S3) raise this when a session is opened with
    ``concurrent_writers=True``.
    """



class ZVDeprecationWarning(DeprecationWarning):
    """A zarr-vectors API that is deprecated.

    Every deprecation the package raises uses this category, so a test
    suite (this one included) can turn the package's own deprecations into
    errors without also failing on third-party ones:
    ``filterwarnings = ["error::zarr_vectors.exceptions.ZVDeprecationWarning"]``.
    A module-based filter cannot do this: it matches the module the warning
    is *attributed* to, which ``stacklevel=2`` makes the caller's.
    It subclasses :class:`DeprecationWarning`, so existing filters and
    ``pytest.warns(DeprecationWarning)`` still match it.
    """

# Deprecated alias for code that imported the old name.  Aliasing the
# class object means ``isinstance`` checks against either name keep
# working.  (This said "remove in 0.4" against a package that is on
# 0.2.x and whose format is versioned separately -- a deadline that
# could not arrive.  It goes when the next breaking release does.)
ZVFError = ZVError


#: What reading an absent array, key or metadata field raises.
MISSING_ERRORS = (ArrayError, MetadataError, StoreError, KeyError)
