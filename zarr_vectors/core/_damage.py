"""Errors for stored bytes that do not decode.

A truncated chunk, a broken shard index or an unreadable ``zarr.json`` reaches
this package as whatever its codec or parser raises: ``ValueError``,
``RuntimeError``, ``JSONDecodeError``.  The places that decode turn those into
:class:`~zarr_vectors.exceptions.DamagedDataError`, which names the object.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from zarr.errors import BaseZarrError, MetadataValidationError

from zarr_vectors.exceptions import DamagedDataError, ZVError

#: What decoding damaged bytes raises.  Not ``OSError``: a request that failed
#: says nothing about what is stored.
DECODE_ERRORS = (ValueError, RuntimeError, IndexError, TypeError, OverflowError)


def damaged(where: str, exc: BaseException) -> DamagedDataError:
    """The error for ``where``, from what decoding it raised."""
    return DamagedDataError(f"{where} is damaged: {type(exc).__name__}: {exc}")


@contextmanager
def reading_cell(where: str) -> Iterator[None]:
    try:
        yield
    except ZVError:
        raise
    except DECODE_ERRORS as exc:
        raise damaged(where, exc) from exc


@contextmanager
def reading_metadata(where: str) -> Iterator[None]:
    try:
        yield
    except (ValueError, TypeError) as exc:
        # zarr's own errors are ``ValueError`` too, and say something else:
        # there is no such node, or its codec is not installed.
        if isinstance(exc, BaseZarrError) and not isinstance(exc, MetadataValidationError):
            raise
        raise damaged(f"the metadata of {where or 'the root'}", exc) from exc
