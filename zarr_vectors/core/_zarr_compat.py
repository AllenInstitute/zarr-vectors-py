"""Every private zarr name this package uses, in one place.

zarr publishes no synchronous driver, buffer prototype or codec chain, so
the package reaches into ``zarr.core``. All of those imports and private
attribute accesses live here: a zarr release that moves one fails with a
message naming it, and the fix is made once. Tested with zarr 3.1.6 to 3.4.2.
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import zarr

from zarr_vectors.core._fork import renew_after_fork

try:
    from zarr.core import sync as _zarr_sync
    from zarr.core.array import AsyncArray
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import Buffer, default_buffer_prototype
    from zarr.core.common import parse_named_configuration
    from zarr.core.group import AsyncGroup, _build_metadata_v3
    from zarr.core.metadata.v3 import ArrayV3Metadata
except ImportError as exc:  # pragma: no cover - a zarr this was not written for
    raise ImportError(
        f"zarr {zarr.__version__} has moved a private name zarr-vectors uses "
        f"({exc}). Install a tested version (zarr>=3.1.6,<4) or update "
        f"zarr_vectors/core/_zarr_compat.py."
    ) from exc

try:
    from zarr.errors import UnstableSpecificationWarning
except ImportError:  # pragma: no cover - zarr < 3.1.2
    class UnstableSpecificationWarning(Warning):
        """Stands in where zarr has no such warning; nothing raises it."""


__all__ = [
    "ArraySpec",
    "ArrayV3Metadata",
    "AsyncArray",
    "AsyncGroup",
    "Buffer",
    "UnstableSpecificationWarning",
    "async_array",
    "async_group",
    "build_node_metadata",
    "default_buffer_prototype",
    "parse_named_configuration",
    "quiet_unstable_dtype",
    "sync",
]


def sync(coro: Any, *args: Any, **kwargs: Any) -> Any:
    """Run ``coro`` on zarr's event loop and return its result."""
    return _zarr_sync.sync(coro, *args, **kwargs)


def build_node_metadata(document: dict) -> Any:
    """The metadata object of a parsed v3 ``zarr.json``."""
    return _build_metadata_v3(document)


def async_array(node: Any) -> Any:
    """The ``AsyncArray`` behind a ``zarr.Array``."""
    return node._async_array


def async_group(node: Any) -> Any:
    """The ``AsyncGroup`` behind a ``zarr.Group``."""
    return node._async_group


_quiet_lock = threading.Lock()
renew_after_fork(globals(), _quiet_lock=threading.Lock)
_quiet_depth = 0
_quiet_filters: warnings.catch_warnings | None = None


@contextmanager
def quiet_unstable_dtype() -> Iterator[None]:
    """Silence :class:`UnstableSpecificationWarning` around this package's own
    zarr calls; a caller's arrays still warn outside the block.

    Counted, so that overlapping use from several threads installs the filter
    once and removes it when the last block ends.
    """
    global _quiet_depth, _quiet_filters
    with _quiet_lock:
        if not _quiet_depth:
            _quiet_filters = warnings.catch_warnings()
            _quiet_filters.__enter__()
            warnings.simplefilter("ignore", UnstableSpecificationWarning)
        _quiet_depth += 1
    try:
        yield
    finally:
        with _quiet_lock:
            _quiet_depth -= 1
            if not _quiet_depth:
                _quiet_filters.__exit__(None, None, None)
