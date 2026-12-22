"""How many store requests a read has in flight at once.

``ZARR_VECTORS_CONCURRENCY`` (default 256) bounds them per event loop.
:func:`gather` is for leaf requests only: a coroutine run through it must not
call it again, or both wait on the same permits.
"""

from __future__ import annotations

import asyncio
import os
import weakref
from collections.abc import Coroutine, Iterable
from typing import Any

DEFAULT_CONCURRENCY = 256

_semaphores: weakref.WeakKeyDictionary[Any, dict[int, asyncio.Semaphore]] = (
    weakref.WeakKeyDictionary()
)


def max_concurrency() -> int:
    """The bound, from ``ZARR_VECTORS_CONCURRENCY``."""
    raw = os.environ.get("ZARR_VECTORS_CONCURRENCY", "")
    if not raw:
        return DEFAULT_CONCURRENCY
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"ZARR_VECTORS_CONCURRENCY={raw!r}: expected a positive integer")
    return value


async def gather(
    requests: Iterable[Coroutine[Any, Any, Any]], *, return_exceptions: bool = False,
) -> list[Any]:
    """:func:`asyncio.gather` with at most :func:`max_concurrency` running."""
    limit = max_concurrency()
    by_limit = _semaphores.setdefault(asyncio.get_running_loop(), {})
    semaphore = by_limit.get(limit)
    if semaphore is None:
        semaphore = by_limit[limit] = asyncio.Semaphore(limit)

    async def one(request: Coroutine[Any, Any, Any]) -> Any:
        async with semaphore:
            return await request

    return await asyncio.gather(
        *(one(r) for r in requests), return_exceptions=return_exceptions,
    )
