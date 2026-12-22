"""Keeping consolidated metadata out of the way of writes.

``zarr.consolidate_metadata`` copies every node's metadata into the root
``zarr.json``.  Nothing keeps that copy in step with later writes, so a
handle opened for writing reads each node's own ``zarr.json``, and the
copy is removed before the first write through its store.  Read-only
handles may use it.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from weakref import WeakKeyDictionary

import zarr

from zarr_vectors.core._zarr_compat import default_buffer_prototype

_GUARDED = ("set", "set_if_not_exists", "delete", "delete_dir")


class _Guard:
    """One store's pending removal of the root ``consolidated_metadata``."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.pending = True

    def __reduce__(self) -> tuple[Any, ...]:
        return (_Guard, (self.store,))

    async def drop(self) -> None:
        loop = asyncio.get_running_loop()
        lock = _LOCKS.get(loop)
        if lock is None:
            lock = _LOCKS[loop] = asyncio.Lock()
        async with lock:
            if not self.pending:
                return
            kind = type(self.store)
            prototype = default_buffer_prototype()
            buffer = await kind.get(self.store, "zarr.json", prototype)
            if buffer is not None:
                document = json.loads(buffer.to_bytes())
                if document.pop("consolidated_metadata", None) is not None:
                    await kind.set(
                        self.store, "zarr.json",
                        prototype.buffer.from_bytes(
                            json.dumps(document, indent=2).encode()
                        ),
                    )
            self.pending = False


_LOCKS: WeakKeyDictionary = WeakKeyDictionary()


class _GuardedMethod:
    """A store's mutating method, run after the guard has done its work."""

    def __init__(self, guard: _Guard, name: str) -> None:
        self.guard = guard
        self.name = name

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.guard.pending:
            await self.guard.drop()
        # The class's method: the instance attribute is this object.
        method = getattr(type(self.guard.store), self.name)
        return await method(self.guard.store, *args, **kwargs)


def drop_before_next_write(store: Any) -> None:
    """Remove ``store``'s consolidated metadata before its next mutation."""
    guard = getattr(store, "_zv_consolidated_guard", None)
    if guard is None:
        guard = store._zv_consolidated_guard = _Guard(store)
        for name in _GUARDED:
            setattr(store, name, _GuardedMethod(guard, name))
    guard.pending = True


def open_write_group(
    store: Any, *, path: str = "/", mode: str = "r+", **kwargs: Any,
) -> zarr.Group:
    """``zarr.open_group`` for a handle that may write."""
    group = zarr.open_group(store, path=path, mode=mode, **kwargs)
    if group.metadata.consolidated_metadata is not None:
        group = zarr.open_group(
            store, path=path, mode=mode, use_consolidated=False, **kwargs,
        )
        drop_before_next_write(store)
    return group
