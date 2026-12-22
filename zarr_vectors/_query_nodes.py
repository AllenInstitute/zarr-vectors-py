"""Nodes resolved together at the start of a query.

:func:`primed` resolves a level group and every array a read of it can
touch in one gather; for the rest of the block
:meth:`Group._lookup_node` and :func:`~zarr_vectors.core.aio._resolve_nodes`
answer from that set, and nodes resolved later join it.  Read-only: nothing
inside the block may create or remove a node.  Keyed by store.

A read-only handle keeps what its queries resolved, and the shard indexes
they read, in a :class:`HandleCache`; the next block starts from it.  Such a
handle therefore sees the store as it was first read, until the cache is
cleared.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from typing import Any

from zarr_vectors.constants import (
    LINK_ATTRIBUTES,
    LINK_FRAGMENTS,
    LINKS,
    OBJECT_ATTRIBUTES,
    OBJECT_INDEX,
    VERTEX_ATTRIBUTES,
    VERTEX_FRAGMENTS,
    VERTICES,
)
from zarr_vectors.core._fork import renew_after_fork
from zarr_vectors.core._zarr_compat import async_group

_lock = threading.Lock()
renew_after_fork(globals(), _lock=threading.Lock)
# (id(store), root-relative path) -> node, or _ABSENT for a path that is not there.
_nodes: dict[tuple[int, str], Any] = {}
# (id(store), root-relative group path) -> its children's names, sorted.
_listings: dict[tuple[int, str], list[str]] = {}
_active: dict[int, int] = {}  # id(store) -> open blocks
_handles: dict[int, HandleCache] = {}  # id(store) -> the open handle's cache

#: Bytes of shard indexes one handle keeps; the oldest are dropped first.
INDEX_CACHE_BYTES = 64 << 20


class HandleCache:
    """What a read-only handle keeps between its queries."""

    def __init__(self) -> None:
        self.nodes: dict[str, Any] = {}
        self.listings: dict[str, list[str]] = {}
        self.indexes: dict[str, Any] = {}  # shard key -> parsed index
        self.index_bytes = 0

    def clear(self) -> None:
        with _lock:
            self.nodes.clear()
            self.listings.clear()
            self.indexes.clear()
            self.index_bytes = 0

def shard_index(store: Any, key: str) -> Any:
    """The parsed index of shard ``key`` a handle holds, or ``None``."""
    handle = _handles.get(id(store))
    return None if handle is None else handle.indexes.get(key)


def keep_shard_index(store: Any, key: str, index: Any) -> None:
    """Keep a parsed shard index for the handle reading ``store``, if any."""
    handle = _handles.get(id(store))
    if handle is None:
        return
    with _lock:
        if key in handle.indexes:
            return
        handle.indexes[key] = index
        handle.index_bytes += index.nbytes
        while handle.index_bytes > INDEX_CACHE_BYTES and handle.indexes:
            handle.index_bytes -= handle.indexes.pop(next(iter(handle.indexes))).nbytes


#: What a read of a level can touch, below the level group.
_LEVEL_PATHS = ("", VERTICES, VERTEX_FRAGMENTS, OBJECT_INDEX, f"{OBJECT_INDEX}/manifests")
#: What only a read that returns links touches.
_LINK_PATHS = (LINKS, LINK_FRAGMENTS, LINK_ATTRIBUTES)
#: Groups below the level whose children a read lists, in the same gather,
#: children kept: always, and only for a read that returns links.
_LEVEL_LISTINGS = (VERTEX_ATTRIBUTES, OBJECT_ATTRIBUTES)
_LINK_LISTINGS = (f"{LINKS}/0",)


def lookup(store: Any, path: str) -> Any:
    """The primed node at ``path`` (``_ABSENT`` when primed absent), or
    ``None`` when ``path`` was not primed."""
    if not _active:
        return None
    return _nodes.get((id(store), path.strip("/")))


def listing(store: Any, path: str) -> list[str] | None:
    """The children primed for group ``path``, or ``None`` when not primed."""
    if not _active:
        return None
    return _listings.get((id(store), path.strip("/")))


def remember(store: Any, path: str, node: Any) -> None:
    """Keep ``node`` (or ``_ABSENT``) for the rest of a query on ``store``."""
    if _active.get(id(store)):
        with _lock:
            _nodes[(id(store), path.strip("/"))] = node


@contextlib.contextmanager
def primed(
    root: Any, level: int, *, links: bool = True, cache: HandleCache | None = None,
) -> Iterator[None]:
    """Resolve ``level`` and its arrays in one gather, for this block.

    ``root`` is the store-root :class:`~zarr_vectors.core.group.Group`.
    ``links`` adds the link family, for reads that return edges or faces.
    ``cache`` seeds the block and keeps what it resolves.  Nested blocks on
    the same store reuse the outer one's nodes.  Does nothing on a handle
    reading offline, which is already primed.
    """
    import asyncio

    from zarr_vectors.core._zarr_compat import sync
    from zarr_vectors.core.aio import _fetch_listings, _resolve_nodes

    if root._offline is not None:
        yield
        return
    store = root._zarr.store
    sid = id(store)
    with _lock:
        outer = _active.get(sid, 0)
        _active[sid] = outer + 1
        if not outer and cache is not None:
            _handles[sid] = cache
            _nodes.update({(sid, p): n for p, n in cache.nodes.items()})
            _listings.update({(sid, p): n for p, n in cache.listings.items()})
    try:
        if not outer:
            names = _LEVEL_PATHS + (_LINK_PATHS if links else ())
            paths = {f"{level}/{p}".rstrip("/") for p in names}
            groups = {
                f"{level}/{p}"
                for p in _LEVEL_LISTINGS + (_LINK_LISTINGS if links else ())
            }
            paths = {p for p in paths - groups if (sid, p) not in _nodes}
            groups = {g for g in groups if (sid, g) not in _listings}
            aroot = async_group(root._zarr)

            async def both() -> tuple[dict[str, Any], dict[str, list[str]]]:
                return await asyncio.gather(
                    _resolve_nodes(aroot, paths), _fetch_listings(aroot, groups),
                )

            if paths or groups:
                found, listed = sync(both())
                with _lock:
                    for path, node in found.items():
                        _nodes.setdefault((sid, path), node)
                    for path, children in listed.items():
                        _listings[(sid, path)] = children
        yield
    finally:
        with _lock:
            _active[sid] -= 1
            if not _active[sid]:
                del _active[sid]
                handle = _handles.pop(sid, None)
                for key in [k for k in _nodes if k[0] == sid]:
                    node = _nodes.pop(key)
                    if handle is not None:
                        handle.nodes[key[1]] = node
                for key in [k for k in _listings if k[0] == sid]:
                    names_ = _listings.pop(key)
                    if handle is not None:
                        handle.listings[key[1]] = names_
