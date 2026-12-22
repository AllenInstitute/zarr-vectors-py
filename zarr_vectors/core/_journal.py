"""Changes to a store that happen completely or can be completed later.

An edit rewrites several objects that only make sense together: a chunk's
vertices, its fragment table, the links and manifests that name its rows.  A
process that dies between two of them leaves a store no reader can use.
:func:`all_or_nothing` avoids that with a redo journal:

1. the change is made against a view of the store that keeps every write in
   memory, so an error up to here changes nothing;
2. the writes are saved in the store as one array, ``_edit_journal``;
3. the root's ``zarr.json`` is marked (:data:`EDIT_PENDING_KEY`): from here on
   the change will happen;
4. the writes are made, the root's own ``zarr.json`` last, which removes the
   mark; and the journal is deleted.

Killed before step 3, the store is as it was.  Killed after it, the next
opening for writing repeats step 4, which gives the same result however far it
had got.  This holds for a process that dies; after a power cut it depends on
the order in which the file system saved the writes.

A store without transactions has one writer at a time, so a mark found on
opening for writing is never another writer's change in progress.  Icechunk has
its own transactions and is left to them.
"""

from __future__ import annotations

import functools
import json
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, Store, SuffixByteRequest

from zarr_vectors.core._concurrency import gather
from zarr_vectors.core._link_locks import wrote
from zarr_vectors.core._zarr_compat import default_buffer_prototype, sync
from zarr_vectors.core.metadata import EDIT_PENDING_KEY
from zarr_vectors.exceptions import EditError

if TYPE_CHECKING:
    from zarr_vectors.core.group import Group

JOURNAL = "_edit_journal"
_CHUNK_BYTES = 64 << 20


class StagedStore(Store):
    """``base`` as it will be once the writes held here are made."""

    def __init__(
        self, base: Store, *, read_only: bool = False,
        written: dict[str, Any] | None = None, deleted: set[str] | None = None,
    ) -> None:
        super().__init__(read_only=read_only)
        self._base = base
        self.written: dict[str, Any] = {} if written is None else written
        self.deleted: set[str] = set() if deleted is None else deleted

    def __repr__(self) -> str:
        return repr(self._base)

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StagedStore) and other.written is self.written

    __hash__ = None  # type: ignore[assignment]

    def with_read_only(self, read_only: bool = False) -> StagedStore:
        return StagedStore(
            self._base, read_only=read_only, written=self.written, deleted=self.deleted,
        )

    @property
    def supports_writes(self) -> bool:
        return True

    @property
    def supports_deletes(self) -> bool:
        return True

    @property
    def supports_partial_writes(self) -> bool:
        return False

    @property
    def supports_listing(self) -> bool:
        return self._base.supports_listing

    async def get(self, key: str, prototype: Any = None, byte_range: Any = None) -> Any:
        prototype = prototype or default_buffer_prototype()
        if key in self.deleted:
            return None
        held = self.written.get(key)
        if held is None:
            return await self._base.get(key, prototype, byte_range)
        if isinstance(byte_range, RangeByteRequest):
            held = held[byte_range.start : byte_range.end]
        elif isinstance(byte_range, OffsetByteRequest):
            held = held[byte_range.offset :]
        elif isinstance(byte_range, SuffixByteRequest):
            held = held[max(0, len(held) - byte_range.suffix) :]
        return prototype.buffer.from_bytes(held)

    async def get_partial_values(
        self, prototype: Any, key_ranges: Iterable[tuple[str, Any]],
    ) -> list[Any]:
        return [await self.get(key, prototype, wanted) for key, wanted in key_ranges]

    async def exists(self, key: str) -> bool:
        if key in self.deleted:
            return False
        return key in self.written or await self._base.exists(key)

    async def set(self, key: str, value: Any, byte_range: Any = None) -> None:
        self._check_writable()
        if byte_range is not None:
            raise NotImplementedError("partial writes")
        self.written[key] = value.to_bytes()
        self.deleted.discard(key)

    async def set_if_not_exists(self, key: str, value: Any) -> None:
        if not await self.exists(key):
            await self.set(key, value)

    async def delete(self, key: str) -> None:
        self._check_writable()
        self.written.pop(key, None)
        self.deleted.add(key)

    async def delete_dir(self, prefix: str) -> None:
        self._check_writable()
        prefix = f"{prefix.rstrip('/')}/" if prefix.strip("/") else ""
        for key in [k async for k in self.list_prefix(prefix)]:
            await self.delete(key)

    async def list(self) -> AsyncIterator[str]:
        async for key in self.list_prefix(""):
            yield key

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        for key in list(self.written):
            if key.startswith(prefix):
                yield key
        async for key in self._base.list_prefix(prefix):
            if key not in self.written and key not in self.deleted:
                yield key

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        prefix = f"{prefix.rstrip('/')}/" if prefix.strip("/") else ""
        names = {
            key[len(prefix):].split("/", 1)[0]
            for key in self.written if key.startswith(prefix)
        }
        for name in names:
            yield name
        async for name in self._base.list_dir(prefix):
            if name in names or prefix + name in self.deleted:
                continue
            inside = f"{prefix}{name}/"
            if any(key.startswith(inside) for key in self.deleted):
                async for _key in self.list_prefix(inside):
                    break
                else:
                    continue  # nothing is left in it
            yield name


@contextmanager
def all_or_nothing(root: Group) -> Iterator[Group]:
    """``root`` to change inside the block; the changes are made at its end.

    ``root`` itself shows them once the block has ended.  Where the store
    commits by itself, or a write session is already open on ``root``, this
    is ``root`` and nothing is staged.
    """
    from zarr_vectors.core._batch_writer import _is_icechunk_store
    from zarr_vectors.core._consolidated import open_write_group
    from zarr_vectors.core.group import Group

    node = root.zarr_group
    if (
        isinstance(node.store, StagedStore)
        or _is_icechunk_store(node.store)
        or root._pending_array_metas is not None
        or root._shard_txn is not None
    ):
        yield root
        return

    refuse_pending(root)
    staged = StagedStore(node.store)
    path = node.path or "/"
    yield Group._from_zarr(open_write_group(staged, path=path, zarr_format=3))
    if not staged.written and not staged.deleted:
        return
    _record(root, staged)
    finish(root)


def journalled(change: Callable[..., Any]) -> Callable[..., Any]:
    """Run ``change(root, ...)`` in :func:`all_or_nothing`."""

    @functools.wraps(change)
    def run(root: Group, *args: Any, **kwargs: Any) -> Any:
        with all_or_nothing(root) as staged:
            return change(staged, *args, **kwargs)

    return run


def _root_key(root: Group) -> str:
    path = root.zarr_group.path
    return f"{path}/zarr.json" if path else "zarr.json"


def _root_document(root: Group) -> dict[str, Any]:
    """The root's own ``zarr.json``, as stored now."""
    found = sync(root.zarr_group.store.get(_root_key(root), default_buffer_prototype()))
    return {} if found is None else json.loads(found.to_bytes())


def _put_root_document(root: Group, document: dict[str, Any]) -> None:
    body = json.dumps(document, indent=2).encode()
    sync(root.zarr_group.store.set(
        _root_key(root), default_buffer_prototype().buffer.from_bytes(body),
    ))


def _record(root: Group, staged: StagedStore) -> None:
    """Save the staged writes in the store, then mark it."""
    key = _root_key(root)
    last = staged.written.pop(key, None)
    final = _root_document(root) if last is None else json.loads(last)
    # A copy of metadata this change has just made out of date.
    final.pop("consolidated_metadata", None)
    header = json.dumps({
        "write": [[k, len(v)] for k, v in staged.written.items()],
        "delete": sorted(staged.deleted),
        "root": final,
    }).encode()
    body = b"".join([len(header).to_bytes(8, "little"), header, *staged.written.values()])
    root.write_array(
        JOURNAL, np.frombuffer(body, dtype=np.uint8),
        chunks=(max(1, min(len(body), _CHUNK_BYTES)),), attributes={},
    )
    marked = {**final, "attributes": {**final.get("attributes", {}), EDIT_PENDING_KEY: True}}
    if last is not None:
        # Readers go by the stored root until the change is made.
        now = _root_document(root)
        now.pop("consolidated_metadata", None)
        marked = {**now, "attributes": {**now.get("attributes", {}), EDIT_PENDING_KEY: True}}
    _put_root_document(root, marked)


def is_pending(root: Group) -> bool:
    """Whether the store holds a recorded change that was not completed."""
    return bool(_root_document(root).get("attributes", {}).get(EDIT_PENDING_KEY))


def refuse_pending(root: Group) -> None:
    if is_pending(root):
        raise EditError(
            f"an earlier edit of {root.url} was interrupted; open the store for "
            f"writing again (mode='r+') to complete it first"
        )


def finish(root: Group) -> None:
    """Make the recorded writes.  Safe to repeat."""
    from zarr_vectors.core._consolidated import open_write_group

    store = root.zarr_group.store
    body = memoryview(np.asarray(root.zarr_group[JOURNAL][:]).tobytes())
    start = 8 + int.from_bytes(body[:8], "little")
    header = json.loads(bytes(body[8:start]))
    buffers = default_buffer_prototype().buffer
    writes = []
    for key, size in header["write"]:
        writes.append((key, body[start : start + size]))
        start += size

    async def write() -> None:
        await gather(store.set(k, buffers.from_bytes(bytes(v))) for k, v in writes)
        await gather(store.delete(k) for k in header["delete"])
        # A local store keeps the directory of a deleted node, which would
        # be listed as a node.
        for key in header["delete"]:
            node = key.removesuffix("/zarr.json")
            if node != key and not any(k.startswith(f"{node}/") for k, _ in writes):
                await store.delete_dir(node)

    sync(write())
    prefix = _root_key(root).removesuffix("zarr.json")
    base = root.url
    wrote(
        f"{base}/{k[len(prefix):].split('/c/')[0].removesuffix('/zarr.json')}"
        for k in (*(k for k, _ in writes), *header["delete"])
    )
    _put_root_document(root, header["root"])
    del root.zarr_group[JOURNAL]
    # What this handle knew about the store is out of date.
    root._zarr = open_write_group(store, path=root.zarr_group.path or "/", zarr_format=3)
