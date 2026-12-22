"""A store that records the requests a read makes of it."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from zarr.storage import LocalStore, WrapperStore


class CountingStore(WrapperStore):
    """``LocalStore`` behind a wrapper, so reads take the remote-store path.

    ``log`` holds ``(key, bytes returned)`` per ``get``; ``peak`` is the
    most ``get`` calls ever in flight at once.
    """

    def __init__(self, store: Any, stats: dict[str, Any] | None = None) -> None:
        super().__init__(store)
        self.stats = stats or {"log": [], "inflight": 0, "peak": 0}

    @classmethod
    def open(cls, path: str | Path) -> CountingStore:
        return cls(LocalStore(path, read_only=True))

    def with_read_only(self, read_only: bool = False) -> CountingStore:
        return type(self)(self._store.with_read_only(read_only), self.stats)

    def _with_store(self, store: Any) -> CountingStore:
        return type(self)(store, self.stats)

    async def get(self, key: str, prototype: Any = None, byte_range: Any = None) -> Any:
        stats = self.stats
        stats["inflight"] += 1
        stats["peak"] = max(stats["peak"], stats["inflight"])
        try:
            await asyncio.sleep(0)
            got = await self._store.get(key, prototype, byte_range)
        finally:
            stats["inflight"] -= 1
        stats["log"].append((key, 0 if got is None else len(got)))
        return got

    @property
    def log(self) -> list[tuple[str, int]]:
        return self.stats["log"]

    def data_gets(self, part: str = "") -> list[str]:
        """Keys of the non-metadata objects read, those containing ``part``."""
        return [k for k, _ in self.log if not k.endswith("zarr.json") and part in k]

    def clear(self) -> None:
        self.stats["log"].clear()
        self.stats["peak"] = 0
