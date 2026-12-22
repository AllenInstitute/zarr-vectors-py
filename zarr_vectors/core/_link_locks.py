"""Exclusion between threads that write the same link cells.

A links cell holds every segment of its source chunk, so writing one segment
reads the cell, changes it and writes it back; declaring a segment does the same
to the array's ``zarr.json``.  Until format 0.11 each segment was an array of its
own, and callers write different segments from different threads.  These
sections keep that safe within one process.  Between processes, the rule is
that no two of them write one cell (one shard, when sharded).

A thread takes everything a section needs at once.  While it holds cells it may
go on to take :data:`META`, never the reverse, so no two threads wait on each
other.
"""

from __future__ import annotations

import threading
from collections.abc import Hashable, Iterable, Iterator
from contextlib import contextmanager

#: The unit that stands for an array's ``zarr.json``.
META = "zarr.json"

_changed = threading.Condition()
_busy: set[tuple[str, Hashable]] = set()
_held = threading.local()

#: ``{array: [metadata writes, cell writes]}`` of this process, by which a
#: handle knows that what it cached about the array is out of date.
_versions: dict[str, list[int]] = {}


@contextmanager
def exclusive(units: Iterable[tuple[str, Hashable]]) -> Iterator[None]:
    """Hold ``(array, unit)`` pairs, waiting for other threads' to be free.
    What this thread holds already is not taken again."""
    mine: set[tuple[str, Hashable]] = _held.__dict__.setdefault("units", set())
    need = set(units) - mine
    if not need:
        yield
        return
    with _changed:
        _changed.wait_for(lambda: _busy.isdisjoint(need))
        _busy.update(need)
    mine |= need
    try:
        yield
    finally:
        mine -= need
        with _changed:
            for array, unit in need:
                _versions.setdefault(array, [0, 0])[unit != META] += 1
            _busy.difference_update(need)
            _changed.notify_all()


def version(array: str) -> tuple[int, int]:
    """How often this process has written ``array``'s metadata and cells."""
    meta, cells = _versions.get(array, (0, 0))
    return meta, cells
