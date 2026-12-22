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

from zarr_vectors.core._fork import renew_after_fork

#: The unit that stands for an array's ``zarr.json``.
META = "zarr.json"

_changed = threading.Condition()
#: What is held, and by which section.
_busy: dict[tuple[str, Hashable], object] = {}
_held = threading.local()


def _held_here() -> dict[tuple[str, Hashable], object]:
    """After a fork: only what the thread that survives it was holding."""
    mine = _held.__dict__.get("units", ())
    return {unit: section for unit, section in _busy.items() if unit in mine}


renew_after_fork(globals(), _changed=threading.Condition, _busy=_held_here)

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
    section = object()
    # Everything from the first unit taken is under the ``try``: an interrupt
    # that left a unit taken would stop every later write of that cell.
    try:
        with _changed:
            _changed.wait_for(lambda: need.isdisjoint(_busy))
            _busy.update(dict.fromkeys(need, section))
            mine |= need
        yield
    finally:
        with _changed:
            for unit in need:
                if _busy.get(unit) is section:
                    _versions.setdefault(unit[0], [0, 0])[unit[1] != META] += 1
                    del _busy[unit]
                    mine.discard(unit)
            _changed.notify_all()


def wrote(arrays: Iterable[str]) -> None:
    """Record writes of these arrays that did not go through :func:`exclusive`."""
    with _changed:
        for array in set(arrays):
            counts = _versions.setdefault(array, [0, 0])
            counts[0] += 1
            counts[1] += 1


def version(array: str) -> tuple[int, int]:
    """How often this process has written ``array``'s metadata and cells."""
    meta, cells = _versions.get(array, (0, 0))
    return meta, cells
