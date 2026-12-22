"""Threads that write different segments of the same link cells.

Until format 0.11 each segment was an array of its own, and callers give each
one its own thread.  The segments of a cell now share it.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pytest

from zarr_vectors.building import (
    create_links_array,
    create_links_family,
    finalize_links,
    get_resolution_level,
    list_link_offsets,
    open_store,
    read_link_arrays,
    write_chunk_links,
    write_link_cells,
)
from zarr_vectors.sharding import shard_store
from zarr_vectors.types.points import write_points

CELLS = list(product(range(4), repeat=3))
OFFSETS = [o for o in product((-1, 0, 1), repeat=3) if o != (0, 0, 0)]


@pytest.fixture(autouse=True)
def switch_threads_often():
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    yield
    sys.setswitchinterval(before)


def _store(tmp_path) -> str:
    path = str(tmp_path / "s.zv")
    points = np.stack(np.meshgrid(*[np.arange(4) * 25 + 12.5] * 3), -1).reshape(-1, 3)
    write_points(
        path, points.astype(np.float32), chunk_shape=(25.0,) * 3,
        bounds=([0.0] * 3, [100.0] * 3),
    )
    return path


def _level(path: str):
    return get_resolution_level(open_store(path, mode="r+"), 0)


def _in_threads(fn, items) -> None:
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fn, items))


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("sharded", [True, False])
@pytest.mark.parametrize("record_presence", [True, False])
def test_a_thread_per_segment_loses_nothing(tmp_path, batched, sharded, record_presence):
    path = _store(tmp_path)
    create_links_family(
        _level(path), delta=0, link_width=2, sid_ndim=3, directed=True,
    )
    if sharded:
        shard_store(path, shard_shape=(2, 2, 2))
    cells = CELLS if batched else CELLS[:4]

    def write(item) -> None:
        number, offset = item
        level = _level(path)

        def cells_of_one_segment() -> None:
            create_links_array(
                level, link_width=2, delta=0, sid_ndim=3, offsets=[offset], directed=True,
            )
            for cell in cells:
                write_chunk_links(
                    level, cell, [np.array([[number, number]])], delta=0,
                    offsets=[offset], record_presence=record_presence,
                )

        if batched:
            with level.batched_writes():
                cells_of_one_segment()
        else:
            cells_of_one_segment()

    _in_threads(write, enumerate(OFFSETS))

    level = _level(path)
    assert len(list_link_offsets(level, 0)) == len(OFFSETS)
    if not record_presence:
        finalize_links(level, delta=0)
    _, vertices = read_link_arrays(level, delta=0)
    counts = np.bincount(vertices[:, 0], minlength=len(OFFSETS))
    assert counts.tolist() == [len(cells)] * len(OFFSETS)


def test_write_link_cells_from_threads(tmp_path):
    path = _store(tmp_path)
    create_links_family(
        _level(path), delta=0, link_width=2, sid_ndim=3, directed=True,
    )
    centre = (1, 1, 1)
    targets = [tuple(c + o for c, o in zip(centre, off)) for off in OFFSETS if off > (0, 0, 0)]

    def write(item) -> None:
        number, target = item
        write_link_cells(
            _level(path), [[(centre, number), (target, number)]], sid_ndim=3, delta=0,
            directed=True,
        )

    _in_threads(write, enumerate(targets))
    finalize_links(_level(path), delta=0)
    _, vertices = read_link_arrays(_level(path), delta=0)
    assert sorted(vertices[:, 0].tolist()) == list(range(len(targets)))
