"""What a pyramid build leaves in the store: codecs, the recorded request,
and the ``incomplete`` marker of a killed build."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest
import zarr
from zarr.abc.codec import BytesBytesCodec

import zarr_vectors as zv
from zarr_vectors.core.store import (
    INCOMPLETE_KEY,
    building_levels,
    check_complete,
    get_resolution_level,
    list_resolution_levels,
    mark_incomplete,
    open_store,
)
from zarr_vectors.exceptions import StoreError
from zarr_vectors.multiresolution import coarsen, registry
from zarr_vectors.multiresolution.coarsen import build_pyramid, coarsen_level
from zarr_vectors.types.points import write_points
from zarr_vectors.types.polylines import write_polylines
from zarr_vectors.validate import validate

FACTORS = [(2.0, 1.0), (2.0, 1.0)]


def _store(path: str) -> str:
    rng = np.random.default_rng(0)
    lines = [
        np.clip(
            rng.uniform(0, 100, 3) + np.cumsum(rng.normal(0, 5, (12, 3)), axis=0),
            0, 99.9,
        ).astype(np.float32)
        for _ in range(40)
    ]
    write_polylines(
        path, lines, chunk_shape=(50.0,) * 3, bounds=([0.0] * 3, [100.0] * 3),
        object_attributes={"oid": np.arange(40, dtype=np.float32)},
    )
    return path


def _compressors(path: str, array: str) -> list[str]:
    codecs = zarr.open_array(f"{path}/{array}", mode="r").metadata.codecs
    codecs = getattr(codecs[0], "codecs", codecs)
    return [c.to_dict()["name"] for c in codecs if isinstance(c, BytesBytesCodec)]


def _cross_arrays(path: str) -> list[str]:
    families = ("0/links/+1", "1/links/-1", "1/links/+1", "0/links/+2")
    out = [f for f in families if os.path.isdir(f"{path}/{f}")]
    assert out
    return out


def _block(path: str, level: int) -> dict:
    return get_resolution_level(open_store(path), level).attrs.to_dict()["zarr_vectors"]


@pytest.mark.parametrize(
    "source,given,coarse,links",
    [
        ("none", None, [], ["zstd"]),
        ("zstd", None, ["zstd"], ["zstd"]),
        ("blosc", None, ["blosc"], ["blosc"]),
        ("none", "zstd", ["zstd"], ["zstd"]),
        ("zstd", "none", [], []),
    ],
)
def test_new_arrays_take_the_source_codecs(tmp_path, source, given, coarse, links):
    path = str(tmp_path / "s.zv")
    write_points(
        path, np.random.default_rng(0).uniform(0, 100, (500, 3)).astype(np.float32),
        chunk_shape=(50.0,) * 3, compressor=source,
    )
    ds = zv.open(path, mode="r+")
    assert _compressors(path, "0/vertices") == ([source] if source != "none" else [])

    kwargs = {} if given is None else {"compressor": given}
    ds.build_pyramid(factors=FACTORS, cross_level_depth=2, **kwargs)

    for array in ("1/vertices", "1/vertex_fragments", "2/vertices"):
        assert _compressors(path, array) == coarse, array
    for array in _cross_arrays(path):
        assert _compressors(path, array) == links, array


def test_each_level_records_its_request(tmp_path):
    path = _store(str(tmp_path / "s.zv"))
    build_pyramid(path, factors=[(2.0, 1.0), (1.5, 2.0)], sparsity_seed=7)
    assert _block(path, 1)["coarsen_request"] == {
        "method": "per_object", "factor": 2.0, "sparsity_factor": 1.0,
        "options": {}, "sparsity_seed": 7,
    }
    assert _block(path, 2)["coarsen_request"] == {
        "method": "per_object", "factor": 1.5, "sparsity_factor": 2.0,
        "options": {}, "sparsity_seed": 7,
    }
    assert INCOMPLETE_KEY not in _block(path, 1) | _block(path, 2)


class _Killed(BaseException):
    pass


def _run_killed_at(monkeypatch, fn, n: int) -> int:
    """Run ``fn``, failing the ``n``-th file commit and every one after it, so
    that nothing (rollback included) reaches disk past that point.  Returns
    the number of commits attempted."""
    count = 0

    def guard(real):
        def commit(*args, **kwargs):
            nonlocal count
            count += 1
            if count >= n:
                raise _Killed
            return real(*args, **kwargs)

        return commit

    with monkeypatch.context() as patch:
        for name in ("replace", "rename", "unlink", "remove"):
            patch.setattr(os, name, guard(getattr(os, name)))
        patch.setattr(shutil, "rmtree", guard(shutil.rmtree))
        try:
            fn()
        except _Killed:
            pass
    return count


def _level_state(path: str, i: int) -> tuple:
    ds = zv.open(path)
    return i, ds.level(i).vertex_count, ds.read(level=i).positions.tobytes()


def _state(path: str) -> list:
    return [_level_state(path, i) for i in zv.open(path).levels]


def test_a_killed_build_is_marked_and_a_rerun_replaces_it(tmp_path, monkeypatch):
    base = _store(str(tmp_path / "base.zv"))
    path = str(tmp_path / "s.zv")

    def build():
        build_pyramid(open_store(path, mode="r+"), factors=FACTORS)

    shutil.copytree(base, path)
    total = _run_killed_at(monkeypatch, build, 10**9)
    finished = _state(path)

    marked = 0
    for n in range(1, total + 1, max(1, total // 30)):
        shutil.rmtree(path)
        shutil.copytree(base, path)
        _run_killed_at(monkeypatch, build, n)

        root = open_store(path)
        done = True
        for level in list_resolution_levels(root)[1:]:
            group = get_resolution_level(root, level, allow_incomplete=True)
            if "zarr_vectors" not in group.attrs.to_dict():
                done = False  # killed before the level had metadata
                continue
            try:
                check_complete(group)
            except StoreError:
                marked += 1
                done = False
            else:
                # A level without the marker reads as the finished one.
                assert _level_state(path, level) == finished[level], n

        try:
            build()
        except Exception as error:
            # Only a build killed after its last marker was cleared stays.
            assert done and "already exists" in str(error), n
        assert _state(path) == finished, n
    assert marked


def test_coarsen_level_refuses_an_unfinished_source(tmp_path):
    path = _store(str(tmp_path / "s.zv"))
    coarsen_level(path, 0, 1, coarsen_factor=2.0)
    group = get_resolution_level(open_store(path, mode="r+"), 1)
    block = group.attrs.to_dict()["zarr_vectors"]
    group.attrs.update({"zarr_vectors": {**block, INCOMPLETE_KEY: "test"}})

    with pytest.raises(StoreError, match="incomplete"):
        coarsen_level(path, 1, 2, coarsen_factor=2.0)
    coarsen_level(path, 0, 1, coarsen_factor=2.0)  # replaces the marked level
    check_complete(get_resolution_level(open_store(path), 1))


def test_memory_does_not_follow_the_number_of_empty_bins(tmp_path):
    # 260,000 bins, 2,000 of them occupied: one record per bin costs tens of MB.
    path = str(tmp_path / "s.zv")
    positions = np.random.default_rng(0).uniform(0, 100, (2000, 3))
    write_points(
        path, positions.astype(np.float32), chunk_shape=(50.0,) * 3,
        bounds=([0.0] * 3, [100.0] * 3), bin_shape=(50 / 32,) * 3,
    )
    tracemalloc.start()
    try:
        build_pyramid(path, factors=[(2.0, 1.0)])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20e6, f"{peak / 1e6:.0f} MB"


def test_a_rerun_clears_a_half_created_link_family(tmp_path):
    # What a kill during the creation of links/+1 leaves behind: a marked
    # level, and a family directory holding only the temporary file of its
    # metadata.
    path = _store(str(tmp_path / "s.zv"))
    build_pyramid(path, factors=[(2.0, 1.0)])
    group = get_resolution_level(open_store(path, mode="r+"), 1)
    block = group.attrs.to_dict()["zarr_vectors"]
    group.attrs.update({"zarr_vectors": {**block, INCOMPLETE_KEY: "test"}})
    shutil.rmtree(f"{path}/0/links/+1")
    os.makedirs(f"{path}/0/links/+1")
    with open(f"{path}/0/links/+1/zarr.0123456789abcdef.partial", "w"):
        pass

    build_pyramid(path, factors=[(2.0, 1.0)])

    report = validate(path, level=5)
    assert report.ok, report.errors


_READ_LEVEL = """
import sys
from zarr_vectors.core.store import get_resolution_level, open_store
get_resolution_level(open_store(sys.argv[1]), int(sys.argv[2]))
"""


def test_a_registered_method_reads_its_source_from_other_processes(tmp_path, monkeypatch):
    path = _store(str(tmp_path / "s.zv"))
    monkeypatch.setattr(registry, "_COARSEN_STRATEGIES", dict(registry._COARSEN_STRATEGIES))
    sources = []

    def method(store_path, source_level, target_level, **kwargs):
        subprocess.run(
            [sys.executable, "-c", _READ_LEVEL, path, str(source_level)], check=True,
        )
        sources.append(source_level)
        names = ("coarsen_factor", "sparsity_factor", "sparsity_strategy", "sparsity_seed")
        kwargs = {k: kwargs[k] for k in names}
        return coarsen._per_object_coarsen(
            store_path=store_path, source_level=source_level,
            target_level=target_level, request={}, **kwargs,
        )

    registry.register_coarsen_strategy("reads_elsewhere", method)
    build_pyramid(path, factors=FACTORS, method="reads_elsewhere")
    assert sources == [0, 1]
    for level in (1, 2):
        assert INCOMPLETE_KEY not in _block(path, level)
    assert validate(path, level=5).ok


def test_a_marked_level_is_read_only_while_its_store_is_being_built(tmp_path):
    paths = [_store(str(tmp_path / name)) for name in ("a.zv", "b.zv")]
    for path in paths:
        mark_incomplete(get_resolution_level(open_store(path, mode="r+"), 0), "test")
    first, second = (open_store(path) for path in paths)
    with building_levels(first):
        get_resolution_level(first, 0)
        with pytest.raises(StoreError, match="incomplete"):
            get_resolution_level(second, 0)
    with pytest.raises(StoreError, match="incomplete"):
        get_resolution_level(first, 0)
