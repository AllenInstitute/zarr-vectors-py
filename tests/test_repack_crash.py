"""Repacking and re-binning never hold the only copy of the data in memory.

Each operation runs in a forked child that ``os._exit``s before its n-th
filesystem commit (rename, unlink, tree removal), for n across the whole run.
Afterwards a read gives the original data or raises, and running the operation
again gives the original data.  Also: repacking keeps the cells' codecs, and
works on a store that cannot rename (Icechunk).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.exceptions import StoreError
from zarr_vectors.rechunk import rebin_level
from zarr_vectors.sharding import reshard, shard_store, unshard_store
from zarr_vectors.types.points import read_points, write_points

BOUNDS = ([0.0] * 3, [100.0] * 3)
POINTS = 120


def _make(path: Path, **kwargs) -> Path:
    pos = np.random.default_rng(1).uniform(1, 99, (POINTS, 3)).astype("float32")
    write_points(path, pos, chunk_shape=(50.0,) * 3, bounds=BOUNDS,
                 vertex_attributes={"i": np.arange(POINTS, dtype="float32")}, **kwargs)
    return path


def _rows(path) -> np.ndarray:
    """Every (position, attribute) row, in attribute order."""
    got = read_points(str(path), attribute_names=["i"])
    ids = np.asarray(got["vertex_attributes"]["i"]).ravel()
    return np.column_stack([ids, got["positions"]])[np.argsort(ids)]


def _run(op, path, crash_at: int) -> str:
    """``op(path)`` in a child that dies before its ``crash_at``-th commit."""
    pid = os.fork()
    if pid == 0:
        count = 0

        def counted(real):
            def call(*args, **kwargs):
                nonlocal count
                count += 1
                if count == crash_at:
                    os._exit(17)
                return real(*args, **kwargs)
            return call

        os.replace, os.rename = counted(os.replace), counted(os.rename)
        os.unlink, os.remove = counted(os.unlink), counted(os.remove)
        shutil.rmtree = counted(shutil.rmtree)
        try:
            op(str(path))
        except BaseException:
            os._exit(1)
        os._exit(0)
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    assert code in (0, 17), f"the operation failed in the child (exit {code})"
    return "killed" if code == 17 else "done"


def _sharded(path: Path) -> None:
    shard_store(str(path), shard_shape=2)


OPERATIONS = {
    "shard": (None, lambda p: shard_store(p, shard_shape=2)),
    "unshard": (_sharded, unshard_store),
    "reshard": (_sharded, lambda p: reshard(p, 1)),
    "rebin": (None, lambda p: rebin_level(p, (12.5,) * 3)),
    "rebin_sharded": (_sharded, lambda p: rebin_level(p, (12.5,) * 3)),
    "object_layer": (None, lambda p: shard_store(p, shard_shape=2, object_shard_rows=65536)),
}


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("name", OPERATIONS)
def test_a_kill_at_any_commit_loses_nothing(tmp_path, name):
    setup, op = OPERATIONS[name]
    objects = {"object_ids": np.arange(POINTS) // 10} if name == "object_layer" else {}
    base = _make(tmp_path / "base.zv", **objects)
    if setup:
        setup(base)

    def state(path):
        if not objects:
            return _rows(path)
        one = read_points(str(path), object_ids=[3])["positions"]
        return np.vstack([_rows(path)[:, 1:], np.sort(np.vstack(one), axis=0)])

    want = state(base)
    work = tmp_path / "work.zv"
    n, outcome = 0, "killed"
    while outcome == "killed":
        n += 1
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(base, work)
        outcome = _run(op, work, n)
        try:
            between = state(work)
        except StoreError as exc:  # part way through switching: refused, not wrong
            assert "run " in str(exc), f"commit {n}: {exc}"
        else:
            np.testing.assert_array_equal(between, want, err_msg=f"commit {n}")
        op(str(work))
        np.testing.assert_array_equal(state(work), want, err_msg=f"rerun after commit {n}")
        assert not list(work.rglob("__set_octree")), f"scratch left after commit {n}"
    assert n > 5


def test_an_interrupted_rebin_is_finished_by_shard_store(tmp_path, monkeypatch):
    """Its bin metadata too: any coordinator call completes another's swap."""
    path = _make(tmp_path / "s.zv")
    want = _rows(path)
    import zarr_vectors.sharding.swap as swap

    def die(root, after):
        raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(swap, "_apply_after", die)
        rebin_level(path, (12.5,) * 3)
    with pytest.raises(StoreError, match="interrupted"):
        get_resolution_level(open_store(str(path)), 0)
    shard_store(str(path), shard_shape=2)
    np.testing.assert_array_equal(_rows(path), want)
    root = json.loads((path / "zarr.json").read_text())["attributes"]["zarr_vectors"]
    assert root["base_bin_shape"] == [12.5] * 3


def test_rebin_stops_on_a_damaged_cell_and_changes_nothing(tmp_path):
    path = _make(tmp_path / "s.zv")
    cell = path / "0" / "vertices" / "c" / "0" / "0" / "0"
    cell.write_bytes(cell.read_bytes()[:-5])
    before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    with pytest.raises(Exception):  # noqa: B017 - whatever the codec raises
        rebin_level(path, (12.5,) * 3)
    after = {p: p.read_bytes() for p in path.rglob("*")
             if p.is_file() and "__set_octree" not in p.parts}
    assert after == before


def _cell_codecs(path: Path) -> dict[str, list[str]]:
    out = {}
    for doc in path.glob("0/**/zarr.json"):
        meta = json.loads(doc.read_text())
        if meta["node_type"] != "array" or meta["data_type"] != "variable_length_bytes":
            continue
        codecs = meta["codecs"]
        if "codecs" in codecs[0].get("configuration", {}):
            codecs = codecs[0]["configuration"]["codecs"]
        out[doc.parent.relative_to(path).as_posix()] = [c["name"] for c in codecs]
    return out


def test_repacking_keeps_the_cell_codecs(tmp_path):
    path = _make(tmp_path / "s.zv", compressor="zstd")
    born = _cell_codecs(path)
    assert born["0/vertices"] == ["vlen-bytes", "zstd"]
    for op in (lambda: shard_store(str(path), shard_shape=2),
               lambda: reshard(str(path), 4),
               lambda: unshard_store(str(path))):
        op()
        assert _cell_codecs(path) == born


def test_compressor_overrides_the_cell_codecs(tmp_path):
    path = _make(tmp_path / "s.zv", compressor="zstd")
    want = _rows(path)
    shard_store(str(path), shard_shape=2, compressor="none")
    assert _cell_codecs(path)["0/vertices"] == ["vlen-bytes"]
    shard_store(str(path), shard_shape=2, compressor="blosc")  # same shape, new codec
    assert _cell_codecs(path)["0/vertices"] == ["vlen-bytes", "blosc"]
    unshard_store(str(path), compressor="zstd")
    assert _cell_codecs(path)["0/vertices"] == ["vlen-bytes", "zstd"]
    np.testing.assert_array_equal(_rows(path), want)


def test_repacking_on_icechunk_keeps_every_cell(tmp_path):
    icechunk = pytest.importorskip("icechunk")
    from zarr_vectors.sharding import set_octree

    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    session = repo.writable_session("main")
    pos = np.random.default_rng(1).uniform(1, 99, (POINTS, 3)).astype("float32")
    write_points(session.store, pos, chunk_shape=(50.0,) * 3, bounds=BOUNDS,
                 vertex_attributes={"i": np.arange(POINTS, dtype="float32")})

    def rows():
        got = read_points(session.store, attribute_names=["i"])
        ids = np.asarray(got["vertex_attributes"]["i"]).ravel()
        return np.column_stack([ids, got["positions"]])[np.argsort(ids)]

    want = rows()
    shard_store(session.store, shard_shape=2)
    np.testing.assert_array_equal(rows(), want)
    with pytest.raises(StoreError, match="Icechunk"):
        set_octree(session.store, True)
    np.testing.assert_array_equal(rows(), want)
    unshard_store(session.store)
    np.testing.assert_array_equal(rows(), want)
