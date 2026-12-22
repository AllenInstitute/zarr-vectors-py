"""An edit killed at any write leaves the store as it was, or completes when
the store is next opened for writing."""

from __future__ import annotations

import os
import shutil
import sys
import warnings

import numpy as np
import pytest
from zarr.storage import MemoryStore

import zarr_vectors as zv
from zarr_vectors.core import _journal
from zarr_vectors.core.metadata import EDIT_PENDING_KEY
from zarr_vectors.core.store import open_store
from zarr_vectors.exceptions import EditError
from zarr_vectors.ops import materialise_object_links_explicit
from zarr_vectors.validate import validate

N = 30


def _make(target, kind="graph", **lay):
    ds = zv.create(target, schema=zv.Schema(
        ndim=3, bounds=([0.0] * 3, [100.0] * 3), kind=kind, position_dtype="float64",
        layout=zv.Layout(cells=[3, 3, 3], **lay),
    ))
    r = np.random.default_rng(1)
    pos = r.random((N, 3)) * 99 + 0.5
    ids = np.arange(N)
    if kind == "graph":
        ds.add_graph(
            pos, np.c_[np.arange(1, N), np.arange(N - 1)], attributes={"i": ids},
            edge_attributes={"w": np.arange(N - 1.0)},
        )
    else:
        ds.add_polylines(np.split(pos, 3), attributes={"i": np.split(ids, 3)})
    return pos


def _edit(target, pos):
    with zv.open(target, mode="r+").editing() as edit:
        edit.move_vertex(at=pos[4].tolist(), to=99.5 - pos[4])
        edit.remove_vertex(at=pos[9].tolist())


def _state(target):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = zv.open(target)
        out = ds.read()
        ids = out.attributes["i"].tolist()
        rows = sorted((i, *p) for i, p in zip(ids, out.positions.tolist()))
        if ds.kind_of() == "graph":
            edges = sorted(
                (*sorted(ids[v] for v in e), w)
                for e, w in zip(out.edges.tolist(), out.edge_attributes["w"].tolist())
            )
        else:
            edges = [
                ds.read(objects=[o]).attributes["i"].tolist()
                for o in ds.level(0).objects.ids().tolist()
            ]
    return rows, edges


_CHANGES = {"os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.link", "shutil.rmtree"}


def _run_until(k, path, work):
    """Fork, run ``work`` and die just before its ``k``-th change of ``path``;
    the exit code is 0 when it made fewer."""
    pid = os.fork()
    if pid:
        return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    try:
        left = [k]

        def hook(event, args):
            if event in _CHANGES:
                where = str(args[-1] if event == "os.rename" else args[0])
            elif event == "open" and isinstance(args[2], int) and args[2] & 3:
                where = str(args[0])
            else:
                return
            if where.startswith(path):
                left[0] -= 1
                if left[0] == 0:
                    os._exit(9)

        sys.addaudithook(hook)
        work()
        os._exit(0)
    except BaseException:  # noqa: BLE001 - the parent sees the code
        os._exit(3)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind, lay, part", [
    *(("graph", {}, p) for p in range(3)),
    *(("polyline", {"shard_cells": 2}, p) for p in range(3)),
])
def test_killed_at_any_write(tmp_path, kind, lay, part):
    source, run = str(tmp_path / "source"), str(tmp_path / "run")
    pos = _make(source, kind, **lay)
    before = _state(source)
    shutil.copytree(source, run)
    _edit(run, pos)
    after = _state(run)
    assert before != after

    seen, k = set(), 1 + 4 * part
    while True:
        shutil.rmtree(run)
        shutil.copytree(source, run)
        code = _run_until(k, run, lambda: _edit(run, pos))
        if code == 0:
            break
        assert code == 9
        # Killed again while it completes the edit.
        _run_until(2 + k % 7, run, lambda: zv.open(run, mode="r+"))
        zv.open(run, mode="r+")
        state = _state(run)
        assert state in (before, after), k
        seen.add(state == after)
        report = validate(run, level=5)
        assert report.ok, (k, report.errors)
        k += 12
    assert seen == {False, True}


class _Failing(MemoryStore):
    """Fails its ``allowed``-th write from now."""

    allowed: int | None = None

    async def set(self, key, value, byte_range=None):
        if self.allowed is not None:
            self.allowed -= 1
            if self.allowed < 0:
                raise OSError("disk full")
        await super().set(key, value)


def _interrupted():
    store = _Failing()
    pos = _make(store)
    before = _state(store)
    ds = zv.open(store, mode="r+")
    with pytest.raises(OSError, match="disk full"), ds.editing() as edit:
        edit.move_vertex(at=pos[4].tolist(), to=99.5 - pos[4])
        store.allowed = 8  # past the journal and the mark
    store.allowed = None
    return store, before, ds, pos


def test_a_failed_write_is_reported_and_completed_on_reopening():
    store, before, ds, pos = _interrupted()
    with pytest.warns(UserWarning, match="an edit of this store was interrupted"):
        root = open_store(store)
    assert root.attrs[EDIT_PENDING_KEY]
    with pytest.warns(UserWarning):
        report = validate(store, level=1)
    assert any("edit was interrupted" in e for e in report.errors)
    # A handle from before cannot stack another edit on the unfinished one.
    with (
        pytest.raises(EditError, match="earlier edit"),
        ds.editing() as edit,
    ):
        edit.set_attribute("i", 3, at=pos[20].tolist())

    root = open_store(store, mode="r+")
    assert EDIT_PENDING_KEY not in root.attrs
    assert not any(_journal.JOURNAL in key for key in store._store_dict)
    assert _state(store) != before
    assert validate(store, level=5).ok


def test_an_error_while_preparing_writes_nothing(monkeypatch):
    store = MemoryStore()
    pos = _make(store)
    before = {k: v.to_bytes() for k, v in store._store_dict.items()}
    from zarr_vectors.ops.edit import EditSession

    def fail(self, *args):
        raise RuntimeError("late failure")

    monkeypatch.setattr(EditSession, "_flush_level_facts", fail)
    with pytest.raises(RuntimeError, match="late failure"):
        _edit(store, pos)
    assert {k: v.to_bytes() for k, v in store._store_dict.items()} == before


def test_a_deleted_node_leaves_no_directory(tmp_path):
    path = str(tmp_path / "s.zv")
    _make(path)
    root = open_store(path, mode="r+")
    with _journal.all_or_nothing(root) as staged:
        level = staged["0"]
        level.delete_subtree("link_attributes/w")
        assert "w" not in list(staged["0"]["link_attributes"].children())
        assert os.path.isdir(f"{path}/0/link_attributes/w")
    assert not os.path.exists(f"{path}/0/link_attributes/w")
    assert "w" not in list(root["0"]["link_attributes"].children())


def test_consolidated_metadata_does_not_outlive_an_edit(tmp_path):
    from zarr_vectors.building import consolidate

    path = str(tmp_path / "s.zv")
    pos = _make(path)
    consolidate(path)
    _edit(path, pos)
    assert open_store(path).zarr_group.metadata.consolidated_metadata is None
    assert len(zv.open(path).read().positions) == N - 1


def test_materialised_links_are_one_change():
    store = MemoryStore()
    _make(store, "polyline")
    root = open_store(store, mode="r+")
    before = _state(store)
    with _journal.all_or_nothing(root) as staged:
        materialise_object_links_explicit(staged, 0, object_id=1)
        assert _state(store) == before
    assert _state(store)[0] == before[0]
