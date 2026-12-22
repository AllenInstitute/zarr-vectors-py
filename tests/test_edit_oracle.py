"""Random vertex and object edits, checked against a plain model.

Every vertex carries a ``uid`` attribute, so each stored row can be traced
to the model after any sequence of edits.  After each flush the model and
the store must agree on every object's vertices and attributes, on the
links between them, and on the vertex counts, and the store must pass
``validate(level=5)``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from zarr_vectors.core.arrays import (
    read_chunk_vertices,
    read_link_attributes,
    read_links,
    read_object_manifest,
)
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.ops import EditSession
from zarr_vectors.types.graphs import read_graph, write_graph
from zarr_vectors.types.points import write_points
from zarr_vectors.types.polylines import read_polylines, write_polylines
from zarr_vectors.validate import validate

CHUNK = 10.0
BOUNDS = ([0.0, 0.0, 0.0], [40.0, 40.0, 40.0])
N_OBJECTS = 5
PER_OBJECT = 9


def _walk(rng: np.random.Generator) -> np.ndarray:
    steps = rng.normal(0, 3.0, size=(PER_OBJECT, 3))
    start = rng.uniform(8, 32, size=3)
    return np.clip(start + np.cumsum(steps, axis=0), 0.5, 39.5).astype(np.float32)


def _attrs(uids: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "uid": uids.astype(np.int64),
        "val": (uids * 0.5).astype(np.float32),
        "vec": np.stack([uids, uids + 1, uids + 2], axis=1).astype(np.float32),
    }


class Model:
    """``objects[oid]`` is a list of ``[uid, pos, val, vec]``; edges are uid pairs."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.objects: dict[int, list] = {}
        self.edges: dict[int, set] = {}
        self.weights: dict[tuple, float] = {}
        self.next_uid = N_OBJECTS * PER_OBJECT

    def add_object(self, oid: int, positions: np.ndarray) -> None:
        uids = np.arange(PER_OBJECT) + oid * PER_OBJECT
        values = _attrs(uids)
        self.objects[oid] = [
            [int(u), p.astype(np.float32), float(v), tuple(w)]
            for u, p, v, w in zip(uids, positions, values["val"], values["vec"])
        ]

    def uids(self, oid: int) -> list[int]:
        return [row[0] for row in self.objects[oid]]


def _weight(a: int, b: int) -> float:
    return float(a * 1000 + b)


def _build(kind: str, path: str, rng: np.random.Generator, shard) -> Model:
    model = Model(kind)
    walks = [_walk(rng) for _ in range(N_OBJECTS)]
    for oid, walk in enumerate(walks):
        model.add_object(oid, walk)
    common = dict(chunk_shape=(CHUNK,) * 3, bounds=BOUNDS, shard_shape=shard)
    uids = np.arange(N_OBJECTS * PER_OBJECT)
    if kind == "polyline":
        per_line = [_attrs(uids[i * PER_OBJECT:(i + 1) * PER_OBJECT])
                    for i in range(N_OBJECTS)]
        write_polylines(
            path, walks,
            vertex_attributes={k: [a[k] for a in per_line] for k in per_line[0]},
            **common,
        )
    elif kind == "points":
        write_points(
            path, np.concatenate(walks), vertex_attributes=_attrs(uids),
            object_ids=np.repeat(np.arange(N_OBJECTS), PER_OBJECT), **common,
        )
    else:
        edges = []
        for oid in range(N_OBJECTS):
            base = oid * PER_OBJECT
            for j in range(1, PER_OBJECT):
                parent = j - 1 if j % 4 else max(j - 3, 0)
                edges.append((base + j, base + parent))
        edges = np.asarray(edges)
        extra = {}
        if kind == "graph":
            extra["link_attributes"] = {
                "w": np.array([_weight(min(e), max(e)) for e in edges], np.float32),
            }
            model.weights = {
                (int(min(e)), int(max(e))): _weight(min(e), max(e)) for e in edges
            }
        write_graph(
            path, np.concatenate(walks), edges, kind=kind,
            object_ids=np.repeat(np.arange(N_OBJECTS), PER_OBJECT),
            vertex_attributes=_attrs(uids), **common, **extra,
        )
    return model


def _expected_edges(model: Model, path: str) -> None:
    """Initial edges, per object, as unordered uid pairs."""
    if model.kind == "points":
        return
    for oid in model.objects:
        base = oid * PER_OBJECT
        model.edges[oid] = {
            frozenset((base + j, base + (j - 1 if j % 4 else max(j - 3, 0))))
            if model.kind != "polyline" else frozenset((base + j, base + j - 1))
            for j in range(1, PER_OBJECT)
        }


def _check(model: Model, path: str) -> None:
    root = open_store(path, mode="r")
    level = get_resolution_level(root, 0)
    cache: dict = {}

    def chunk(cc):
        if cc not in cache:
            groups = read_chunk_vertices(level, cc, dtype=np.float32, ndim=3)
            key = ".".join(str(c) for c in cc)
            cuts = np.cumsum([len(g) for g in groups])[:-1]
            columns = {}
            for name, dtype, shape in (
                ("uid", np.int64, (-1,)), ("val", np.float32, (-1,)),
                ("vec", np.float32, (-1, 3)),
            ):
                raw = level.read_bytes(f"vertex_attributes/{name}", key)
                flat = np.frombuffer(raw, dtype=dtype).reshape(shape)
                assert len(flat) == sum(len(g) for g in groups), (name, cc)
                columns[name] = np.split(flat, cuts)
            cache[cc] = (groups, columns)
        return cache[cc]

    owner: dict[tuple, tuple] = {}  # (chunk, row) -> (object, uid)
    stored: set = set()  # skeletons: implied edges
    for oid, rows in model.objects.items():
        got = []
        for cc, f in read_object_manifest(level, oid):
            cc = tuple(int(c) for c in cc)
            groups, columns = chunk(cc)
            start = sum(len(g) for g in groups[:f])
            for name, column in columns.items():
                assert len(column[f]) == len(groups[f]), (name, cc, f)
            for j, pos in enumerate(groups[f]):
                uid = int(columns["uid"][f][j])
                got.append([
                    uid, pos, float(columns["val"][f][j]),
                    tuple(columns["vec"][f][j]),
                ])
                owner[(cc, start + j)] = (oid, uid)
                assert tuple(np.floor(pos / CHUNK).astype(int)) == cc
        want = rows
        if model.kind != "polyline":
            got, want = (sorted(x, key=lambda r: r[0]) for x in (got, want))
        assert [r[0] for r in got] == [r[0] for r in want], f"object {oid}"
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a[1], b[1])
            np.testing.assert_array_equal([a[2], *a[3]], [b[2], *b[3]])

    total = sum(len(r) for r in model.objects.values())
    assert level.attrs.to_dict()["zarr_vectors"]["vertex_count"] == total

    if model.kind == "points":
        result = validate(path, level=5)
        assert result.ok, result.errors
        return

    pairs = []  # (object, child or first uid, second uid)
    for record in read_links(level):
        (oid_a, a), (oid_b, b) = (
            owner[(tuple(int(c) for c in cc), int(row))] for cc, row in record
        )
        assert oid_a == oid_b, f"link joins objects {oid_a} and {oid_b}"
        pairs.append((oid_a, a, b))
    actual = [(oid, frozenset((a, b))) for oid, a, b in pairs]
    assert len(actual) == len(set(actual)), "duplicate link record"

    want = set()
    stored = set(actual)
    for oid, rows in model.objects.items():
        if not rows:
            continue
        if model.kind == "polyline":
            want |= {
                (oid, frozenset((a[0], b[0])))
                for a, b in zip(rows[:-1], rows[1:])
                if tuple(a[1] // CHUNK) != tuple(b[1] // CHUNK)
            }
            continue
        want |= {(oid, edge) for edge in model.edges.get(oid, ())}
        if model.kind == "skeleton":
            children = {a for o, a, _b in pairs if o == oid}
            for cc, f in read_object_manifest(level, oid):
                _groups, columns = chunk(tuple(int(c) for c in cc))
                ids = columns["uid"][f].tolist()
                stored |= {
                    (oid, frozenset((ids[j], ids[j - 1])))
                    for j in range(1, len(ids)) if ids[j] not in children
                }
    assert stored == want, (stored - want, want - stored)
    if model.kind == "graph":
        weights = np.asarray(read_link_attributes(level, "w", dtype=np.float32)).reshape(-1)
        assert len(weights) == len(pairs)
        for (_oid, a, b), w in zip(pairs, weights):
            assert float(w) == model.weights[(min(a, b), max(a, b))]

    _check_public_reader(model, path, len(want))
    result = validate(path, level=5)
    assert result.ok, result.errors


def _check_public_reader(model: Model, path: str, n_edges: int) -> None:
    live = {oid: rows for oid, rows in model.objects.items() if rows}
    if model.kind == "polyline":
        for oid, rows in live.items():
            got = np.concatenate(read_polylines(path, object_ids=[oid])["polylines"][0])
            np.testing.assert_array_equal(got, np.stack([r[1] for r in rows]))
        return
    graph = read_graph(path)
    assert len(graph["positions"]) == sum(len(r) for r in live.values())
    assert len(graph["edges"]) == n_edges


def _random_position(rng, near: np.ndarray) -> np.ndarray:
    if rng.random() < 0.5:
        pos = near + rng.normal(0, 0.3, 3)
    else:
        pos = near + rng.normal(0, 9.0, 3)
    return np.clip(pos, 0.5, 39.5).astype(np.float32)


def _step(session: EditSession, model: Model, rng: np.random.Generator) -> str:
    """One random edit, applied to the session and to the model."""
    live = [o for o, rows in model.objects.items() if rows]
    live = [o for o in live if session.current_id(o) == o]
    oid = int(rng.choice(live))
    op = rng.choice(
        ["move", "remove", "add", "attr", "object"], p=[0.4, 0.25, 0.2, 0.1, 0.05],
    )
    if op == "object" and len(live) < 3:
        op = "move"
    if op == "object":
        session.remove_object(oid, level=0)
        model.objects[oid] = []
        model.edges.pop(oid, None)
        return f"remove_object({oid})"

    index = int(rng.integers(len(model.objects[oid])))
    ref = session.vertex_ref(level=0, object_id=oid, vertex_index=index)
    builder = session._builder(0, ref.chunk)
    uid = int(builder.attr_groups["uid"][ref.fragment][ref.local])

    def edited() -> int:
        """The model object the edit just made applies to."""
        new = session.current_id(oid)
        if new != oid and new not in model.objects:
            model.objects[new] = copy.deepcopy(model.objects[oid])
            model.edges[new] = set(model.edges.get(oid, ()))
        return new

    if op == "add":
        pos = _random_position(rng, model.objects[oid][index][1])
        new_uid = model.next_uid
        model.next_uid += 1
        attrs = {"uid": new_uid}
        if rng.random() < 0.5:
            attrs.update(val=new_uid * 0.5, vec=[new_uid, new_uid + 1, new_uid + 2])
            val, vec = new_uid * 0.5, (new_uid, new_uid + 1, new_uid + 2)
        else:
            val, vec = np.nan, (np.nan,) * 3
        target = session.writable_object(oid)
        target = edited() if target != oid else oid
        manifest = session._get_manifest(0, target)
        k = int(rng.integers(len(manifest) + 1))
        before = sum(
            len(session._builder(0, cc).vertex_groups[f]) for cc, f in manifest[:k]
        )
        session.add_vertex(
            level=0, pos=pos, attrs=attrs, object_id=target, manifest_position=k,
        )
        rows = model.objects[target]
        rows.insert(before, [new_uid, pos, val, vec])
        if model.kind == "polyline":
            _rechain(model, target)
        return f"add(obj {target}, at {before}, {pos})"

    pos = _random_position(rng, model.objects[oid][index][1])
    if op == "move":
        session.edit_vertex(ref, new_pos=pos)
    elif op == "remove":
        session.remove_vertex(ref)
    else:
        for r in session.writable_refs(ref):
            session.edit_vertex(r, new_attrs={"val": -float(uid)}, atomic=False)
    target = edited()
    rows = model.objects[target]
    at = [r[0] for r in rows].index(uid)
    if op == "move":
        rows[at][1] = pos
    elif op == "attr":
        rows[at][2] = -float(uid)
    else:
        del rows[at]
        model.edges[target] = {e for e in model.edges.get(target, ()) if uid not in e}
        if model.kind == "polyline":
            _rechain(model, target)
    return f"{op}(obj {target}, uid {uid}, {pos})"


def _rechain(model: Model, oid: int) -> None:
    ids = model.uids(oid)
    model.edges[oid] = {frozenset(p) for p in zip(ids[:-1], ids[1:])}


@pytest.mark.parametrize("shard", [None, (4, 4, 4)], ids=["flat", "sharded"])
@pytest.mark.parametrize("atomic", [False, True], ids=["in_place", "copy"])
@pytest.mark.parametrize("kind", ["polyline", "points", "graph", "skeleton"])
def test_random_edits_match_a_model(
    tmp_path: Path, kind: str, atomic: bool, shard,
) -> None:
    for seed in range(3):
        rng = np.random.default_rng(seed)
        path = str(tmp_path / f"s{seed}.zv")
        model = _build(kind, path, rng, shard)
        _expected_edges(model, path)
        _check(model, path)
        log: list[str] = []
        root = open_store(path, mode="r+")
        session = EditSession(root, atomic=atomic)
        for round_ in range(5):
            for _ in range(int(rng.integers(1, 6))):
                log.append(_step(session, model, rng))
            log.append("flush")
            session.flush()
            try:
                _check(model, path)
            except Exception:
                print(f"seed {seed}", *log, sep="\n")
                raise
