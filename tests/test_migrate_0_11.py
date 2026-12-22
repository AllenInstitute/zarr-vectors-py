"""Reading and migrating format 0.10 stores, against the released 0.10.0 writer.

Stores are written by the package as of tag v0.10.0, summarised by that same
code, and read by this build before and after :func:`migrate_0_11`.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.test_migrate_0_10 import _run, extract_package
from zarr_vectors.building import migrate_0_11
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.exceptions import StoreError, UnsupportedFormatVersionError

REPO = Path(__file__).resolve().parents[1]
#: Tag v0.10.0.
RELEASE = "d5d10202d28ed4bbad62ed0c144db658627888af"
NAMES = ("points", "graph", "sharded", "mesh", "octree")

_WRITE = r"""
import sys, warnings
warnings.simplefilter("ignore")
from pathlib import Path
import numpy as np
from zarr_vectors.types.points import write_points
from zarr_vectors.types.graphs import write_graph
from zarr_vectors.types.meshes import write_mesh
from zarr_vectors.multiresolution.coarsen import build_pyramid
from zarr_vectors.octree_chunks import to_octree

out = Path(sys.argv[1])
rng = np.random.default_rng(0)
pos = (rng.random((3000, 3)) * 200).astype("float32")
box = dict(bounds=([0] * 3, [200] * 3))
write_points(str(out / "points"), pos, chunk_shape=(20.0,) * 3, **box)

edges = np.stack([np.arange(len(pos) - 1), np.arange(1, len(pos))], axis=1)
near = np.abs(pos[edges[:, 0]] - pos[edges[:, 1]]).max(axis=1) < 90
edges = edges[near]
oids = np.arange(len(pos)) // 40
weight = rng.random(len(edges)).astype("float32")
for name, extra in (("graph", {}), ("sharded", {"shard_shape": 2})):
    write_graph(str(out / name), pos, edges, chunk_shape=(50.0,) * 3, object_ids=oids,
                edge_attributes={"weight": weight}, **box, **extra)
build_pyramid(str(out / "graph"), factors=[(2.0, 1.0)], cross_level_depth=1,
              cross_level_storage="explicit")
local = np.stack([np.arange(len(pos) - 1), np.arange(1, len(pos))], axis=1)
order = np.lexsort((pos // 25.0).T)
step = pos[order]
near = np.abs(step[local[:, 0]] // 25 - step[local[:, 1]] // 25).max(axis=1) <= 1
write_graph(str(out / "octree"), step, local[near], chunk_shape=(25.0,) * 3, **box)
to_octree(str(out / "octree"), target=300)

n = 24
g = np.stack(np.meshgrid(*[np.linspace(1, 199, n)] * 2, indexing="ij"), -1).reshape(-1, 2)
verts = np.column_stack([g, 100 + 40 * np.sin(g[:, 0] / 30)]).astype("float32")
i = np.arange(n * n).reshape(n, n)
a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()
faces = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
write_mesh(str(out / "mesh"), verts, faces, chunk_shape=(50.0,) * 3, **box)
"""

# Run by the 0.10.0 build and by this one.
_SUMMARY = r"""
import sys, json, hashlib, warnings
warnings.simplefilter("ignore")
from pathlib import Path
import numpy as np
from zarr_vectors.types.points import read_points
from zarr_vectors.types.graphs import read_graph
from zarr_vectors.types.meshes import read_mesh
from zarr_vectors.core.arrays import (
    list_link_deltas, read_link_arrays, read_link_attributes, read_links)
from zarr_vectors.core.store import get_resolution_level, open_store

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]

out, root = {}, Path(sys.argv[1])
r = read_points(str(root / "points"))
out["points"] = [int(r["vertex_count"]), digest(r["positions"])]
for name in ("graph", "sharded", "octree"):
    g = read_graph(str(root / name))
    pos, edges = np.asarray(g["positions"]), np.asarray(g["edges"])
    if name == "octree":  # 0.11 returns leaves in another order: compare what is linked
        edges = np.array(sorted(b"".join(p.tobytes() for p in pos[e]) for e in edges))
        pos = np.array(sorted(p.tobytes() for p in pos))
    out[name] = [int(g["edge_count"]), digest(pos), digest(edges)]
g = read_graph(str(root / "sharded"), bbox=([20.0] * 3, [130.0] * 3))
out["box"] = [int(g["edge_count"]), digest(g["edges"])]
m = read_mesh(str(root / "mesh"))
out["mesh"] = [digest(m["vertices"]), digest(m["faces"])]
for name in ("graph", "sharded", "mesh"):
    store = open_store(str(root / name))
    for level in (0, 1) if name == "graph" else (0,):
        lg = get_resolution_level(store, level)
        for delta in list_link_deltas(lg):
            records = [np.ravel([[*c, v] for c, v in rec]).tolist()
                       for rec in read_links(lg, delta=delta)]
            out[f"{name}/{level}/{delta}"] = [len(records), digest(np.array(records))]
        if name != "mesh" and level == 0:
            out[f"{name}/weight"] = digest(np.asarray(read_link_attributes(lg, "weight")))
print(json.dumps(out, sort_keys=True))
"""


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    return extract_package(RELEASE, tmp_path_factory.mktemp("v0_10_0"))


@pytest.fixture(scope="module")
def written(release, tmp_path_factory):
    """The stores as 0.10.0 wrote them, and what 0.10.0 reads from them."""
    out = tmp_path_factory.mktemp("stores")
    _run(_WRITE, str(out), pythonpath=release, cwd=out)
    return out, json.loads(_run(_SUMMARY, str(out), pythonpath=release, cwd=out))


@pytest.fixture
def stores(written, tmp_path):
    out = tmp_path / "stores"
    shutil.copytree(written[0], out)
    return out


def _summary(stores: Path) -> dict:
    return json.loads(_run(_SUMMARY, str(stores), pythonpath=None, cwd=REPO))


def _version(path: Path) -> str:
    return json.loads((path / "zarr.json").read_text())["attributes"]["zarr_vectors"]["zv_version"]


def test_the_release_wrote_one_array_per_offset(stores):
    assert _version(stores / "graph") == "0.10.0"
    node = json.loads((stores / "graph" / "0" / "links" / "0" / "zarr.json").read_text())
    assert node["node_type"] == "group"


def test_a_0_10_store_reads_as_0_10_read_it(stores, written):
    assert _summary(stores) == written[1]


def test_a_0_10_array_is_decoded_by_its_stored_has_perm(stores, monkeypatch):
    import zarr_vectors.core.arrays as arrays

    level = get_resolution_level(open_store(stores / "graph"), 0)
    before = arrays.read_links(level)
    assert before
    # A rule that disagrees with the stamps must not change the decode.
    monkeypatch.setattr(arrays, "links_has_perm", lambda *a, **k: False)
    assert arrays.read_links(level) == before


def test_a_migrated_store_reads_as_0_10_read_it(stores, written):
    for name in NAMES:
        counts = migrate_0_11(stores / name)
        assert counts["root"] == 1
        assert (counts["links"] == 0) == (name == "points")
        assert _version(stores / name).startswith("0.11")
        assert migrate_0_11(stores / name) == {"links": 0, "merged": 0, "presence": 0, "root": 0}
    assert _summary(stores) == written[1]
    left = [p for p in stores.rglob("*") if p.name.startswith("__")]
    assert left == []


def test_every_links_family_becomes_one_array(stores):
    before = open_store(str(stores / "graph"))
    old = {}
    for level in (0, 1):
        lg = get_resolution_level(before, level)
        for delta in lg["links"].child_names():
            old[level, delta] = sorted(lg[f"links/{delta}"].child_names())
    migrate_0_11(stores / "graph")
    after = open_store(str(stores / "graph"))
    for (level, delta), segments in old.items():
        lg = get_resolution_level(after, level)
        assert lg.standalone_array_exists(f"links/{delta}")
        assert sorted(lg.link_segments(f"links/{delta}")) == segments
        meta = lg.read_array_meta(f"links/{delta}")
        assert meta["zv_array"] == "links" and meta["level_delta"] == int(delta)


def test_long_presence_lists_are_compressed_and_chunks_are_untouched(stores):
    path = stores / "points"
    before = {p.relative_to(path): p.read_bytes() for p in path.rglob("*")
              if p.is_file() and p.name != "zarr.json"}
    doc = path / "0" / "vertices" / "zarr.json"
    listed = json.loads(doc.read_text())["attributes"]["zarr_vectors"]["nonempty_chunks"]
    assert len(listed) > 256
    size = doc.stat().st_size
    assert migrate_0_11(path)["presence"] == 2      # vertices, vertex_fragments
    assert doc.stat().st_size < size / 3
    lg = get_resolution_level(open_store(str(path)), 0)
    assert sorted(lg.list_chunks("vertices")) == sorted(listed)
    after = {p.relative_to(path): p.read_bytes() for p in path.rglob("*")
             if p.is_file() and p.name != "zarr.json"}
    assert after == before


@pytest.mark.parametrize("mode", ["r+", "a"])
def test_writing_a_0_10_store_is_refused(stores, mode):
    with pytest.raises(UnsupportedFormatVersionError, match="migrate_0_11"):
        open_store(str(stores / "graph"), mode=mode)


def test_a_dry_run_counts_and_writes_nothing(stores):
    path = stores / "sharded"
    before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    dry = migrate_0_11(path, dry_run=True)
    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == before
    assert dry == migrate_0_11(path) and dry["merged"] > dry["links"] > 0


@pytest.mark.parametrize("name", ["sharded", "octree"])
def test_an_interrupted_migration_is_finished_by_the_next(stores, written, name, monkeypatch):
    """Stopped at each rename in turn; run again, it must lose nothing."""
    path, real = stores / name, os.replace
    calls = {"n": 0}

    class Killed(BaseException):
        pass

    stop_at = 1
    while True:
        shutil.rmtree(path)
        shutil.copytree(written[0] / name, path)
        calls["n"] = 0

        def replace(src, dst, stop=stop_at):
            if Path(src).is_dir():        # an array being switched
                calls["n"] += 1
                if calls["n"] == stop:
                    raise Killed
            return real(src, dst)

        monkeypatch.setattr(os, "replace", replace)
        try:
            migrate_0_11(path)
        except Killed:
            monkeypatch.setattr(os, "replace", real)
            assert _version(path) == "0.10.0"
            with pytest.raises((StoreError, UnsupportedFormatVersionError)):
                get_resolution_level(open_store(str(path), mode="r+"), 0)
            migrate_0_11(path)
            assert _summary_of_graph(path) == _summary_of_graph(written[0] / name)
            stop_at += 1
            continue
        monkeypatch.setattr(os, "replace", real)
        break
    assert stop_at > 2


def _summary_of_graph(path: Path) -> tuple:
    from zarr_vectors.types.graphs import read_graph

    g = read_graph(str(path))
    return g["edge_count"], np.asarray(g["positions"]).tobytes(), np.asarray(g["edges"]).tobytes()


def test_a_migrated_store_takes_writes(stores):
    from zarr_vectors.core.arrays import read_links, write_links

    path = stores / "graph"
    migrate_0_11(path)
    lg = get_resolution_level(open_store(str(path), mode="r+"), 0)
    n = len(read_links(lg))
    write_links(lg, [[((0, 0, 0), 0), ((0, 0, 1), 0)]], 3, mode="append",
                directed=lg.read_array_meta("links/0")["directed"])
    assert len(read_links(lg)) == n + 1
