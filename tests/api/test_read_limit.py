"""``read(limit=n)`` is the whole read cut to its first ``n`` rows."""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.types.graphs import write_graph
from zarr_vectors.types.lines import write_lines
from zarr_vectors.types.meshes import write_mesh
from zarr_vectors.types.points import write_points
from zarr_vectors.types.polylines import write_polylines

SIDE = 120.0  # 12 cells along x, so numeric and string cell order differ


def _write(kind: str, path: str, shard: tuple[int, ...] | None) -> None:
    rng = np.random.default_rng(0)
    kw = {"chunk_shape": (10.0, 60.0, 60.0), "shard_shape": shard}
    pts = (rng.random((600, 3)) * (SIDE, 100, 100)).astype(np.float32)
    if kind == "points":
        write_points(path, pts, vertex_attributes={"a": np.arange(600.0)}, **kw)
    elif kind == "points_by_attribute":
        write_points(
            path, pts, vertex_attributes={"a": np.arange(600) % 3},
            chunk_by_attribute="a", **kw,
        )
    elif kind == "lines":
        write_lines(
            path, pts.reshape(300, 2, 3),
            vertex_attributes={"a": np.arange(600.0).reshape(300, 2)}, **kw,
        )
    elif kind in ("polyline", "streamline"):
        walks = [
            np.clip(s + np.cumsum(rng.normal(0, 3, (30, 3)), axis=0), 0, 99).astype(np.float32)
            for s in rng.random((60, 3)) * (SIDE, 100, 100)
        ]
        write_polylines(
            path, walks, vertex_attributes={"a": [w[:, 0].copy() for w in walks]},
            geometry_type=kind, **kw,
        )
    elif kind == "mesh":
        faces = np.arange(600).reshape(200, 3)
        write_mesh(path, pts, faces, **kw)
    else:
        edges = np.stack([np.arange(1, 600), np.arange(599)], axis=1)
        write_graph(
            path, pts, edges, kind=kind, vertex_attributes={"a": np.arange(600.0)}, **kw,
        )


KINDS = [
    "points", "points_by_attribute", "lines", "polyline", "streamline",
    "mesh", "graph", "skeleton",
]


def _links(result: object, n: int) -> list[tuple[int, ...]]:
    """The edges or faces wholly among the first ``n`` rows."""
    table = result.edges if result.edges is not None else result.faces
    if table is None:
        return []
    return sorted(tuple(map(int, row)) for row in table if row.max() < n)


@pytest.mark.parametrize("shard", [None, (4, 2, 2)], ids=["flat", "sharded"])
@pytest.mark.parametrize("kind", KINDS)
def test_limit_is_a_prefix_of_the_whole_read(tmp_path, kind, shard):
    path = str(tmp_path / "s.zv")
    _write(kind, path, shard)
    dataset = zv.open(path)
    full = dataset.read()
    assert full.vertex_count > 450
    for n in (0, 1, 2, 10, 31, 97, 450, full.vertex_count, full.vertex_count + 5):
        got = dataset.read(limit=n)
        rows = min(n, full.vertex_count)
        np.testing.assert_array_equal(got.positions, full.positions[:rows])
        assert got.truncated == (n < full.vertex_count)
        if kind not in ("graph", "skeleton"):
            assert sorted(got.attributes) == sorted(full.attributes) or not rows
        for name in got.attributes:
            np.testing.assert_array_equal(got.attributes[name], full.attributes[name][:rows])
        assert _links(got, rows) == _links(full, rows)
        if full.part_objects is not None and rows:
            np.testing.assert_array_equal(
                got.part_objects, full.part_objects[:got.part_count],
            )
