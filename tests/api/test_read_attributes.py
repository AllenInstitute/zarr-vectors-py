"""Every geometry returns vertex attributes aligned with its positions."""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv

BOUNDS = ([0, 0, 0], [100, 100, 100])
SELECTIONS = {
    "whole": {},
    "box": {"bbox": ([0, 0, 0], [55, 80, 90])},
    "by_id": {"objects": [3, 1]},
    "limit": {"limit": 7},
}


def _build(tmp_path, kind):
    rng = np.random.default_rng(0)
    pts = (rng.random((120, 3)) * 100).astype(np.float32)
    # An attribute that is a function of the position shows misalignment.
    value = {"a": pts.sum(axis=1), "v": pts}
    ds = zv.create(str(tmp_path / kind), schema=zv.Schema(
        bounds=BOUNDS, kind="point_cloud" if kind == "points" else kind,
        layout=zv.Layout(cells=3),
    ))
    ids = np.repeat(np.arange(6), 20)
    if kind == "points":
        ds.add_points(pts, attributes=value, object_ids=ids)
    elif kind == "line":
        ds.add_lines(pts.reshape(60, 2, 3), attributes={
            k: v.reshape(60, 2, *v.shape[1:]) for k, v in value.items()
        })
    elif kind in ("polyline", "streamline"):
        ds.add_polylines(np.split(pts, 6), attributes={
            k: np.split(v, 6) for k, v in value.items()
        })
    elif kind == "mesh":
        ds.add_mesh(pts, np.arange(120).reshape(40, 3), attributes=value, object_ids=ids)
    else:
        edges = np.array([[i, i - 1] for i in range(120) if i % 20])
        ds.add_graph(pts, edges, attributes=value, object_ids=ids, tree=kind == "skeleton")
    return zv.open(str(tmp_path / kind))


@pytest.mark.parametrize(
    "kind", ["points", "line", "polyline", "streamline", "mesh", "graph", "skeleton"],
)
def test_attributes_follow_positions(tmp_path, kind):
    ds = _build(tmp_path, kind)
    for name, selection in SELECTIONS.items():
        got = ds.read(**selection)
        assert got.vertex_count, name
        assert got.attributes_read, name
        assert sorted(got.attributes) == ["a", "v"], name
        np.testing.assert_allclose(got.attributes["a"], got.positions.sum(axis=1), rtol=1e-5)
        np.testing.assert_array_equal(got.attributes["v"], got.positions)
        only = ds.read(**selection, attributes=["a"])
        assert sorted(only.attributes) == ["a"], name
        assert not ds.read(**selection, attributes=()).attributes, name
