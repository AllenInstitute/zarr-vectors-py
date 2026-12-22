"""Edge and object attributes come back aligned with what they describe."""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv

SELECTIONS = {
    "whole": {},
    "box": {"bbox": ([0, 0, 0], [60, 100, 100])},
    "by_id": {"objects": [3, 1]},
}


def _graph(path, kind):
    rng = np.random.default_rng(0)
    pts = (rng.random((120, 3)) * 100).astype(np.float32)
    ids = np.repeat(np.arange(6), 20)
    # A tree in each object, its parents not simply the row before.
    edges = np.array([[i, i - i % 20 + (i % 20 - 1) // 2] for i in range(120) if i % 20])
    edges = edges[rng.permutation(len(edges))]
    ds = zv.create(path, schema=zv.Schema(
        bounds=([0] * 3, [100] * 3), kind=kind, layout=zv.Layout(cells=3),
    ))
    # Values that name the two end points they belong to.
    ds.add_graph(
        pts, edges, object_ids=ids, tree=kind == "skeleton",
        edge_attributes={"w": pts[edges].sum(axis=(1, 2))},
        object_attributes={"len": np.arange(6) * 10.0},
    )
    return zv.open(path)


@pytest.mark.parametrize("kind", ["graph", "skeleton"])
@pytest.mark.parametrize("selection", SELECTIONS)
def test_edge_and_object_attributes_align(tmp_path, kind, selection):
    ds = _graph(str(tmp_path / "s"), kind)
    got = ds.read(**SELECTIONS[selection])
    assert len(got.edges)
    np.testing.assert_allclose(
        got.edge_attributes["w"], got.positions[got.edges].sum(axis=(1, 2)), rtol=1e-5,
    )
    if selection != "box":
        ids = [3, 1] if selection == "by_id" else list(range(6))
        assert got.attribute_objects.tolist() == ids
        assert got.object_attributes["len"].tolist() == [10.0 * i for i in ids]
    bare = ds.read(**SELECTIONS[selection], attributes=())
    assert not bare.edge_attributes and not bare.object_attributes


def test_near_and_limit_keep_alignment(tmp_path):
    ds = _graph(str(tmp_path / "s"), "graph")
    for got in (ds.read(near=([50, 50, 50], 40)), ds.select(objects=[3, 1]).limit(25).read()):
        np.testing.assert_allclose(
            got.edge_attributes["w"], got.positions[got.edges].sum(axis=(1, 2)), rtol=1e-5,
        )
    assert got.attribute_objects.tolist() == np.unique(got.object_ids)[::-1].tolist()


@pytest.mark.parametrize("kind", ["polyline", "line"])
def test_object_attributes_follow_parts(tmp_path, kind):
    rng = np.random.default_rng(1)
    ds = zv.create(str(tmp_path / "s"), schema=zv.Schema(
        bounds=([0] * 3, [100] * 3), kind=kind, layout=zv.Layout(cells=2),
    ))
    values = {"len": np.arange(8) * 10.0}
    if kind == "line":
        ds.add_lines(rng.random((8, 2, 3)) * 100, object_attributes=values)
    else:
        ds.add_polylines([rng.random((5, 3)) * 100 for _ in range(8)], object_attributes=values)
    ds = zv.open(str(tmp_path / "s"))
    for got in (ds.read(), ds.read(objects=[5, 2]), ds.select().limit(7).read()):
        assert got.object_attributes["len"].tolist() == (got.part_objects * 10.0).tolist()
    assert ds.level(0).objects.attributes([5, 2])["len"].tolist() == [50.0, 20.0]
    with pytest.raises(zv.exceptions.ZVError, match="no object id"):
        ds.level(0).objects.attributes([99])
