"""A store created without a layout gets its grid from the first write."""

from __future__ import annotations

import numpy as np
import pytest
import zarr

import zarr_vectors as zv
from zarr_vectors.api import schema as schema_module
from zarr_vectors.validate import validate

B = ([0.0] * 3, [100.0] * 3)
P = np.random.default_rng(0).uniform(1, 99, (4000, 3)).astype(np.float32)


@pytest.fixture(autouse=True)
def small_cells(monkeypatch):
    # 4000 float32 points are 48 kB: aim at 8 cells.
    monkeypatch.setattr(schema_module, "_TARGET_CELL_BYTES", 6000)


def _block(ds):
    return ds._group.attrs.to_dict()["zarr_vectors"]


@pytest.mark.parametrize("shards", ["auto", None])
def test_first_write_sizes_the_grid(tmp_path, shards):
    path = tmp_path / "s.zv"
    layout = zv.Layout(shard_cells=shards, pack=True)
    zv.create(path, schema=zv.Schema(bounds=B, position_dtype="float64", layout=layout))
    ds = zv.open(path, mode="r+")
    ds.add_points(P)
    assert _block(ds)["chunk_shape"] == [50.0] * 3
    assert "auto_layout" not in _block(ds)
    assert (_block(ds).get("shard_shape") is None) == (shards is None)
    out = zv.open(path).read()
    assert out.vertex_count == len(P)
    assert out.positions.dtype == np.float64
    assert validate(path, level=5).ok


@pytest.mark.parametrize("layout", [zv.Layout(cells=1), zv.Layout(cell_size=(100.0,) * 3)])
def test_a_given_layout_is_kept(tmp_path, layout):
    ds = zv.create(tmp_path / "s.zv", schema=zv.Schema(bounds=B, layout=layout))
    ds.add_points(P)
    assert _block(ds)["chunk_shape"] == [100.0] * 3


@pytest.mark.parametrize("cells", ["auto", 4])
@pytest.mark.parametrize("compression,expected", [
    ("none", []), ("blosc", ["blosc"]), ("auto", ["zstd"]),
    ([{"name": "gzip", "configuration": {"level": 2}}], ["gzip"]),
])
def test_the_first_write_keeps_the_compression_given_to_create(
    tmp_path, cells, compression, expected,
):
    path = str(tmp_path / "s")
    zv.create(path, schema=zv.Schema(
        kind="point_cloud", bounds=([0, 0, 0], [100, 100, 100]),
        layout=zv.Layout(cells=cells, compression=compression),
    ))
    points = np.random.default_rng(0).uniform(0, 100, (200, 3)).astype(np.float32)
    zv.open(path, mode="r+").add_points(points, attributes={"a": points[:, 0]})
    for name in ("vertices", "vertex_fragments", "vertex_attributes/a"):
        array = zarr.open_array(f"{path}/0/{name}", mode="r")
        assert [c.to_dict()["name"] for c in array.compressors] == expected, name
