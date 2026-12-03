"""Writing polylines in batches gives the store writing them at once gives."""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.exceptions import ArrayError, MetadataError

from ._store_compare import assert_stores_identical

BOUNDS = ([0.0, 0.0, 0.0], [200.0, 200.0, 200.0])
CELL = [25.0, 25.0, 25.0]


def _data(dtype: str, n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 50, n)
    lengths[[3, n // 3]] = 0  # empty polylines keep their ids
    lines = [
        (np.cumsum(rng.normal(0, 4, (k, 3)), 0) + 100).clip(1, 199).astype(dtype)
        for k in lengths
    ]
    vertex = {
        "fa": [rng.random(k).astype("f2") for k in lengths],
        "rgb": [rng.integers(0, 255, (k, 3)).astype("u1") for k in lengths],
    }
    objects = {"n": lengths.astype("i4"), "w": rng.random((n, 2))}
    groups = {0: list(range(0, n, 2)), 1: list(range(1, n, 5)), 2: []}
    return lines, lengths, vertex, objects, groups


def _dataset(root, dtype: str):
    return zv.create(root / "s.zarrvectors", schema=zv.Schema(
        bounds=BOUNDS, kind="streamline", position_dtype=dtype,
        layout=zv.Layout(cell_size=CELL),
    ))


def _stream(ds, lines, lengths, vertex, objects, groups, batch: int):
    with ds.polyline_writer(streamlines=True) as w:
        for i in range(0, len(lines), batch):
            part = slice(i, i + batch)
            ids = w.append(
                np.concatenate(lines[part]).reshape(-1, 3),
                lengths[part],
                vertex_attributes={k: np.concatenate(v[part]) for k, v in vertex.items()},
                object_attributes={k: v[part] for k, v in objects.items()},
            )
            assert ids == range(i, min(i + batch, len(lines)))
        w.set_groups(groups)
    return w


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("batch", [1, 9, 1000])
def test_batches_write_the_store_add_polylines_writes(tmp_path, dtype, batch):
    lines, lengths, vertex, objects, groups = _data(dtype)
    whole = _dataset(tmp_path / "whole", dtype)
    whole.add_polylines(
        lines, attributes=vertex, object_attributes=objects, groups=groups,
        streamlines=True,
    )
    streamed = _dataset(tmp_path / "streamed", dtype)
    _stream(streamed, lines, lengths, vertex, objects, groups, batch)
    assert_stores_identical(tmp_path / "whole", tmp_path / "streamed")
    assert not zv.open(tmp_path / "streamed" / "s.zarrvectors").validate(level=4).errors


def test_read_back(tmp_path):
    lines, lengths, vertex, objects, groups = _data("float32", n=30)
    ds = _dataset(tmp_path, "float32")
    w = _stream(ds, lines, lengths, vertex, objects, groups, batch=7)
    assert w.polyline_count == 30 and w.vertex_count == int(lengths.sum())
    ds = zv.open(tmp_path / "s.zarrvectors")
    assert ds.kind_of(0) == "streamline"
    assert ds.level(0).vertex_count == int(lengths.sum())
    got = ds.level(0).objects[5]
    np.testing.assert_array_equal(got.positions, lines[5])


def test_spool_removed_on_close_and_on_error(tmp_path):
    lines, lengths, *_ = _data("float32", n=10)
    spool = tmp_path / "spool"
    spool.mkdir()
    ds = _dataset(tmp_path / "a", "float32")
    with ds.polyline_writer(spool_dir=spool) as w:
        w.append(np.concatenate(lines), lengths)
        assert any(spool.iterdir())
    assert not any(spool.iterdir())

    ds = _dataset(tmp_path / "b", "float32")
    with pytest.raises(RuntimeError), ds.polyline_writer(spool_dir=spool) as w:
        w.append(np.concatenate(lines), lengths)
        raise RuntimeError("stop")
    assert not any(spool.iterdir())
    # Nothing was written: level 0 is still empty and takes the polylines.
    ds = zv.open(tmp_path / "b" / "s.zarrvectors", mode="r+")
    assert ds.level(0).vertex_count == 0
    ds.add_polylines(lines)


def test_batches_must_agree(tmp_path):
    ds = _dataset(tmp_path, "float32")
    pts = np.full((4, 3), 10.0, dtype="f4")
    with ds.polyline_writer() as w:
        w.append(pts, [4], vertex_attributes={"a": np.zeros(4, "f4")})
        with pytest.raises(ArrayError, match="same dtype"):
            w.append(pts, [4], vertex_attributes={"a": np.zeros(4, "f8")})
        with pytest.raises(ArrayError, match="same"):
            w.append(pts, [4], vertex_attributes={"b": np.zeros(4, "f4")})
        with pytest.raises(ArrayError, match="sum to"):
            w.append(pts, [3], vertex_attributes={"a": np.zeros(4, "f4")})


def test_out_of_bounds_raises(tmp_path):
    ds = _dataset(tmp_path, "float32")
    with pytest.raises(MetadataError, match="outside"), ds.polyline_writer() as w:
        w.append(np.array([[1.0, 1.0, 1.0], [500.0, 1.0, 1.0]], "f4"), [2])


def test_nothing_appended_raises(tmp_path):
    ds = _dataset(tmp_path, "float32")
    with pytest.raises(ArrayError, match="empty"), ds.polyline_writer():
        pass


def test_refuses_a_level_that_holds_geometry(tmp_path):
    lines, *_ = _data("float32", n=5)
    ds = _dataset(tmp_path, "float32")
    ds.add_polylines(lines)
    with pytest.raises(Exception, match="already holds"):
        ds.polyline_writer()
