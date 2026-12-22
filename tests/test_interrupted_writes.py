"""A write that stops partway is reported, not read as a finished store."""

from __future__ import annotations

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.exceptions import StoreError
from zarr_vectors.types import graphs, lines, meshes, points, polylines
from zarr_vectors.validate import validate

P = np.arange(15, dtype=np.float32).reshape(5, 3)
CS = (100.0,) * 3
B = ([0.0] * 3, [100.0] * 3)

KINDS = {
    "points": (points, lambda s: points.write_points(s, P, chunk_shape=CS),
               points.read_points),
    "lines": (lines, lambda s: lines.write_lines(s, P[:4].reshape(2, 2, 3), chunk_shape=CS),
              lines.read_lines),
    "polylines": (polylines, lambda s: polylines.write_polylines(s, [P], chunk_shape=CS),
                  polylines.read_polylines),
    "graphs": (graphs, lambda s: graphs.write_graph(s, P, [[0, 1]], chunk_shape=CS),
               graphs.read_graph),
    "meshes": (meshes, lambda s: meshes.write_mesh(s, P, [[0, 1, 2]], chunk_shape=CS),
               meshes.read_mesh),
}


class Killed(BaseException):
    pass


def _die(*args, **kwargs):
    raise Killed


@pytest.mark.parametrize("kind", KINDS)
def test_interrupted_write(tmp_path, monkeypatch, kind):
    module, write, read = KINDS[kind]
    path = tmp_path / "s.zv"
    with monkeypatch.context() as patch:
        patch.setattr(module, "stamp_fragments_tile", _die)
        with pytest.raises(Killed):
            write(path)
    for call in (lambda: read(path), lambda: zv.open(path).read()):
        with pytest.raises(StoreError, match="incomplete"):
            call()
    report = validate(path)
    assert not report.ok
    assert "incomplete" in " ".join(report.errors)
    write(path)
    read(path)
    assert validate(path).ok


def test_interrupted_add_can_be_repeated(tmp_path, monkeypatch):
    ds = zv.create(tmp_path / "s.zv", schema=zv.Schema(bounds=B))
    with monkeypatch.context() as patch:
        patch.setattr(points, "stamp_fragments_tile", _die)
        with pytest.raises(Killed):
            ds.add_points(P)
    with pytest.raises(StoreError, match="incomplete"):
        zv.open(tmp_path / "s.zv").read()
    again = zv.open(tmp_path / "s.zv", mode="r+")
    again.add_points(P)
    assert again.read().vertex_count == 5
