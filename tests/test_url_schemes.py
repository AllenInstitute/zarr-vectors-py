"""A URL with an unsupported scheme is an error, never a local directory."""

from __future__ import annotations

import os

import numpy as np
import pytest

import zarr_vectors as zv
from zarr_vectors.core.backends import detect_scheme, resolve_backend_name
from zarr_vectors.exceptions import StoreError
from zarr_vectors.types.points import read_points, write_points

PTS = np.ones((3, 3), dtype=np.float32)


@pytest.mark.parametrize("url", [
    "r2://b/a", "s4://b/a", "gcss://b/a", "wasbs://c@a.blob.core.windows.net/p",
])
def test_unknown_scheme_raises_and_writes_nothing(url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(StoreError, match="unsupported scheme.*abfss"):
        write_points(url, PTS, chunk_shape=(10.0,) * 3)
    with pytest.raises(StoreError, match="local backend"):
        write_points(url, PTS, chunk_shape=(10.0,) * 3, backend="local")
    assert os.listdir(tmp_path) == []


def test_routing():
    for url in ("abfss://c@a.dfs.core.windows.net/p", "s3a://b/p"):
        assert resolve_backend_name(url, env_override="") == "obstore"
    assert resolve_backend_name("memory://x", env_override="") == "fsspec"
    for path in (r"C:\data\s.zv", "C:/data/s.zv", "run:1/s.zv"):
        assert detect_scheme(path) == ""
        assert resolve_backend_name(path, env_override="") == "local"


def test_memory_url_is_shared_between_calls(tmp_path, monkeypatch):
    pytest.importorskip("fsspec")
    monkeypatch.chdir(tmp_path)
    url = f"memory://{tmp_path.name}/s.zv"
    write_points(url, PTS, chunk_shape=(10.0,) * 3)
    assert read_points(url)["vertex_count"] == 3
    with pytest.raises(StoreError, match="already exists"):
        zv.create(url, schema=zv.Schema(bounds=((0,) * 3, (10,) * 3)))
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("as_url", [False, True])
def test_fsspec_on_a_local_path_creates_parents(tmp_path, as_url):
    pytest.importorskip("fsspec")
    path = tmp_path / "a" / "b" / "s.zv"
    target = path.as_uri() if as_url else str(path)
    write_points(target, PTS, chunk_shape=(10.0,) * 3, backend="fsspec")
    assert read_points(target, backend="fsspec")["vertex_count"] == 3
