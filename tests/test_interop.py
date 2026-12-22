"""Which Zarr v3 readers can open the arrays of a store.

This is the table in ``docs/spec/foundations/codec_pipeline.md`` ("Reader
support"); change the two together.  Each reader is skipped where it is not
installed, and runs in a process that never imports ``zarr_vectors``.
"""

import json
import subprocess
import sys

import numpy as np
import pytest

from zarr_vectors.types.graphs import write_graph
from zarr_vectors.types.points import write_points

#: The data type only zarr-python implements, used by every geometry cell array.
VLEN = "variable_length_bytes"

_PROBE = r"""
import json, pathlib, sys, warnings
warnings.simplefilter("ignore")
reader = sys.argv[1]
if reader == "tensorstore":
    import tensorstore as ts
    def read(path):
        spec = {"driver": "zarr3", "kvstore": {"driver": "file", "path": path + "/"}}
        ts.open(spec, open=True).result().read().result()
else:
    import zarr
    if reader == "zarrs":
        import zarrs
        zarr.config.set({
            "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
            "codec_pipeline.strict": True,
        })
    def read(path):
        zarr.open_array(path, mode="r")[...]
out = []
for root in sys.argv[2:]:
    for meta_path in sorted(pathlib.Path(root).rglob("zarr.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("node_type") != "array":
            continue
        dtype = meta["data_type"]
        try:
            read(str(meta_path.parent))
            opened = True
        except Exception:
            opened = False
        name = dtype if isinstance(dtype, str) else dtype["name"]
        out.append([str(meta_path.parent), name, opened])
assert "zarr_vectors" not in sys.modules
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("interop")
    pos = np.random.default_rng(0).uniform(0, 100, (200, 3)).astype("f4")
    edges = np.stack([np.arange(199), np.arange(1, 200)], axis=1)
    attrs = {"i": np.arange(200, dtype="f4")}
    paths = [str(tmp / name) for name in ("points.zv", "sharded.zv", "graph.zv")]
    write_points(paths[0], pos, chunk_shape=(50.0,) * 3, vertex_attributes=attrs)
    write_points(paths[1], pos, chunk_shape=(50.0,) * 3, shard_shape=(2, 2, 2))
    write_graph(paths[2], pos, edges, chunk_shape=(50.0,) * 3, vertex_attributes=attrs)
    return paths


@pytest.mark.parametrize("reader", ["zarr", "tensorstore", "zarrs"])
def test_reader_support(stores, reader):
    if reader != "zarr":
        pytest.importorskip(reader)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, reader, *stores],
        capture_output=True, text=True, check=True,
    ).stdout
    arrays = json.loads(out.splitlines()[-1])
    assert {dtype for _, dtype, _ in arrays} >= {VLEN, "int64"}
    expected = {path: reader == "zarr" or dtype != VLEN for path, dtype, _ in arrays}
    assert {path: opened for path, _, opened in arrays} == expected
