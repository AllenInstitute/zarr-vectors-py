"""The package's dependence on zarr internals, and its effect on warnings."""

import subprocess
import sys

from zarr.codecs import ZstdCodec

_SCRIPT = """
import sys, warnings
import numpy as np
import zarr
from zarr.errors import UnstableSpecificationWarning
import zarr_vectors as zv
from zarr_vectors.types.polylines import read_polylines, write_polylines

lines = [np.random.default_rng(i).uniform(0, 99, (10, 3)).astype("f4") for i in range(20)]
with warnings.catch_warnings(record=True) as own:
    warnings.simplefilter("always")
    write_polylines(sys.argv[1], lines, chunk_shape=(50.0,) * 3)
    read_polylines(sys.argv[1])
print(sum(issubclass(w.category, UnstableSpecificationWarning) for w in own))

# A user's own array still warns after the import.
with warnings.catch_warnings(record=True) as users:
    zarr.create_array(sys.argv[2], shape=(1,), dtype=zarr.dtype.VariableLengthBytes())
print(sum(issubclass(w.category, UnstableSpecificationWarning) for w in users) > 0)
"""


def test_warnings_are_quiet_for_the_package_and_kept_for_the_user(tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(tmp_path / "a.zv"), str(tmp_path / "b.zarr")],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out == ["0", "True"]


def test_the_codec_entry_points_the_fast_paths_need_exist():
    # The direct readers and writers fall back to the slow path when a codec
    # lacks these, so a rename upstream would otherwise go unnoticed.
    assert hasattr(ZstdCodec(), "_decode_sync")
    assert hasattr(ZstdCodec(), "_encode_sync")
