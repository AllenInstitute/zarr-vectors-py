"""A layout disagreement must never cost data.

``_ensure_array_dir`` recreates an array when an explicit write session
asks for a layout it does not have, and recreating means deleting the
node first.  That is correct for the array ``create_store`` warm-creates
and nobody has written to — it is how a later session applies its shard
shape and codecs — but it is catastrophic for an array that holds data.

Real data reaches that path when a session asks for a layout the store does
not have, and the emptiness test must not be ``nonempty_chunks``, which is
empty in exactly the cases where it must not be believed: a decentralised
writer passing ``record_presence=False`` leaves it so while the payloads
are on disk.

Covers:

* A second write is refused and the first is kept.
* An unstamped-but-populated array is not treated as empty.
* An array that really is empty is still re-laid-out (no over-correction).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from zarr_vectors.building import array_is_sharded
from zarr_vectors.core.arrays import create_vertices_array
from zarr_vectors.core.store import create_store, get_resolution_level
from zarr_vectors.exceptions import StoreError
from zarr_vectors.types.points import read_points, write_points

_BOUNDS = [[0, 0, 0], [64, 64, 64]]
_CHUNK = (16, 16, 16)


def _level(root):
    return get_resolution_level(root, 0)


@pytest.mark.parametrize("extra", [{}, {"shard_shape": None}])
def test_a_second_write_is_refused_and_changes_nothing(tmp_path, extra):
    path = str(tmp_path / "s.zarrvectors")
    first = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype="float32")
    write_points(path, first, bounds=_BOUNDS, chunk_shape=_CHUNK, shard_shape=2)

    with pytest.raises(StoreError, match="already holds"):
        write_points(
            path, np.array([[40.0, 40.0, 40.0]], dtype="float32"),
            bounds=_BOUNDS, chunk_shape=_CHUNK, **extra,
        )

    assert len(read_points(path)["positions"]) == 2

    from zarr_vectors.core.store import open_store

    assert array_is_sharded(_level(open_store(path, mode="r")), "vertices")


def test_an_unstamped_but_populated_array_is_not_treated_as_empty(
    tmp_store_path,
):
    """``record_presence=False`` leaves the manifest empty on purpose.

    The payloads are on disk; believing the manifest here is what deleted
    them. The store is asked instead.
    """
    root = create_store(
        str(tmp_store_path), bounds=_BOUNDS, chunk_shape=_CHUNK,
        geometry_types=["point_cloud"],
    )
    lg = _level(root)
    lg.write_bytes("vertices", "0.0.0", b"payload", record_presence=False)
    assert lg.list_chunks("vertices") == []          # manifest says empty
    assert lg._array_has_stored_data("vertices")     # the store disagrees

    # An explicit session wanting a different layout must not recreate it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with lg.native_sharded_arrays((2, 2, 2), (4, 4, 4)):
            create_vertices_array(lg, dtype="float32")

    assert lg.read_bytes("vertices", "0.0.0") == b"payload"
    assert any(
        "holds data with a different layout" in str(w.message)
        for w in caught
    )


def test_an_empty_array_is_still_recreated_to_the_session_layout(
    tmp_store_path,
):
    """Guards against over-correcting: the warm-create path must still work.

    ``create_store`` makes ``vertices`` unsharded and uncompressed; a
    later session with ``shard_shape=`` is supposed to replace it. There
    is nothing to lose, so that must keep happening.
    """
    root = create_store(
        str(tmp_store_path), bounds=_BOUNDS, chunk_shape=_CHUNK,
        geometry_types=["point_cloud"],
    )
    lg = _level(root)
    assert not array_is_sharded(lg, "vertices")
    assert not lg._array_has_stored_data("vertices")

    with lg.native_sharded_arrays((2, 2, 2), (4, 4, 4)):
        create_vertices_array(lg, dtype="float32")

    assert array_is_sharded(lg, "vertices"), (
        "an empty array was not re-laid-out; the warm-create path is broken"
    )


def test_a_matching_layout_is_reused_without_warning(tmp_store_path):
    """No warning when there is no disagreement."""
    root = create_store(
        str(tmp_store_path), bounds=_BOUNDS, chunk_shape=_CHUNK,
        geometry_types=["point_cloud"],
    )
    lg = _level(root)
    with lg.native_sharded_arrays((2, 2, 2), (4, 4, 4)):
        create_vertices_array(lg, dtype="float32")
    lg.write_bytes("vertices", "0.0.0", b"payload")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with lg.native_sharded_arrays((2, 2, 2), (4, 4, 4)):
            create_vertices_array(lg, dtype="float32")

    assert lg.read_bytes("vertices", "0.0.0") == b"payload"
    assert not [
        w for w in caught
        if "holds data with a different layout" in str(w.message)
    ]


@pytest.mark.parametrize("record_presence", [True, False])
def test_stored_data_probe_agrees_with_reality(
    tmp_store_path, record_presence,
):
    """The probe answers about the store, whatever the manifest says."""
    root = create_store(str(tmp_store_path))
    root.create_sharded_chunk_array("cells", (4, 4, 4))
    assert not root._array_has_stored_data("cells")

    root.write_bytes(
        "cells", "0.0.0", b"payload", record_presence=record_presence,
    )
    assert root._array_has_stored_data("cells")
