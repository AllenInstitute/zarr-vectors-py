"""Level 3 validation decodes every cell and catches damaged ones."""

import struct

import numpy as np
import pytest
import zarr

from zarr_vectors.core.arrays import patch_object_manifests, write_groupings
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.types.graphs import write_graph
from zarr_vectors.types.meshes import write_mesh
from zarr_vectors.types.polylines import write_polylines
from zarr_vectors.validate import validate

BOUNDS = ([0.0, 0.0, 0.0], [100.0, 100.0, 100.0])


@pytest.fixture
def graph(tmp_path):
    path = str(tmp_path / "graph.zv")
    pos = np.random.default_rng(5).uniform(0, 100, (200, 3)).astype("f4")
    write_graph(
        path, pos, np.array([(i, i + 1) for i in range(199)]),
        chunk_shape=(50.0,) * 3, bounds=BOUNDS,
        vertex_attributes={"i": np.arange(200, dtype="f4")},
    )
    return path


@pytest.fixture
def lines(tmp_path):
    path = str(tmp_path / "lines.zv")
    rng = np.random.default_rng(5)
    polys = [
        np.clip(rng.uniform(5, 95, 3) + np.cumsum(rng.normal(0, 8, (12, 3)), 0), 0, 99.9)
        .astype("f4")
        for _ in range(20)
    ]
    write_polylines(
        path, polys, chunk_shape=(50.0,) * 3, bounds=BOUNDS,
        object_attributes={"oid": np.arange(20, dtype="f4")},
        groups={0: [0, 1, 2], 1: [5, 6]},
    )
    return path


def _level(path):
    return get_resolution_level(open_store(path, mode="r+"), 0)


def _cell(array, fn):
    def damage(path):
        lg = _level(path)
        key = sorted(lg.list_chunks(array))[0]
        lg.write_bytes(array, key, fn(lg.read_bytes(array, key)))
    return damage


def _first_link(value):
    return _cell("links/0/0.0.0", lambda b: struct.pack("<q", value) + b[8:])


def _drop_attribute_cell(path):
    lg = _level(path)
    lg.write_bytes("vertex_attributes/i", sorted(lg.list_chunks("vertex_attributes/i"))[0], b"")


def _root_chunk_shape(path):
    root = zarr.open_group(path, mode="r+")
    block = dict(root.attrs["zarr_vectors"])
    block["chunk_shape"] = [25.0, 25.0, 25.0]
    root.attrs["zarr_vectors"] = block


@pytest.mark.parametrize("damage, expected", [
    (_drop_attribute_cell, "has no cell"),
    (_cell("vertices", lambda b: b[:-12]), "vertex rows but its fragments cover"),
    (_cell("vertices", lambda b: b + b[-12:]), "vertex rows but its fragments cover"),
    (_cell("vertex_attributes/i", lambda b: b[:-4]), "rows of its float32 width"),
    (_first_link(10**6), "outside their chunk"),
    (_first_link(-5), "outside their chunk"),
    (_root_chunk_shape, "does not match the stored chunks"),
])
def test_damaged_graph_fails_level_3(graph, damage, expected):
    assert validate(graph, level=3).ok
    damage(graph)
    result = validate(graph, level=3)
    assert any(expected in e for e in result.errors), result.summary()


def _num_objects(path):
    lg = _level(path)
    lg.write_array_meta("object_index", {"num_objects": 7})


def _num_present(path):
    _level(path).write_array_meta("object_index", {"num_present": 3})


def _short_object_attribute(path):
    zarr.open_group(path, mode="r+")["0/object_attributes/oid"].resize((15,))


def _group_member(path):
    write_groupings(_level(path), {0: [0, 1, 999], 1: [5, 6]})


@pytest.mark.parametrize("damage, expected", [
    (_num_objects, "num_objects=7"),
    (_num_present, "num_present=3"),
    (_short_object_attribute, "has 15 rows for 20 objects"),
    (_group_member, "members that are not objects"),
])
def test_damaged_object_layer_fails_level_3(lines, damage, expected):
    assert validate(lines, level=3).ok
    damage(lines)
    result = validate(lines, level=3)
    assert any(expected in e for e in result.errors), result.summary()


def test_vertex_outside_its_chunk_is_a_warning(graph):
    _cell("vertices", lambda b: struct.pack("<f", 1e9) + b[4:])(graph)
    result = validate(graph, level=3)
    assert result.ok, result.summary()
    assert any("outside its box" in w for w in result.warnings)


def test_repeated_problems_are_capped(lines):
    patch_object_manifests(_level(lines), {o: [((9, 9, 9), 0)] for o in range(20)}, 3)
    result = validate(lines, level=3)
    assert sum("refs non-existent chunk" in e for e in result.errors) == 5
    assert any("15 more" in w for w in result.warnings)


def test_draco_mesh_passes(tmp_path):
    pytest.importorskip("DracoPy")
    path = str(tmp_path / "draco.zv")
    rng = np.random.default_rng(0)
    write_mesh(
        path, rng.uniform(0, 99, (300, 3)).astype("f4"), rng.integers(0, 300, (200, 3)),
        chunk_shape=(50.0,) * 3, encoding="draco",
    )
    result = validate(path, level=5)
    assert result.ok, result.summary()


def test_one_declared_column_over_wider_rows_is_a_warning(tmp_path):
    """0.10's write_polylines declared one column for every attribute."""
    from zarr_vectors.core import convention as zvc
    from zarr_vectors.types.polylines import write_polylines

    path = str(tmp_path / "s")
    line = np.cumsum(np.full((20, 3), 2.5), 0).astype("f4")
    write_polylines(path, [line], chunk_shape=(25.0,) * 3, bounds=([0] * 3, [100] * 3),
                    vertex_attributes={"rgb": [np.zeros((20, 3), "f4")]})
    assert validate(path, level=5).ok
    array = zarr.open_array(f"{path}/0/vertex_attributes/rgb")
    zvc.set_field(array.attrs, "row_shape", [])
    zvc.del_field(array.attrs, "channel_names")
    result = validate(path, level=5)
    assert result.ok, result.errors
    assert any("declares 1 column but its rows hold 3" in w for w in result.warnings)
