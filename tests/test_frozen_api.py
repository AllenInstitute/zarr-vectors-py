"""The names frozen until 1.0 keep their signatures.

``zarr_vectors._stability.FROZEN`` lists them and ``docs/api/index.rst``
publishes the list.  A frozen callable keeps every parameter below, with
the same name, kind and position; it may gain parameters only if they
have defaults.  Changing a snapshot here is changing the promise.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import re
from pathlib import Path
from typing import Any

import pytest

import zarr_vectors as zv
from zarr_vectors._stability import FROZEN

P, K, V = "POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY", "VAR_KEYWORD"

#: Per callable: (name, kind, has_default) of each parameter, self omitted.
#: ``None`` for a property or field, which keeps its name.
SIGNATURES: dict[str, list[tuple[str, str, bool]] | None] = {
    "zarr_vectors.open": [("source", P, False), ("mode", K, True), ("storage", K, True)],
    "zarr_vectors.create": [("target", P, False), ("schema", K, False), ("storage", K, True)],
    "zarr_vectors.Schema": [
        ("ndim", P, True), ("bounds", P, True), ("axes", P, True), ("kind", P, True),
        ("position_dtype", P, True), ("vertex_attributes", P, True),
        ("object_attributes", P, True), ("link_attributes", P, True),
        ("expected", P, True), ("layout", P, True),
    ],
    "zarr_vectors.Layout": [
        ("cells", P, True), ("cell_size", P, True), ("subcells", P, True), ("pack", P, True),
        ("shard_cells", P, True), ("compression", P, True),
        ("target_object_bytes", P, True), ("octree", P, True),
    ],
    "zarr_vectors.Axis": [("name", P, False), ("unit", P, True), ("type", P, True)],
    "zarr_vectors.Dataset.kind_of": [("level", P, True)],
    "zarr_vectors.Dataset.level": [("index", P, True)],
    "zarr_vectors.Dataset.headers": None,
    "zarr_vectors.Dataset.metadata": None,
    "zarr_vectors.Level.vertex_count": None,
    "zarr_vectors.Level.objects": None,
    "zarr_vectors.Level.groups": None,
    "zarr_vectors.Level.select": [("kw", V, False)],
    "zarr_vectors.ObjectCatalog.__getitem__": [("key", P, False)],
    "zarr_vectors.ObjectCatalog.count": None,
    "zarr_vectors.ObjectCatalog.ids": [("present", K, True)],
    "zarr_vectors.api.groups.GroupCatalog": [("level", P, False)],
    "zarr_vectors.api.groups.GroupCatalog.name_rows": [("names", P, False)],
    "zarr_vectors.api.groups.ObjectGroup.members": None,
    "zarr_vectors.ReadResult.positions": None,
    "zarr_vectors.ReadResult.parts": None,
    "zarr_vectors.ReadResult.part_objects": None,
    "zarr_vectors.ReadResult.attributes": None,
    "zarr_vectors.ReadResult.errors": None,
    "zarr_vectors.headers.HeaderRegistry.get": [("format_name", P, False)],
    "zarr_vectors.headers.HeaderRegistry.add": [("format_name", P, False), ("header", P, False)],
}

#: The keywords ``Level.select(**kw)`` is promised to accept.
SELECTION_FIELDS = (
    "level", "bbox", "near", "objects", "groups", "where", "cells",
    "cells_split", "attributes", "limit",
)


def _resolve(name: str) -> Any:
    parts = name.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        rest = parts[i:]
        break
    for attr in rest:
        # Through __dict__ first, so a property is the property object.
        obj = vars(obj)[attr] if attr in getattr(obj, "__dict__", {}) else getattr(obj, attr)
    return obj


def test_every_frozen_name_has_a_snapshot():
    assert set(FROZEN) == set(SIGNATURES)


def test_docs_list_matches_the_manifest():
    text = (Path(__file__).parents[1] / "docs" / "api" / "index.rst").read_text()
    section = text.split("Names frozen until 1.0", 1)[1].split("\n\n\n", 1)[0]
    listed = re.findall(r"^- ``([\w.]+)``$", section, flags=re.M)
    assert listed == list(FROZEN)


@pytest.mark.parametrize("name", FROZEN)
def test_frozen_name_keeps_its_signature(name):
    obj = _resolve(name)
    expected = SIGNATURES[name]
    if expected is None:
        return  # resolving it is the check
    params = [p for p in inspect.signature(obj).parameters.values() if p.name != "self"]
    got = [(p.name, p.kind.name, p.default is not inspect.Parameter.empty) for p in params]
    for frozen in expected:
        assert frozen in got, f"{name}: frozen parameter {frozen} changed or removed"
    positional = [g for g in got if g[1] == P]
    assert positional[: sum(e[1] == P for e in expected)] == [e for e in expected if e[1] == P], (
        f"{name}: positional parameters moved"
    )
    for extra in set(got) - set(expected):
        assert extra[2] or extra[1] == V, f"{name}: new parameter {extra[0]} has no default"


def test_select_keywords_are_selection_fields():
    fields = {f.name for f in dataclasses.fields(zv.Selection)}
    assert set(SELECTION_FIELDS) <= fields
