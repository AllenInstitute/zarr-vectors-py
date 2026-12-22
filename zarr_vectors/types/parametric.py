"""Parametric object I/O for zarr vectors stores.

Parametric objects are algebraic entities (planes, lines, spheres)
defined by coefficients rather than sampled vertices.  They live in
the ``/parametric/`` group at the store root, outside the resolution
level hierarchy — they are resolution-independent.

Each object is stored as a type tag followed by its coefficients.
A type registry in the ``/parametric/`` group's attributes maps type IDs to names
and coefficient schemas so readers can parse any object without
hardcoded knowledge of every type.

Supported built-in types:

- **Plane** (type 0): ``Ax + By + Cz + D = 0`` → coefficients ``[A, B, C, D]``
- **Line** (type 1): ``P(t) = P₀ + t·d`` → coefficients ``[x0, y0, z0, dx, dy, dz]``
- **Sphere** (type 2): ``|P - C|² = r²`` → coefficients ``[cx, cy, cz, r]``
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from zarr_vectors.core.metadata import (
    DEFAULT_PARAMETRIC_TYPES,
    ParametricTypeDef,
)
from zarr_vectors.core.store import (
    create_store,
    get_parametric_group,
    open_store,
    read_parametric_types,
    write_parametric_types,
)
from zarr_vectors.exceptions import ArrayError

if TYPE_CHECKING:
    from zarr_vectors.core.group import Group
    from zarr_vectors.core.store import ReadSource


# ===================================================================
# Write
# ===================================================================

def write_parametric_objects(
    store_path: str,
    objects: list[dict[str, Any]],
    *,
    object_attributes: dict[str, npt.NDArray] | None = None,
    groups: dict[int, list[int]] | None = None,
    group_attributes: dict[str, npt.NDArray] | None = None,
    custom_types: list[ParametricTypeDef] | None = None,
    create_new_store: bool = False,
    store_kwargs: dict[str, Any] | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """Write parametric objects to a zarr vectors store.

    Objects are appended after any already in the store's ``/parametric/``
    group, so object indices keep their meaning.

    Args:
        store_path: Path to the store.
        objects: List of dicts, each with:
            - ``"type"``: type name (``"plane"``, ``"line"``, ``"sphere"``)
              or integer type ID.
            - ``"coefficients"``: list of floats matching the type's schema.
            - Optionally ``"name"``: human-readable name for the object.
        object_attributes: Per-object attributes of this call's objects as
            ``{name: (O,) or (O,C)}``.  A store that already holds objects
            needs exactly the names it already has.
        groups: Group memberships ``{group_id: [object_indices]}``, indices
            counting within ``objects``.  An existing group ID gains members.
        group_attributes: Per-group attributes ``{name: (G,) or (G,C)}`` for
            the groups this call adds; the stored rows and these must
            together cover every group.
        custom_types: Additional parametric type definitions beyond the
            built-in plane/line/sphere.
        create_new_store: If True, create a new store.  Otherwise open
            existing.
        store_kwargs: Extra kwargs passed to ``create_store`` (e.g.
            ``root_metadata`` fields).

    Returns:
        Summary dict with ``object_count`` and ``type_counts`` for the
        objects written by this call.

    Raises:
        ArrayError: If an object has an unknown type or wrong coefficient
            count, or the attributes or groups do not fit what is stored.
            Nothing is written in that case.
    """
    # Open or create store
    if create_new_store:
        kw = dict(store_kwargs or {})
        # Allow callers that still pass ``spatial_index_dims`` (the
        # in-memory RootMetadata field name) — translate to ``axes``.
        if "spatial_index_dims" in kw and "axes" not in kw:
            kw["axes"] = kw.pop("spatial_index_dims")
        kw.setdefault("axes", [
            {"name": "x", "type": "space"},
            {"name": "y", "type": "space"},
            {"name": "z", "type": "space"},
        ])
        kw.setdefault("chunk_shape", (1000.0, 1000.0, 1000.0))
        kw.setdefault("bounds", ([0, 0, 0], [1000, 1000, 1000]))
        kw.setdefault("geometry_types", ["point_cloud"])
        root = create_store(store_path, backend=backend, **kw)
    else:
        root = open_store(store_path, mode="r+", backend=backend)

    para = get_parametric_group(root)

    # Type registry: the built-ins, what the store has, then this call's.
    registry = {t.type_id: t for t in DEFAULT_PARAMETRIC_TYPES}
    registry.update({t.type_id: t for t in read_parametric_types(root)})
    for t in custom_types or ():
        known = registry.get(t.type_id)
        if known is not None and (
            known.name != t.name or list(known.coefficients) != list(t.coefficients)
        ):
            raise ArrayError(
                f"custom type ID {t.type_id} ({t.name!r}) is already "
                f"{known.name!r} with coefficients {known.coefficients}"
            )
        registry[t.type_id] = t
    type_by_name = {t.name: t for t in registry.values()}

    # What is already stored
    rows: list[list[float]] = []
    names: list[str] = []
    if para.standalone_array_exists("objects"):
        rows = para.read_array("objects").tolist()
        names = [b.decode("utf-8") for b in para.read_vlen_array("names")]
    n_old = len(rows)

    # Encode objects
    n_objects = len(objects)
    type_counts: dict[str, int] = {}

    for i, obj in enumerate(objects):
        # Resolve type
        obj_type = obj.get("type")
        if isinstance(obj_type, str):
            if obj_type not in type_by_name:
                raise ArrayError(
                    f"Object {i}: unknown type '{obj_type}'. "
                    f"Known types: {list(type_by_name.keys())}"
                )
            tdef = type_by_name[obj_type]
        elif isinstance(obj_type, (int, np.integer)) and not isinstance(obj_type, bool):
            if int(obj_type) not in registry:
                raise ArrayError(
                    f"Object {i}: unknown type ID {obj_type}. "
                    f"Known IDs: {list(registry.keys())}"
                )
            tdef = registry[int(obj_type)]
        else:
            raise ArrayError(
                f"Object {i}: 'type' must be a string name or integer ID, "
                f"got {type(obj_type)}"
            )

        coeffs = obj.get("coefficients", [])
        if len(coeffs) != len(tdef.coefficients):
            raise ArrayError(
                f"Object {i} (type '{tdef.name}'): expected "
                f"{len(tdef.coefficients)} coefficients "
                f"({tdef.coefficients}), got {len(coeffs)}"
            )

        # Row: [type_id, coeff0, coeff1, ...]
        rows.append([float(tdef.type_id)] + [float(c) for c in coeffs])

        type_counts[tdef.name] = type_counts.get(tdef.name, 0) + 1
        names.append(obj.get("name", f"{tdef.name}_{n_old + i}"))

    # Object attributes: one row per object, stored ones first.
    new_attrs = {k: np.asarray(v) for k, v in (object_attributes or {}).items()}
    old_attrs = _read_attributes(para, "object_attributes")
    if n_old and n_objects and set(new_attrs) != set(old_attrs):
        raise ArrayError(
            f"the store has object attributes {sorted(old_attrs)}; this call "
            f"gives {sorted(new_attrs)}"
        )
    for name, arr in new_attrs.items():
        if arr.ndim == 0 or len(arr) != n_objects:
            raise ArrayError(
                f"object_attributes[{name!r}] needs {n_objects} rows, "
                f"got shape {arr.shape}"
            )
        if name in old_attrs:
            new_attrs[name] = _append_rows(old_attrs[name], arr, name)

    # Groups: members move past the stored objects.
    members: list[list[int]] = []
    if para.standalone_array_exists("groups"):
        members = [
            np.frombuffer(b, dtype=np.int64).tolist()
            for b in para.read_vlen_array("groups")
        ]
    for gid, indices in (groups or {}).items():
        bad = [i for i in indices if not 0 <= i < n_objects]
        if gid < 0 or bad:
            raise ArrayError(
                f"groups[{gid}]: group IDs must not be negative and members "
                f"must be in [0, {n_objects})"
            )
        members.extend([] for _ in range(gid + 1 - len(members)))
        members[gid] = members[gid] + [n_old + int(i) for i in indices]

    new_group_attrs: dict[str, npt.NDArray] = {}
    old_group_attrs = _read_attributes(para, "group_attributes")
    for name, value in (group_attributes or {}).items():
        arr = np.asarray(value)
        if name in old_group_attrs:
            arr = _append_rows(old_group_attrs[name], arr, name)
        new_group_attrs[name] = arr
    for name in set(old_group_attrs) | set(new_group_attrs):
        arr = new_group_attrs.get(name, old_group_attrs.get(name))
        if (members or name in new_group_attrs) and len(arr) != len(members):
            raise ArrayError(
                f"group_attributes[{name!r}] would have {len(arr)} rows for "
                f"{len(members)} groups"
            )

    # Everything checked; write.
    write_parametric_types(root, list(registry.values()))

    if n_objects:
        # Rows are padded to one length: types differ in coefficient count.
        max_len = max(len(r) for r in rows)
        data = np.full((len(rows), max_len), np.nan, dtype=np.float64)
        for i, row in enumerate(rows):
            data[i, : len(row)] = row
        para.write_array(
            "objects", data,
            attributes={
                "zv_array": "parametric_objects",
                "num_objects": len(rows),
                "max_row_length": max_len,
                "dtype": "float64",
            },
        )

        # Names: a 1D vlen-bytes array, one element per name.
        para.write_vlen_array(
            "names", [n.encode("utf-8") for n in names],
            attributes={
                "zv_array": "parametric_names",
                "num_objects": len(rows),
            },
        )

    # Each attribute is a standalone array under ``object_attributes/<name>``.
    for attr_name, arr in new_attrs.items():
        para.write_array(
            f"object_attributes/{attr_name}", arr,
            attributes={
                "zv_array": "object_attribute",
                "name": attr_name,
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
            },
        )

    # Groups: a 1D vlen-bytes array, each blob the int64 members of one group.
    if groups:
        para.write_vlen_array(
            "groups", [np.array(m, dtype=np.int64).tobytes() for m in members],
            attributes={"zv_array": "groups", "num_groups": len(members)},
        )

    for attr_name, arr in new_group_attrs.items():
        para.write_array(
            f"group_attributes/{attr_name}", arr,
            attributes={
                "zv_array": "groupings_attribute",
                "name": attr_name,
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
            },
        )

    return {
        "object_count": n_objects,
        "type_counts": type_counts,
    }


def _read_attributes(para: Group, family: str) -> dict[str, npt.NDArray]:
    """The stored ``<family>/<name>`` arrays of the parametric group."""
    if family not in para.children():
        return {}
    return {
        name: para.read_array(f"{family}/{name}")
        for name in para[family].children()
    }


def _append_rows(old: npt.NDArray, new: npt.NDArray, name: str) -> npt.NDArray:
    if new.ndim != old.ndim or new.shape[1:] != old.shape[1:]:
        raise ArrayError(
            f"attribute {name!r} has rows of shape {old.shape[1:]} in the "
            f"store, got shape {new.shape}"
        )
    return np.concatenate((old, new))


# ===================================================================
# Read
# ===================================================================

def read_parametric_objects(
    store_path: ReadSource,
    *,
    backend: str | None = None,
) -> list[dict[str, Any]]:
    """Read all parametric objects from a zarr vectors store.

    Args:
        store_path: URL or path to the store, a pre-built zarr Store,
            or an already-open Group.

    Returns:
        List of dicts, each with:
        - ``"type"``: type name string
        - ``"type_id"``: integer type ID
        - ``"coefficients"``: list of float coefficient values
        - ``"coefficient_names"``: list of coefficient name strings
        - ``"name"``: object name (if stored)
    """
    root = open_store(store_path, backend=backend)
    para = get_parametric_group(root)

    # Read type registry
    types = read_parametric_types(root)
    type_by_id = {t.type_id: t for t in types}

    # Read encoded objects from the standalone chunked array.
    if not para.standalone_array_exists("objects"):
        return []
    data = para.read_array("objects")
    attrs = para.read_array_attrs("objects")
    if "num_objects" not in attrs:
        return []
    n_objects = int(attrs["num_objects"])

    # Read names from the vlen-bytes array if present.
    if para.standalone_array_exists("names"):
        names = [b.decode("utf-8") for b in para.read_vlen_array("names")]
    else:
        names = [f"object_{i}" for i in range(n_objects)]

    # Decode objects
    result: list[dict[str, Any]] = []
    for i in range(n_objects):
        row = data[i]
        type_id = int(row[0])
        tdef = type_by_id.get(type_id)
        if tdef is None:
            result.append({
                "type": f"unknown_{type_id}",
                "type_id": type_id,
                "coefficients": row[1:].tolist(),
                "coefficient_names": [],
                "name": names[i] if i < len(names) else f"object_{i}",
            })
            continue

        n_coeffs = len(tdef.coefficients)
        coeffs = row[1 : 1 + n_coeffs].tolist()

        result.append({
            "type": tdef.name,
            "type_id": type_id,
            "coefficients": coeffs,
            "coefficient_names": tdef.coefficients,
            "name": names[i] if i < len(names) else f"object_{i}",
        })

    return result
