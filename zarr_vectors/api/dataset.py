"""The entry point: a dataset you can ask questions of.

``zarr_vectors``' top-level namespace currently exports ten names, all of
them store-shaped — ``Group``, ``create_store``, ``open_store``,
``rebind``.  Not one of them is about the data.  The consequence shows up
downstream: across four consuming repositories only three import sites go
through the top-level package, while ``core.store`` is imported in
seventy-seven files and ``core.arrays`` in sixty-seven.  Every internal
change breaks them, because the internals *are* the interface they were
given.

:class:`Dataset` is the interface they should have been given.  It talks
about bounds, axes, geometry kinds and resolution levels; it never
mentions a chunk, a bin, a shard, a compressor or a backend.  Underneath,
in this phase, it delegates to exactly the readers and writers that exist
today — so adopting it is safe before any internals move, which is the
whole point of introducing it first.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import numpy.typing as npt

# One parser for the whole package.  There were two -- this and the one
# in ``_api_version`` -- for a syntax that has to mean the same thing in
# both.
from zarr_vectors._api_version import parse_version as _parse_version
from zarr_vectors._api_version import satisfies as _satisfies
from zarr_vectors.api.level import Level
from zarr_vectors.api.result import ReadResult
from zarr_vectors.api.schema import Layout, Schema, SchemaConflict, StorageOptions
from zarr_vectors.api.select import Query
from zarr_vectors.constants import GEOM_POLYLINE
from zarr_vectors.exceptions import ArrayError, MetadataError, StoreError, ZVError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.core.group import Group

__all__ = [
    "Dataset",
    "FormatError",
    "aopen",
    "create",
    "open",
    "open_or_create",
    "require_format",
]


class FormatError(ZVError):
    """The store's on-disk format is not one this code can serve."""


class Dataset:
    """A zarr-vectors store, addressed by what is in it.

    Build one with :func:`open`, :func:`create` or :func:`open_or_create`
    rather than by calling the constructor.
    """

    __slots__ = ("_group", "_meta", "_levels", "_storage", "_url")

    def __init__(self, group: Group, *, storage: StorageOptions | None = None) -> None:
        self._group = group
        self._storage = storage or StorageOptions()
        self._meta: Any = None
        self._levels: dict[int, Level] = {}
        self._url: str | None = None

    # ---------------- identity ----------------

    @property
    def url(self) -> str:
        """Where this dataset lives.

        A string for every backend.  ``Group.path`` raises for anything
        that is not a local store, which is why nothing here uses it.
        """
        if self._url is None:
            self._url = str(self._group.url)
        return self._url

    @property
    def _root_meta(self) -> Any:
        if self._meta is None:
            from zarr_vectors.core.store import read_root_metadata

            self._meta = read_root_metadata(self._group)
        return self._meta

    @property
    def format_version(self) -> tuple[int, ...]:
        """On-disk format version, parsed and comparable.

        Downstream currently hard-codes ``REQUIRED_ZV_FORMAT = (0, 9)``
        and reaches for ``constants.FORMAT_VERSION`` to check it, because
        the store never offered the number in a comparable form.
        """
        return _parse_version(getattr(self._root_meta, "zv_version", "0.0.0") or "0.0.0")

    @property
    def capabilities(self) -> frozenset[str]:
        """Optional format features this store declares."""
        return frozenset(getattr(self._root_meta, "format_capabilities", None) or ())

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    # ---------------- shape ----------------

    @property
    def ndim(self) -> int:
        # sid_ndim, not spatial_index_dims: the latter is the axes list.
        return int(getattr(self._root_meta, "sid_ndim", 3) or 3)

    @property
    def bounds(self) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
        """``(min_corner, max_corner)`` in coordinate units.

        Downstream reads this today as
        ``root.attrs.to_dict()["zarr_vectors"]["bounds"]`` in at least
        three repositories.  That expression encodes the attribute
        layout, so it breaks whenever the layout moves.
        """
        raw = getattr(self._root_meta, "bounds", None)
        if not raw:
            raise MetadataError(f"{self.url} declares no bounds")
        return np.asarray(raw[0], dtype=np.float64), np.asarray(raw[1], dtype=np.float64)

    @property
    def axes(self) -> tuple[dict[str, str], ...]:
        """Axis descriptors: name, type, and unit where declared."""
        declared = getattr(self._root_meta, "spatial_index_dims", None) or ()
        return tuple(dict(a) for a in declared)

    @property
    def kinds(self) -> tuple[str, ...]:
        """Geometry types present, e.g. ``("streamline",)``."""
        return tuple(getattr(self._root_meta, "geometry_types", None) or ())

    def kind_of(self, level: int = 0) -> str:
        """The geometry type a read at ``level`` should be decoded as.

        ``level`` is accepted and currently ignored: geometry type is a
        store-wide declaration, and a pyramid's coarser levels hold the
        same kind as level 0.  It stays in the signature because a
        composite store's levels could differ, and a caller should not
        have to change their call when that lands.
        """
        del level  # see above
        kinds = self.kinds
        if not kinds:
            raise MetadataError(
                f"{self.url} declares no geometry_types, so there is no way to "
                f"know how to decode it. Write geometry to it first."
            )
        return kinds[0]

    # ---------------- navigation ----------------

    @property
    def levels(self) -> tuple[int, ...]:
        from zarr_vectors.core.store import list_resolution_levels

        return tuple(list_resolution_levels(self._group))

    def level(self, index: int = 0) -> Level:
        if index not in self._levels:
            self._levels[index] = Level(self, index)
        return self._levels[index]

    def __getitem__(self, index: int) -> Level:
        return self.level(index)

    def __iter__(self) -> Any:
        return iter(self.level(i) for i in self.levels)

    def resolution(self, *, scale: float) -> Level:
        """The level whose cell size is closest to ``scale``.

        What a viewer actually wants: not "level 2" but "roughly this
        many units per cell", so the choice survives a change in how many
        levels the pyramid has.
        """
        best: tuple[float, int] | None = None
        for index in self.levels:
            cell = self.level(index).scale
            if not cell:
                continue
            distance = abs(float(np.mean(cell)) - float(scale))
            if best is None or distance < best[0]:
                best = (distance, index)
        if best is None:
            raise MetadataError(f"{self.url} has no level with a known cell size")
        return self.level(best[1])

    @property
    def metadata(self) -> Any:
        """Namespaced application metadata stored in the root.

        Replaces reaching for ``root.attrs`` directly, which three
        downstream modules do today and which has no protection against
        two writers of different keys losing each other's.
        """
        from zarr_vectors.core.user_metadata import Metadata

        return Metadata(self._group)

    @property
    def groups(self) -> Any:
        """Object groups at level 0, keyed by name."""
        return self.level(0).groups

    @property
    def headers(self) -> Any:
        """Opaque per-format header blocks."""
        from zarr_vectors.headers.registry import HeaderRegistry

        return HeaderRegistry(self._group)

    # ---------------- reading ----------------

    def select(self, **kw: Any) -> Query:
        # ``level=None`` is the documented "not specified" sentinel -- it is
        # what lets level 0 be requested explicitly, which is why
        # ``Selection.level`` defaults to None rather than 0 and why
        # FEATURES advertises ``selection-level-optional``.  Coercing it
        # with ``int()`` raised TypeError on the one spelling the API tells
        # callers to use.
        level = kw.get("level")
        return self.level(0 if level is None else int(level)).select(**kw)

    def read(self, **kw: Any) -> ReadResult:
        return self.select(**kw).read()

    async def aread(self, **kw: Any) -> ReadResult:
        return await self.select(**kw).aread()

    # ---------------- writing ----------------

    def add_points(
        self,
        positions: npt.ArrayLike,
        *,
        attributes: Mapping[str, npt.ArrayLike] | None = None,
        object_ids: npt.ArrayLike | None = None,
        object_attributes: Mapping[str, npt.ArrayLike] | None = None,
        groups: Mapping[int, Sequence[int]] | None = None,
        layout: Layout | None = None,
        on_out_of_bounds: Literal["raise", "ignore", "expand"] = "raise",
    ) -> dict[str, Any]:
        """Write a point cloud."""
        from zarr_vectors.types.points import write_points

        n = _n_rows(positions, "positions")
        _check_rows("object_ids", object_ids, n, "points")
        _check_columns("attributes", attributes, n, "points")
        _check_groups(groups)
        if object_attributes:
            n_objects = (
                n if object_ids is None
                else len(np.unique(np.asarray(object_ids)))
            )
            _check_columns("object_attributes", object_attributes, n_objects, "objects")

        return self._write(
            write_points, positions,
            vertex_attributes=dict(attributes or {}) or None,
            object_ids=object_ids,
            object_attributes=dict(object_attributes or {}) or None,
            groups=dict(groups or {}) or None,
            layout=layout, out_of_bounds=on_out_of_bounds,
        )

    def add_polylines(
        self,
        polylines: Sequence[npt.ArrayLike],
        *,
        attributes: Mapping[str, npt.ArrayLike] | None = None,
        object_attributes: Mapping[str, npt.ArrayLike] | None = None,
        groups: Mapping[int, Sequence[int]] | None = None,
        layout: Layout | None = None,
        streamlines: bool = False,
        on_out_of_bounds: Literal["raise", "ignore", "expand"] = "raise",
    ) -> dict[str, Any]:
        """Write polylines, or streamlines when ``streamlines=True``.

        Each ``attributes`` value is a list of one array per polyline.
        """
        from zarr_vectors.constants import GEOM_STREAMLINE
        from zarr_vectors.types.polylines import write_polylines

        polylines = list(polylines)
        lengths = [_n_rows(p, f"polylines[{i}]") for i, p in enumerate(polylines)]
        for name, value in (attributes or {}).items():
            if not hasattr(value, "__len__") or (len(value) and np.ndim(value[0]) == 0):
                raise ArrayError(
                    f"attributes[{name!r}] must be one array per polyline -- "
                    f"a list of {len(polylines)} arrays, each with one row "
                    f"per vertex of its polyline -- not a single flat array."
                )
            if len(value) != len(polylines):
                raise ArrayError(
                    f"attributes[{name!r}] has {len(value)} arrays but there "
                    f"are {len(polylines)} polylines."
                )
            for i, (part, n_i) in enumerate(zip(value, lengths)):
                _check_rows(f"attributes[{name!r}][{i}]", part, n_i, f"vertices in polyline {i}")
        _check_columns("object_attributes", object_attributes, len(polylines), "polylines")
        _check_groups(groups)

        return self._write(
            write_polylines, polylines,
            vertex_attributes=dict(attributes or {}) or None,
            object_attributes=dict(object_attributes or {}) or None,
            groups=dict(groups or {}) or None,
            geometry_type=GEOM_STREAMLINE if streamlines else GEOM_POLYLINE,
            layout=layout, out_of_bounds=on_out_of_bounds,
        )

    def polyline_writer(
        self,
        *,
        streamlines: bool = False,
        layout: Layout | None = None,
        spool_dir: Any = None,
    ) -> Any:
        """Write polylines in batches, for data too large to pass at once.

        Takes what :meth:`add_polylines` takes, in batches of whole
        polylines given as flat arrays: ``positions`` ``(N, D)`` plus
        ``lengths`` ``(P,)``, the layout TRX already uses.  Each batch is
        spooled to ``spool_dir`` (default: the system temporary
        directory, which needs room for about one copy of the data), and
        level 0 is written on close.  The store is the one
        :meth:`add_polylines` writes from the same polylines::

            with ds.polyline_writer(streamlines=True) as w:
                for positions, lengths in batches:
                    w.append(positions, lengths)

        Positions must lie inside the store's bounds.  Leaving the
        ``with`` block on an exception discards the batches and leaves
        the store as it was.

        Experimental: the writer's methods may still change.

        Returns:
            A :class:`~zarr_vectors.types.polyline_writer.PolylineWriter`.
        """
        from zarr_vectors.constants import GEOM_STREAMLINE
        from zarr_vectors.types.polyline_writer import PolylineWriter

        schema = Schema.from_store(self._root_meta)
        self._refuse_overwrite()
        effective = (
            schema.layout if layout is None
            else _inherit_grid(layout, schema.layout)
        )
        resolved = effective.resolve(schema, store_kind=self._store_kind())
        if layout is not None:
            _check_layout_matches_store(self.url, schema, resolved)
        names: dict[str, set[str]] = {"vertex_attributes": set(), "object_attributes": set()}

        def check(batch: Mapping[str, Any]) -> None:
            _check_declared(schema, batch)
            for kwarg, columns in batch.items():
                names[kwarg].update(columns)

        def on_close(_summary: dict[str, Any]) -> None:
            self._meta = None
            self._levels.clear()
            _stamp_declared(
                self, schema, {k: dict.fromkeys(v) for k, v in names.items()},
            )

        return PolylineWriter(
            self._group,
            chunk_shape=resolved.chunk_shape,
            bin_shape=resolved.bin_shape,
            shard_shape=resolved.shard_shape,
            compressor=resolved.compressor,
            dtype=self._position_dtype(),
            geometry_type=GEOM_STREAMLINE if streamlines else GEOM_POLYLINE,
            spool_dir=spool_dir,
            check=check,
            on_close=on_close,
        )

    def add_lines(
        self,
        endpoints: npt.ArrayLike,
        *,
        attributes: Mapping[str, npt.ArrayLike] | None = None,
        object_attributes: Mapping[str, npt.ArrayLike] | None = None,
        layout: Layout | None = None,
        on_out_of_bounds: Literal["raise", "ignore", "expand"] = "raise",
    ) -> dict[str, Any]:
        """Write line segments, as an ``(M, 2, D)`` array.

        ``write_lines`` takes no ``groups``; a line store's objects are
        its lines and the writer has no grouping array.  Write the
        groupings through :mod:`zarr_vectors.building` if you need them.
        """
        from zarr_vectors.types.lines import write_lines

        _check_columns(
            "object_attributes", object_attributes, _n_rows(endpoints, "endpoints"), "lines"
        )

        return self._write(
            write_lines, endpoints,
            vertex_attributes=dict(attributes or {}) or None,
            object_attributes=dict(object_attributes or {}) or None,
            layout=layout, out_of_bounds=on_out_of_bounds,
        )

    def add_mesh(
        self,
        vertices: npt.ArrayLike,
        faces: npt.ArrayLike,
        *,
        attributes: Mapping[str, npt.ArrayLike] | None = None,
        object_attributes: Mapping[str, npt.ArrayLike] | None = None,
        object_ids: npt.ArrayLike | None = None,
        layout: Layout | None = None,
        on_out_of_bounds: Literal["raise", "ignore", "expand"] = "raise",
    ) -> dict[str, Any]:
        """Write a triangulated surface."""
        from zarr_vectors.types.meshes import write_mesh

        n = _n_rows(vertices, "vertices")
        _check_rows("object_ids", object_ids, n, "vertices")
        _check_columns("attributes", attributes, n, "vertices")
        if object_attributes and object_ids is not None:
            _check_columns(
                "object_attributes", object_attributes,
                len(np.unique(np.asarray(object_ids))), "objects",
            )

        return self._write(
            write_mesh, vertices, faces,
            vertex_attributes=dict(attributes or {}) or None,
            object_attributes=dict(object_attributes or {}) or None,
            object_ids=object_ids,
            layout=layout, out_of_bounds=on_out_of_bounds,
        )

    def add_graph(
        self,
        positions: npt.ArrayLike,
        edges: npt.ArrayLike,
        *,
        attributes: Mapping[str, npt.ArrayLike] | None = None,
        edge_attributes: Mapping[str, npt.ArrayLike] | None = None,
        object_attributes: Mapping[str, npt.ArrayLike] | None = None,
        object_ids: npt.ArrayLike | None = None,
        tree: bool = False,
        layout: Layout | None = None,
        on_out_of_bounds: Literal["raise", "ignore", "expand"] = "raise",
    ) -> dict[str, Any]:
        """Write a graph, or a skeleton when ``tree=True``."""
        from zarr_vectors.types.graphs import write_graph

        n = _n_rows(positions, "positions")
        _check_rows("object_ids", object_ids, n, "nodes")
        _check_columns("attributes", attributes, n, "nodes")
        _check_columns("edge_attributes", edge_attributes, _n_rows(edges, "edges"), "edges")
        if object_attributes and object_ids is not None:
            _check_columns(
                "object_attributes", object_attributes,
                len(np.unique(np.asarray(object_ids))), "objects",
            )

        # ``kind=``, not the ``is_tree=`` alias: that alias is deprecated
        # and warns on every call, so the supported surface was emitting a
        # DeprecationWarning about its own implementation on every
        # ``add_graph``.
        return self._write(
            write_graph, positions, edges,
            vertex_attributes=dict(attributes or {}) or None,
            link_attributes=dict(edge_attributes or {}) or None,
            object_attributes=dict(object_attributes or {}) or None,
            object_ids=object_ids, kind="skeleton" if tree else "graph",
            layout=layout, out_of_bounds=on_out_of_bounds,
        )

    def _write(
        self, writer: Any, *data: Any, layout: Layout | None = None, **kwargs: Any,
    ) -> dict[str, Any]:
        """Resolve the layout, then call the legacy writer.

        This is the one place the four physical parameters are produced,
        and they are produced from the store's own declared bounds — so a
        second write into an existing store lands on the same grid as the
        first, rather than on whatever grid the caller happened to pass.
        """
        schema = Schema.from_store(self._root_meta)
        self._refuse_overwrite()
        effective = (
            schema.layout if layout is None
            else _inherit_grid(layout, schema.layout)
        )
        resolved = effective.resolve(schema, store_kind=self._store_kind())
        if layout is not None:
            _check_layout_matches_store(self.url, schema, resolved)
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        # The schema's position dtype; the writers default to float32.
        kwargs.setdefault("dtype", self._position_dtype())
        # Checked BEFORE the write: a declaration the data contradicts is
        # worth catching while the store is still as it was.
        _check_declared(schema, kwargs)
        self._meta = None  # geometry_types and bounds may change
        self._levels.clear()
        report: dict[str, Any] = writer(
            self._group, *data,
            chunk_shape=resolved.chunk_shape,
            bin_shape=resolved.bin_shape,
            shard_shape=resolved.shard_shape,
            compressor=resolved.compressor,
            **kwargs,
        )
        _stamp_declared(self, schema, kwargs)
        return report

    def _refuse_overwrite(self) -> None:
        """Raise if level 0 already holds geometry: ``add_*`` cannot append."""
        if 0 not in self.levels:
            return
        try:
            count = int(self.level(0).vertex_count)
        except (MetadataError, StoreError, KeyError):
            return
        if count > 0:
            raise StoreError(
                f"{self.url} already holds {count} vertices at level 0. "
                f"Dataset.add_* writes a store's geometry once; it cannot "
                f"append, and calling it again would partly overwrite what "
                f"is there. Concatenate the batches and write them in one "
                f"call, or write each batch to its own store."
            )

    def _position_dtype(self) -> str:
        """The vertex dtype level 0 declares; ``float32`` when it has none."""
        from zarr_vectors.core.arrays import vertices_dtype
        from zarr_vectors.core.store import get_resolution_level

        try:
            return np.dtype(
                vertices_dtype(get_resolution_level(self._group, 0))
            ).name
        except Exception:  # noqa: BLE001 - no level 0 yet: writer default
            return "float32"

    def _store_kind(self) -> str:
        from zarr_vectors.core.backends import detect_scheme

        try:
            return "local" if detect_scheme(self.url) in ("", "file") else "object"
        except Exception:
            return "local"

    def editing(self, *, level: int = 0, in_place: bool = False, **kw: Any) -> Any:
        """Open a batch of edits addressed by intent.

        ``with ds.editing() as edit: edit.move_vertex(object=7, index=3,
        to=...)`` -- no chunk coordinates, no fragment indices.

        Edits are copy-on-write by default: the edited object is
        reallocated under a new id and the original is left readable.
        ``in_place=True`` asks for overwrite instead, but object-bearing
        geometry may reallocate regardless -- always check
        ``edit.renamed()``, or the object you edited will appear
        unchanged.
        """
        from zarr_vectors.api.edit import EditPlan

        return EditPlan(self, level=level, **kw)

    # ---------------- maintenance ----------------

    def build_pyramid(
        self, *, factors: Sequence[tuple[float, float]], method: str = "per_object",
        **kw: Any,
    ) -> dict[str, Any]:
        """Build coarser levels.

        ``method`` selects the coarsener: ``"per_object"`` is core's, and
        anything :func:`coarsen_methods` also lists comes from an
        installed strategy package.  Pass that strategy's own knobs as
        ``options={...}``.
        """
        from zarr_vectors.multiresolution.coarsen import build_pyramid

        # The handle, not ``self.url``.  ``Group.url`` is ``repr(store)``
        # for anything that is not a LocalStore, so re-opening it failed
        # outright on a memory- or object-backed dataset; and even for a
        # URL it dropped this dataset's StorageOptions, so credentials and
        # a forced backend were silently lost.  Passing the handle also
        # means a dataset opened ``mode="r"`` can no longer write a
        # pyramid -- the old path re-opened as ``"r+"`` and escalated.
        out = build_pyramid(self._group, factors=list(factors), method=method, **kw)
        self._levels.clear()
        self._meta = None
        return out

    def validate(self, *, level: int = 3) -> Any:
        from zarr_vectors.validate import validate as _validate

        # Likewise.  This one was broken for LOCAL stores too: ``url`` is a
        # ``file://`` URI and level 1 did a raw ``Path()`` on it, so every
        # validation through this method failed at level 1 and returned.
        return _validate(self._group, level=level)

    def commit(self, message: str = "zarr-vectors write") -> str | None:
        """Commit, for backends that have transactions.  ``None`` otherwise."""
        from zarr_vectors.core.store import commit as _commit

        return _commit(self._group, message)

    # ---------------- escape hatch ----------------

    @property
    def store(self) -> Group:
        """The underlying storage handle.

        Deliberately named as an escape hatch and deliberately present:
        pretending the layer below does not exist would only mean
        consumers reach past the facade in ways nobody can find later.
        Reaching for this is a signal that something is missing here.
        """
        return self._group

    def __repr__(self) -> str:
        try:
            kinds = ", ".join(self.kinds) or "empty"
            return f"Dataset({self.url!r}, {kinds}, levels={list(self.levels)})"
        except Exception:
            return f"Dataset({self.url!r})"


# =====================================================================
# Entry points
# =====================================================================


def open(
    source: Any,
    *,
    mode: Literal["r", "r+"] = "r",
    storage: StorageOptions | None = None,
) -> Dataset:
    """Open an existing dataset.

    Accepts a path, a URL, an already-open store handle, or a
    pre-constructed ``zarr`` Store — the last of which is what a browser
    host supplies, since a fetch-backed Store is the only way in there.

    The backend is resolved, never asked for: explicit
    :attr:`StorageOptions.backend`, then ``$ZARR_VECTORS_BACKEND``, then
    the URL scheme.
    """
    from zarr_vectors.core.store import open_store

    storage = storage or StorageOptions()
    group = open_store(
        source, mode,
        backend=storage.resolve_backend(str(source)),
        storage_options=storage.resolve_options(str(source)),
    )
    return Dataset(group, storage=storage)


def create(
    target: Any,
    *,
    schema: Schema,
    storage: StorageOptions | None = None,
) -> Dataset:
    """Create a new dataset from a :class:`Schema`.

    Raises if something already exists at ``target`` — use
    :func:`open_or_create` when either outcome is acceptable.
    """
    from zarr_vectors.core.store import create_store

    storage = storage or StorageOptions()
    resolved = schema.layout.resolve(schema, store_kind=_kind_of_url(str(target)))
    group = create_store(
        target,
        bounds=(list(resolved.bounds[0]), list(resolved.bounds[1])),
        chunk_shape=resolved.chunk_shape,
        base_bin_shape=resolved.bin_shape,
        compressor=resolved.compressor,
        # Resolved but never recorded, so a Dataset created against an
        # object store declared nothing and every array a writer added
        # later came out flat -- the store contradicting its own layout.
        shard_shape=resolved.shard_shape,
        octree_sharding=resolved.octree,
        ndim=schema.ndim,
        vertex_dtype=schema.position_dtype,
        axes=cast("Any", [a.to_ngff() for a in schema.axes]) if schema.axes else None,
        geometry_types=[schema.kind] if schema.kind else None,
        attribute_specs=schema.to_root_block() or None,
        backend=storage.resolve_backend(str(target)),
        storage_options=storage.resolve_options(str(target)),
    )
    return Dataset(group, storage=storage)


def open_or_create(
    target: Any,
    *,
    schema: Schema,
    storage: StorageOptions | None = None,
    on_conflict: Literal["raise", "keep"] = "raise",
) -> Dataset:
    """Open ``target`` if it exists, otherwise create it — idempotently.

    When it exists, ``schema`` is *checked* against what is on disk and a
    disagreement raises :class:`SchemaConflict`.  That deliberately
    overturns the existing behaviour, in which ``_create_or_open_store``
    silently drops ``bounds`` and ``chunk_shape`` for an existing path:
    that silence is how a store ends up with a declared grid that
    contradicts its own chunk keys, after which a bbox read looks for
    coordinates that were never written and returns nothing, with no
    error raised anywhere.

    Pass ``on_conflict="keep"`` to accept what is on disk instead.
    """
    from zarr_vectors.core.store import open_store

    storage = storage or StorageOptions()
    try:
        group = open_store(
            target, "r+",
            backend=storage.resolve_backend(str(target)),
            storage_options=storage.resolve_options(str(target)),
        )
    except (StoreError, FileNotFoundError, KeyError):
        return create(target, schema=schema, storage=storage)

    dataset = Dataset(group, storage=storage)
    if on_conflict == "keep":
        return dataset
    existing = Schema.from_store(dataset._root_meta)
    differences = schema.diff(existing)
    if differences:
        raise SchemaConflict(
            f"{dataset.url} already exists and disagrees with the schema it was "
            f"opened with:\n  " + "\n  ".join(differences)
            + "\nPass on_conflict='keep' to use the store's own values."
        )
    return dataset


async def aopen(source: Any, *, storage: StorageOptions | None = None) -> Dataset:
    """Open without ever entering zarr's blocking ``sync()`` bridge.

    For Pyodide, where a synchronous zarr call needs WebAssembly stack
    switching and deadlocks the JS event loop under concurrency.  Pair it
    with :meth:`Query.aread`.
    """
    from zarr_vectors.core.aio import open_store_async

    storage = storage or StorageOptions()
    # Forwarded, like ``open`` does.  Accepting ``storage`` and then not
    # using it meant a forced backend and any credentials were silently
    # dropped on exactly the path a browser host has to take.
    group = await open_store_async(
        source,
        backend=storage.resolve_backend(str(source)),
        storage_options=storage.resolve_options(str(source)),
    )
    return Dataset(group, storage=storage)


def require_format(dataset: Dataset, spec: str) -> None:
    """Raise unless ``dataset``'s on-disk format satisfies ``spec``.

    ``spec`` is a comma-separated list of ``>=``/``>``/``<=``/``<``/``==``
    clauses, e.g. ``">=0.9,<0.11"``.

    This exists because there is no backward-compatible reader: a store
    written before 0.9.0 does not raise a clear error, it raises a
    ``MetadataError`` from somewhere deep in the metadata parser.  One
    consumer carries a hundred-and-eighteen-line module to turn that into
    a sentence.
    """
    found = dataset.format_version
    if _satisfies(found, spec) is not None:
        raise FormatError(
            f"{dataset.url} is on-disk format "
            f"{'.'.join(map(str, found))}, which does not satisfy "
            f"{spec!r}. There is no backward-compatible reader: an "
            f"older store must be rewritten from source, and a newer "
            f"one needs a newer zarr-vectors."
        )


# Which ``_write`` kwarg carries which attribute scope.
_SCOPE_KWARGS: dict[str, str] = {
    "vertex_attributes": "vertex",
    "object_attributes": "object",
    "link_attributes": "link",
}


def _check_declared(schema: Schema, kwargs: Mapping[str, Any]) -> None:
    """Reject data that contradicts what the store says it holds.

    ``AttributeSpec.dtype`` and ``channels`` used to be inert -- a store
    could declare ``float32`` and be handed ``float64``, and nothing
    anywhere noticed.  A declaration that is never checked is decoration.

    Only *declared* attributes are checked; passing an undeclared one is
    how a store is extended, and is fine.
    """
    for kwarg, scope in _SCOPE_KWARGS.items():
        supplied = kwargs.get(kwarg) or {}
        for name, value in supplied.items():
            spec = schema.spec_for(name, scope)
            if spec is None:
                continue
            arr = np.asarray(
                value[0] if isinstance(value, list) and value else value
            )
            if arr.dtype != np.dtype(spec.dtype):
                raise SchemaConflict(
                    f"{scope} attribute {name!r} is declared "
                    f"{spec.dtype!r} but was given {arr.dtype!r}. Pass the "
                    f"declared dtype, or change the declaration."
                )
            channels = int(arr.shape[-1]) if arr.ndim > 1 else 1
            if channels != int(spec.channels):
                raise SchemaConflict(
                    f"{scope} attribute {name!r} is declared with "
                    f"{spec.channels} channel(s) but was given {channels}."
                )


def _stamp_declared(
    dataset: Dataset, schema: Schema, kwargs: Mapping[str, Any],
) -> None:
    """Record ``unit`` / ``description`` on the arrays just written.

    The writers know the dtype and the channel names -- they have the real
    array -- so only what the *declaration* adds is stamped here, and only
    for attributes that were actually written.  Merged onto the array's
    own metadata block, which is where a reader already looks, so this
    needs no format change and no reader is obliged to care.

    Best-effort by design: failing to annotate an array that was written
    correctly must not turn a successful write into an error.
    """
    families = {
        "vertex": "vertex_attributes",
        "object": "object_attributes",
        "link": "link_attributes",
    }
    for kwarg, scope in _SCOPE_KWARGS.items():
        supplied = kwargs.get(kwarg) or {}
        for name in supplied:
            spec = schema.spec_for(name, scope)
            if spec is None:
                continue
            extra = spec.array_metadata()
            if not extra:
                continue
            try:
                level = dataset.level(0).store
                path = f"{families[scope]}/{name}"
                if level.standalone_array_exists(path) or level.array_exists(path):
                    level.write_array_meta(path, extra)
            except Exception:  # noqa: BLE001 - annotation, never fatal
                continue


def _n_rows(value: Any, what: str) -> int:
    arr = np.asarray(value)
    if arr.ndim == 0:
        raise ArrayError(f"{what} must be an array with one row per item, not a scalar.")
    return int(arr.shape[0])


def _check_rows(what: str, value: Any, expected: int, of: str) -> None:
    """Raise unless ``value`` has exactly ``expected`` rows."""
    if value is None:
        return
    got = _n_rows(value, what)
    if got != expected:
        raise ArrayError(
            f"{what} has {got} rows but there are {expected} {of}; it needs "
            f"exactly one row per item."
        )


def _check_columns(
    what: str, columns: Mapping[str, Any] | None, expected: int, of: str,
) -> None:
    for name, value in (columns or {}).items():
        _check_rows(f"{what}[{name!r}]", value, expected, of)


def _check_groups(groups: Mapping[Any, Any] | None) -> None:
    """Raise unless every group id is an integer."""
    import numbers

    for key in (groups or {}):
        if isinstance(key, bool) or not isinstance(key, numbers.Integral):
            raise TypeError(
                f"groups keys are integer group ids, got {key!r} "
                f"({type(key).__name__}). Key groups= by integer id; give "
                f"them names afterwards with Dataset.groups.name_rows()."
            )


def _inherit_grid(layout: Layout, stored: Layout) -> Layout:
    """``layout`` with every grid field it leaves on "auto" taken from the
    store, so a caller passing ``Layout(compression=...)`` alone is not
    read as asking for a one-cell grid."""
    from dataclasses import replace

    changes: dict[str, Any] = {}
    if layout.cell_size is None and layout.cells == "auto":
        changes["cell_size"] = stored.cell_size
    if layout.subcells == "auto":
        changes["subcells"] = stored.subcells
    if layout.shard_cells == "auto":
        changes["shard_cells"] = stored.shard_cells
    return replace(layout, **changes) if changes else layout


def _check_layout_matches_store(
    url: str, schema: Schema, resolved: Any,
) -> None:
    """Refuse a ``layout=`` whose grid differs from the store's: the root
    declares one grid, and chunk keys on another are unreadable."""
    stored = schema.layout.resolve(schema)
    problems = []
    for name, mine, theirs in (
        ("cell size", resolved.chunk_shape, stored.chunk_shape),
        ("subcell size", resolved.bin_shape, stored.bin_shape),
    ):
        if not np.allclose(
            np.asarray(mine, dtype=np.float64),
            np.asarray(theirs, dtype=np.float64),
            rtol=1e-9, atol=0.0,
        ):
            problems.append(f"{name}: {list(mine)} != store's {list(theirs)}")
    if problems:
        raise SchemaConflict(
            f"layout= asks for a grid {url} was not created with:\n  "
            + "\n  ".join(problems)
            + "\nA store has one grid, fixed when it is created. Omit "
            "layout= (or leave its grid fields on 'auto') to write on the "
            "store's grid, or create a new store with the layout you want."
        )


def _kind_of_url(url: str) -> str:
    from zarr_vectors.core.backends import detect_scheme

    try:
        return "local" if detect_scheme(url) in ("", "file") else "object"
    except Exception:
        return "local"

