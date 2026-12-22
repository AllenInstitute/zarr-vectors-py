"""Declaring what the data *is*, and — separately — how it is stored.

Today a caller who wants a point cloud must also decide a chunk shape, a
bin shape, a shard shape, a compressor and a backend, in the same call,
with no defaults that work.  Four of those five are storage decisions
that depend on the store's size and location, not on the data; the fifth
is not a decision at all, since the backend is derivable from the URL.

So they are split.  :class:`Schema` says what the data is and carries no
storage term.  :class:`Layout` says how to store it, every field has a
working ``"auto"``, and it is the single place the four physical
parameters are computed.  A caller who never touches ``Layout`` gets a
sensible store; a caller with an externally fixed grid sets one field.

The precedence rule for :class:`StorageOptions` mirrors
:func:`zarr_vectors.core.backends.resolve_backend_name` — explicit
argument, then ``$ZARR_VECTORS_BACKEND``, then scheme detection.  Keeping
the environment variable as the second step is what lets ``backend=``
disappear from every public signature without any capability being lost.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from zarr_vectors.constants import (
    GEOM_GRAPH,
    GEOM_MESH,
    GEOM_POINT_CLOUD,
    GEOM_SKELETON,
    VALID_GEOMETRY_TYPES,
)
from zarr_vectors.exceptions import MetadataError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.core.metadata import LevelMetadata, RootMetadata

__all__ = [
    "AttributeSpec",
    "Axis",
    "Layout",
    "ResolvedLayout",
    "Schema",
    "SchemaConflict",
    "SizeHints",
    "StorageOptions",
]

# One storage object per chunk cell is fine locally, where an open() is
# cheap; against an object store each one is a request, so cells get
# packed into shards until a shard is worth a round-trip.  16 MiB is the
# usual sweet spot for S3/GCS throughput.
_DEFAULT_TARGET_OBJECT_BYTES = 16 << 20

# Bins are the spatial-query unit inside a chunk. Four per axis means a
# bbox read touches ~1/64th of a 3-D chunk instead of all of it, at the
# cost of a slightly larger fragment index.
_DEFAULT_SUBCELLS = 4

# With no size hint there is nothing to divide by, so one cell per axis
# is the only honest answer: a single chunk holding everything.  Given a
# hint, ``_cells_for`` picks a real count instead -- see there.
_DEFAULT_CELLS = 1

# What one cell should hold, when a hint lets us aim.  Matches
# ``Grid.capacity``'s target, so a layout this module chooses is a layout
# that object reports as fitting.
_TARGET_CELL_BYTES = 64 << 20

# A sharding_indexed shard stores a 16-byte index entry for every cell it
# covers, in every array, and a linked geometry has up to 27 link arrays.
# Automatic layouts keep those shards small; zarr-octree shards need no cap.
_LINKED_KINDS = frozenset({GEOM_MESH, GEOM_GRAPH, GEOM_SKELETON})
_MAX_LINKED_SHARD_CELLS = 8


class SchemaConflict(MetadataError):
    """An existing store disagrees with the schema it was opened with.

    Raised rather than ignored.  ``_create_or_open_store`` currently
    *silently* drops ``bounds`` / ``chunk_shape`` / ``axes`` when the path
    already exists, which is how ``write_polylines(path, chunk_shape=X)``
    can produce a store whose declared grid contradicts its own chunk
    keys — and then a later bbox read looks for coordinates that were
    never written and returns nothing, with no error anywhere.
    """


@dataclass(frozen=True, slots=True)
class Axis:
    """One spatial axis: what it is called and what it is measured in."""

    name: str
    unit: str | None = None
    type: str = "space"

    def to_ngff(self) -> dict[str, str]:
        out = {"name": self.name, "type": self.type}
        if self.unit:
            out["unit"] = self.unit
        return out


@dataclass(frozen=True, slots=True)
class AttributeSpec:
    """One attribute's declared type.

    ``channels`` is the trailing width: 1 for a scalar per vertex, 3 for
    an RGB colour, and so on.

    Declaring one is load-bearing.  ``dtype`` and ``channels`` are checked
    against the array a writer is actually handed, so a store cannot
    quietly disagree with what it says it holds; ``unit`` and
    ``description`` are written onto the attribute array itself, so the
    store can say what its ``intensity`` is measured in; and the whole
    declaration is recorded on the root, so :meth:`Schema.from_store`
    reads it back and :func:`~zarr_vectors.api.dataset.open_or_create`
    can tell you a store is missing something you declared.
    """

    dtype: str = "float32"
    channels: int = 1
    categorical: bool = False
    unit: str | None = None
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form.  Defaults are omitted, so the common
        declaration costs one key."""
        out: dict[str, Any] = {"dtype": self.dtype}
        if self.channels != 1:
            out["channels"] = int(self.channels)
        if self.categorical:
            out["categorical"] = True
        if self.unit:
            out["unit"] = self.unit
        if self.description:
            out["description"] = self.description
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AttributeSpec:
        return cls(
            dtype=str(d.get("dtype", "float32")),
            channels=int(d.get("channels", 1) or 1),
            categorical=bool(d.get("categorical", False)),
            unit=d.get("unit"),
            description=d.get("description"),
        )

    def array_metadata(self) -> dict[str, Any]:
        """The fields that belong on the attribute array itself.

        ``dtype`` and ``channel_names`` are the writer's to stamp -- it
        knows the real array -- so this carries only what the declaration
        adds.  Empty when nothing was declared beyond the type, which is
        why a caller can check it before paying for a write.
        """
        out: dict[str, Any] = {}
        if self.unit:
            out["unit"] = self.unit
        if self.description:
            out["description"] = self.description
        if self.categorical:
            out["declared_categorical"] = True
        return out


@dataclass(frozen=True, slots=True)
class SizeHints:
    """Roughly how much data is coming.

    Only used to pick a layout.  Wrong hints cost performance, never
    correctness, so a caller who does not know should leave them unset
    rather than guess.
    """

    n_vertices: int | None = None
    n_objects: int | None = None
    vertices_per_object: float | None = None


@dataclass(frozen=True, slots=True)
class ResolvedLayout:
    """The physical parameters, computed.

    This is the only object in the package that carries all four of
    ``chunk_shape`` / ``bin_shape`` / ``shard_shape`` / ``compressor``,
    and it is internal: the public surface never names them.
    """

    chunk_shape: tuple[float, ...]
    bin_shape: tuple[float, ...]
    shard_shape: int | tuple[int, ...] | None
    compressor: Any
    bounds: tuple[list[float], list[float]]
    octree: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Layout:
    """How the data is physically stored.  Every field has a working
    ``"auto"``.

    ``cells`` is the data-shaped spelling — "cut the volume into about
    this many pieces per axis" — and is what most callers should use.
    ``cell_size`` is the escape hatch for a grid fixed from outside, such
    as a pipeline whose chunks must line up with an image volume's.

    What the defaults actually do:

    ``cells="auto"``
        Derived from :attr:`Schema.expected` (or, for a store made by
        :func:`~zarr_vectors.api.dataset.create` without one, from the data
        of the first ``add_*``) — enough cells that each one
        holds roughly 64 MB, the figure
        :meth:`zarr_vectors.api.grid.Grid.capacity` judges against.  With
        no hint it is **one cell per axis**: a single chunk holding
        everything.  That is the honest answer when nothing is known, not
        a good default — say ``cells=`` or fill in ``expected`` for
        anything you intend to query spatially.
    ``subcells="auto"``
        Four per axis, so a bbox read touches about 1/64th of a 3-D chunk.
    ``pack="auto"``
        On for object stores, off for local ones.
    ``shard_cells="auto"``
        Derived from ``pack``; for meshes, graphs and skeletons at most 8
        cells per axis unless ``octree`` is set.  Set it to take the decision directly —
        an explicit value wins over ``pack``, and ``None`` forces one
        object per cell.  :meth:`Schema.from_store` fills it in from what
        a store declared, so re-resolving a layout against an existing
        store does not silently contradict it: "auto" would consult
        ``store_kind`` and answer *unsharded* for every local store,
        including one deliberately built sharded.
    ``compression="auto"``
        ``zstd``, or ``$ZARR_VECTORS_COMPRESSION`` when set.  It used to
        resolve to *no* compression, which is not what the word means.
    ``octree=False``
        ``True`` (or the codec's configuration, e.g. ``{"target":
        100_000}``) marks the store octree: its shards are written with
        zarr-octree's ``zarr_octree_sharding`` codec instead of
        ``sharding_indexed``.  It shards the store (``shard_cells="auto"``
        then packs whatever the store kind), and needs the zarr-octree
        package.  :func:`zarr_vectors.sharding.set_octree` converts an
        existing store either way.
    """

    cells: int | Sequence[int] | Literal["auto"] = "auto"
    cell_size: Sequence[float] | None = None
    subcells: int | Literal["auto"] = "auto"
    pack: bool | Literal["auto"] = "auto"
    shard_cells: int | Sequence[int] | None | Literal["auto"] = "auto"
    compression: str | None | Literal["auto"] = "auto"
    target_object_bytes: int = _DEFAULT_TARGET_OBJECT_BYTES
    octree: bool | Mapping[str, Any] = False

    def resolve(self, schema: Schema, *, store_kind: str = "local") -> ResolvedLayout:
        """Turn this into the four physical parameters.

        ``store_kind`` decides packing: one object per cell is cheap on a
        local filesystem and expensive on an object store, so ``pack``
        defaults on for the latter and off for the former.
        """
        if schema.bounds is None:
            raise MetadataError(
                "Layout.resolve needs Schema.bounds: the cell size is a "
                "fraction of the extent, so there is nothing to divide."
            )
        lo, hi = ([float(v) for v in schema.bounds[0]], [float(v) for v in schema.bounds[1]])
        ndim = len(lo)
        extent = [h - low for low, h in zip(lo, hi)]

        chunk_shape = self._chunk_shape(extent, ndim, schema)
        bin_shape = self._bin_shape(chunk_shape)
        # ``{}`` (the codec's defaults) asks for the octree too: not a truth test.
        wants_octree = self.octree is not False and self.octree is not None
        if self.shard_cells != "auto":
            # Said outright: neither ``pack`` nor ``store_kind`` gets a vote.
            from zarr_vectors.core.metadata import normalise_shard_shape

            shard_shape = normalise_shard_shape(self.shard_cells, ndim)
        else:
            pack = (
                store_kind != "local" if self.pack == "auto"
                else bool(self.pack)
            ) or wants_octree
            shard_shape = (
                self._shard_shape(extent, chunk_shape, schema) if pack
                else None
            )
            if shard_shape is not None and not wants_octree and schema.kind in _LINKED_KINDS:
                sides = (
                    (shard_shape,) * len(chunk_shape)
                    if isinstance(shard_shape, int) else shard_shape
                )
                shard_shape = tuple(min(s, _MAX_LINKED_SHARD_CELLS) for s in sides)
        compressor = self.compression
        if self.compression == "auto":
            # "auto" resolved to *no* compression unless an environment
            # variable said otherwise, which is not what the word means.
            compressor = os.environ.get("ZARR_VECTORS_COMPRESSION") or "zstd"
        octree = None
        if wants_octree:
            if shard_shape is None:
                raise MetadataError(
                    "Layout(octree=...) needs a sharded store: the octree "
                    "groups the cells of a shard, so shard_cells cannot be None."
                )
            octree = {} if self.octree is True else dict(self.octree)
        return ResolvedLayout(
            chunk_shape=chunk_shape,
            bin_shape=bin_shape,
            shard_shape=shard_shape,
            compressor=compressor,
            bounds=(lo, hi),
            octree=octree,
        )

    def _chunk_shape(
        self, extent: list[float], ndim: int, schema: Schema,
    ) -> tuple[float, ...]:
        if self.cell_size is not None:
            size = tuple(float(v) for v in self.cell_size)
            if len(size) != ndim:
                raise MetadataError(
                    f"Layout.cell_size has {len(size)} axes but the bounds have {ndim}."
                )
            return size
        cells = self._cells_for(schema, ndim) if self.cells == "auto" else self.cells
        counts = (
            [int(cells)] * ndim if isinstance(cells, int)
            else [int(c) for c in cells]
        )
        if len(counts) != ndim:
            raise MetadataError(
                f"Layout.cells has {len(counts)} axes but the bounds have {ndim}."
            )
        return tuple(
            (e / c if c > 0 else e) or 1.0 for e, c in zip(extent, counts)
        )

    def _cells_for(self, schema: Schema, ndim: int) -> int:
        """Cells per axis for ``cells="auto"``.

        ``Schema.expected.n_vertices`` is the caller's own estimate of how
        much data is coming, and it already sizes the shards; using it
        here too means an untouched ``Layout`` produces a grid rather than
        a single chunk holding the entire volume.  The target is
        :data:`_TARGET_CELL_BYTES` per cell, which is the figure
        :meth:`zarr_vectors.api.grid.Grid.capacity` judges against -- so
        an automatic layout is one that object reports as fitting.

        Falls back to one cell per axis with no hint.  That really is the
        only honest answer then: there is nothing to divide by, and
        guessing a grid for data of unknown size trades a known cost for
        an unknown one.  A caller who does not know should say
        ``cells=``; one who does should fill in ``expected``.
        """
        hint = schema.expected.n_vertices if schema.expected else None
        if not hint or hint <= 0:
            return _DEFAULT_CELLS
        # bytes ≈ n_vertices * ndim * 4 (float32 positions), so the cell
        # count that lands on the target is total_bytes / target.
        total_bytes = float(hint) * max(1, ndim) * 4.0
        target_cells = max(1.0, total_bytes / _TARGET_CELL_BYTES)
        per_axis = int(math.ceil(target_cells ** (1.0 / max(1, ndim))))
        return max(_DEFAULT_CELLS, per_axis)

    def _bin_shape(self, chunk_shape: tuple[float, ...]) -> tuple[float, ...]:
        # bin_shape must divide chunk_shape exactly, so this divides
        # rather than picking an absolute size a caller might get wrong.
        n = _DEFAULT_SUBCELLS if self.subcells == "auto" else int(self.subcells)
        n = max(1, n)
        return tuple(c / n for c in chunk_shape)

    def _shard_shape(
        self, extent: list[float], chunk_shape: tuple[float, ...], schema: Schema,
    ) -> int | tuple[int, ...] | None:
        grid = [max(1, math.ceil(e / c)) for e, c in zip(extent, chunk_shape)]
        hint = schema.expected.n_vertices if schema.expected else None
        if hint is None:
            # No idea how dense it is; pack the whole grid into one shard
            # per axis-run of 4, which is a safe middle.
            return tuple(min(g, 4) for g in grid)
        total_cells = max(1, math.prod(grid))
        bytes_per_cell = (hint / total_cells) * schema.ndim * 4
        if bytes_per_cell <= 0:
            return tuple(min(g, 4) for g in grid)
        per_shard = max(1, int(self.target_object_bytes // max(1.0, bytes_per_cell)))
        side = max(1, int(round(per_shard ** (1.0 / max(1, schema.ndim)))))
        return tuple(min(g, side) for g in grid)


@dataclass(frozen=True, slots=True)
class StorageOptions:
    """Where the bytes live, and how to reach them.

    Separate from :class:`Schema` because it is not a property of the
    data: the same dataset can be moved between a local disk and a bucket
    without its schema changing at all.
    """

    backend: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    branch: str | None = None
    """The icechunk branch to open (default ``"main"``); any other backend
    raises."""

    def resolve_backend(self, url: str) -> str | None:
        """Explicit, then ``$ZARR_VECTORS_BACKEND``, then scheme detection.

        Returns ``None`` when nothing is forced, which is the signal to
        let :func:`zarr_vectors.core.store.open_store` auto-detect.
        """
        if self.backend:
            return self.backend
        return os.environ.get("ZARR_VECTORS_BACKEND") or None

    def resolve_options(self, url: str) -> dict[str, Any] | None:
        """:attr:`options` plus :attr:`branch` for opening ``url``, or None."""
        opts = dict(self.options)
        if self.branch is not None:
            backend = self.resolve_backend(url)
            if backend != "icechunk":
                raise ValueError(
                    f"StorageOptions.branch={self.branch!r} needs the "
                    f"icechunk backend (the only one with branches), but "
                    f"{url!r} resolves to {backend or 'auto-detected'!r}. "
                    f"Pass backend='icechunk', or drop branch=."
                )
            if "branch" in opts and opts["branch"] != self.branch:
                raise ValueError(
                    f"StorageOptions.branch={self.branch!r} contradicts "
                    f"options['branch']={opts['branch']!r}."
                )
            opts["branch"] = self.branch
        return opts or None


@dataclass(frozen=True, slots=True)
class Schema:
    """What the data is.  No storage term appears here.

    The three attribute maps are declarations, and they are recorded:
    :meth:`to_root_block` writes them onto the store and
    :meth:`from_store` reads them back, so a schema round-trips and
    :func:`~zarr_vectors.api.dataset.open_or_create` can report a store
    that is missing one.

    (A ``profile`` field used to sit here, standing in for the three
    convention strings.  Nothing read it, and the type writers fill those
    in from the geometry anyway, so it named a concept that did not
    exist.  It was removed rather than left looking like a promise.)
    """

    ndim: int = 3
    bounds: tuple[Sequence[float], Sequence[float]] | None = None
    axes: tuple[Axis, ...] | None = None
    kind: str = GEOM_POINT_CLOUD
    position_dtype: str = "float32"
    vertex_attributes: Mapping[str, AttributeSpec] = field(default_factory=dict)
    object_attributes: Mapping[str, AttributeSpec] = field(default_factory=dict)
    link_attributes: Mapping[str, AttributeSpec] = field(default_factory=dict)
    expected: SizeHints | None = None
    layout: Layout = field(default_factory=Layout)

    def __post_init__(self) -> None:
        if self.kind and self.kind not in VALID_GEOMETRY_TYPES:
            raise MetadataError(
                f"Schema.kind={self.kind!r} is not a geometry type; expected "
                f"one of {sorted(VALID_GEOMETRY_TYPES)}."
            )
        if self.bounds is not None:
            lo, hi = self.bounds
            if len(lo) != len(hi):
                raise MetadataError(
                    f"bounds corners disagree: {len(lo)} vs {len(hi)} axes."
                )
            if len(lo) != self.ndim:
                object.__setattr__(self, "ndim", len(lo))
        if self.axes is not None and len(self.axes) != self.ndim:
            raise MetadataError(
                f"{len(self.axes)} axes declared but ndim is {self.ndim}."
            )

    def with_bounds(
        self, lo: Sequence[float], hi: Sequence[float],
    ) -> Schema:
        return replace(self, bounds=(tuple(lo), tuple(hi)))

    def to_root_block(self) -> dict[str, dict[str, Any]]:
        """The declaration, in the shape the root attrs record it.

        Scopes with nothing declared are omitted entirely, so a schema
        that declares no attributes writes no key.
        """
        scopes = {
            "vertex": self.vertex_attributes,
            "object": self.object_attributes,
            "link": self.link_attributes,
        }
        return {
            scope: {n: spec.to_dict() for n, spec in named.items()}
            for scope, named in scopes.items() if named
        }

    def spec_for(self, name: str, scope: str = "vertex") -> AttributeSpec | None:
        """The declaration for one attribute, or ``None`` if undeclared."""
        return {
            "vertex": self.vertex_attributes,
            "object": self.object_attributes,
            "link": self.link_attributes,
        }[scope].get(name)

    @classmethod
    def from_store(
        cls, root_meta: RootMetadata, level_meta: LevelMetadata | None = None,
    ) -> Schema:
        """Reconstruct what a store on disk declares itself to be.

        The inverse of using a Schema to create one, so
        ``open_or_create`` can compare intent against reality rather than
        silently ignoring the caller's.  Physical fields come back inside
        :class:`Layout` as explicit overrides — a store already has a
        grid, and re-deriving one would be a different grid.
        """
        from zarr_vectors.core.metadata import RootMetadata  # noqa: F401

        bounds = getattr(root_meta, "bounds", None)
        chunk_shape = getattr(root_meta, "chunk_shape", None)
        base_bin = getattr(root_meta, "base_bin_shape", None)
        subcells: int | Literal["auto"] = "auto"
        if chunk_shape and base_bin:
            ratios = {
                int(round(c / b)) for c, b in zip(chunk_shape, base_bin) if b
            }
            if len(ratios) == 1:
                subcells = ratios.pop()
        kinds = list(getattr(root_meta, "geometry_types", None) or [])
        declared = getattr(root_meta, "attribute_specs", None) or {}

        def _scope(name: str) -> dict[str, AttributeSpec]:
            return {
                n: AttributeSpec.from_dict(spec)
                for n, spec in (declared.get(name) or {}).items()
            }

        return cls(
            # sid_ndim, not spatial_index_dims: the latter is the axes list.
            ndim=int(getattr(root_meta, "sid_ndim", 3) or 3),
            bounds=(tuple(bounds[0]), tuple(bounds[1])) if bounds else None,
            kind=kinds[0] if kinds else GEOM_POINT_CLOUD,
            vertex_attributes=_scope("vertex"),
            object_attributes=_scope("object"),
            link_attributes=_scope("link"),
            layout=Layout(
                cell_size=tuple(chunk_shape) if chunk_shape else None,
                subcells=subcells,
                # What the store SAYS it is, not what "auto" would guess
                # about it. Re-resolving with "auto" consults store_kind
                # and answers unsharded for every local store, so a write
                # back into a store deliberately built sharded arrived
                # asking to unshard it.
                shard_cells=(
                    root_meta.shard_shape
                    if getattr(root_meta, "shard_shape", None) is not None
                    else "auto"
                ),
                octree=(
                    dict(root_meta.octree_sharding)
                    if getattr(root_meta, "octree_sharding", None) is not None
                    else False
                ),
            ),
        )

    def diff(self, other: Schema) -> list[str]:
        """Fields on which ``self`` and ``other`` disagree.

        Only the fields a store actually pins are compared: declaring an
        attribute the store does not yet have is a legitimate way to
        extend it, not a conflict.
        """
        out: list[str] = []
        if self.ndim != other.ndim:
            out.append(f"ndim: {self.ndim} != {other.ndim}")
        # ``kind`` pins how a store is decoded, so opening a point cloud
        # with a mesh schema is a conflict, not a detail.  Only compared
        # when the store declares one: a freshly warmed store has none.
        if self.kind and other.kind and self.kind != other.kind:
            out.append(f"kind: {self.kind} != {other.kind}")
        if self.bounds and other.bounds:
            for i, (a, b) in enumerate(zip(self.bounds, other.bounds)):
                if [float(v) for v in a] != [float(v) for v in b]:
                    corner = "min" if i == 0 else "max"
                    out.append(f"bounds {corner}: {list(a)} != {list(b)}")
        mine, theirs = self.layout.cell_size, other.layout.cell_size
        if mine is not None and theirs is not None:
            if [float(v) for v in mine] != [float(v) for v in theirs]:
                out.append(f"cell size: {list(mine)} != {list(theirs)}")
        # Declared attributes.  Only what BOTH sides mention is compared,
        # and only where they disagree: declaring an attribute the store
        # does not yet carry is how you extend one, not a conflict.  An
        # undeclared store (nothing recorded, or written before 0.9.1)
        # reports nothing here rather than every name as missing.
        for scope in ("vertex", "object", "link"):
            ours = getattr(self, f"{scope}_attributes") or {}
            yours = getattr(other, f"{scope}_attributes") or {}
            if not yours:
                continue
            for name in sorted(set(ours) & set(yours)):
                a, b = ours[name], yours[name]
                if a.to_dict() != b.to_dict():
                    out.append(
                        f"{scope} attribute {name!r}: "
                        f"{a.to_dict()} != {b.to_dict()}"
                    )
        return out
