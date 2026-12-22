"""One resolution level, addressed by what is in it.

A :class:`Level` is where reads actually happen.  It knows which legacy
reader serves this store's geometry, which of that reader's keyword
arguments exist, and how to repair the difference between what the
caller asked for and what the reader could express.

Nothing here mentions a chunk, a bin, a shard or a backend.  Where a
selection term has no equivalent in the reader — ``near`` has none, and
``attribute_names`` exists on exactly one of the five — the term is
applied afterwards in Python.  That costs reading more than was needed;
it never costs a wrong answer, and it is temporary: once the facade
drives its own reads, the same public behaviour is served by a plan that
asks for less.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from zarr_vectors import _query_nodes
from zarr_vectors.api.result import Attributes, ReadResult
from zarr_vectors.api.select import Query, Selection, _check_terms
from zarr_vectors.constants import (
    FRAGMENT_ATTRIBUTES,
    GEOM_GRAPH,
    GEOM_LINE,
    GEOM_MESH,
    GEOM_POINT_CLOUD,
    GEOM_POLYLINE,
    GEOM_SKELETON,
    GEOM_STREAMLINE,
    GROUP_ATTRIBUTES,
    LINK_ATTRIBUTES,
    OBJECT_ATTRIBUTES,
    VERTEX_ATTRIBUTES,
)
from zarr_vectors.exceptions import (
    MISSING_ERRORS,
    ArrayError,
    DamagedDataError,
    MetadataError,
    StoreError,
    ZVError,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.api.dataset import Dataset

__all__ = ["Level"]

# Which reader serves which geometry, which of its keyword arguments
# exist, and how its result dict maps into the uniform one.  The kwarg
# lists are not decoration: the five readers genuinely differ (only
# read_points takes attribute_names, only read_lines lacks chunks), and
# passing one a keyword it does not have is a TypeError at the call site.
#
# ``chunks`` was omitted from every entry even though four of the five
# readers accept it, so a ``cells=`` selection could only ever be applied
# after assembly -- which silently changed how a partly-kept object was
# counted.  See ``Selection.cells_split``.
_READERS: dict[str, tuple[str, str, tuple[str, ...], str]] = {
    GEOM_POINT_CLOUD: (
        "zarr_vectors.types.points", "read_points",
        ("bbox", "object_ids", "group_ids", "chunks", "attribute_names",
         "attribute_filter"),
        "from_points",
    ),
    GEOM_LINE: (
        "zarr_vectors.types.lines", "read_lines",
        ("bbox", "object_ids", "attribute_names", "attribute_filter"),
        "from_lines",
    ),
    GEOM_POLYLINE: (
        "zarr_vectors.types.polylines", "read_polylines",
        ("bbox", "object_ids", "group_ids", "chunks", "attribute_names",
         "attribute_filter"),
        "from_polylines",
    ),
    GEOM_STREAMLINE: (
        "zarr_vectors.types.polylines", "read_polylines",
        ("bbox", "object_ids", "group_ids", "chunks", "attribute_names",
         "attribute_filter"),
        "from_polylines",
    ),
    # Meshes, graphs and skeletons take no ``group_ids``, and
    # ``to_reader_kwargs`` silently discards a term the reader cannot
    # express, so the read would come back unscoped with the caller
    # believing they had scoped it.  ``_check_supported`` below refuses
    # it with a message about what the CALLER typed.
    GEOM_MESH: (
        "zarr_vectors.types.meshes", "read_mesh",
        ("bbox", "object_ids", "chunks", "attribute_names", "attribute_filter"),
        "from_mesh",
    ),
    GEOM_GRAPH: (
        "zarr_vectors.types.graphs", "read_graph",
        ("bbox", "object_ids", "chunks", "attribute_names", "edge_attribute_names",
         "attribute_filter"),
        "from_graph",
    ),
    GEOM_SKELETON: (
        "zarr_vectors.types.graphs", "read_graph",
        ("bbox", "object_ids", "chunks", "attribute_names", "edge_attribute_names",
         "attribute_filter"),
        "from_graph",
    ),
}

# Attribute families, by the group each lives under in a level.
#
# Spelled with the constants, not with string literals.  ``"group"``
# pointed at ``groupings_attributes``, which is not a path this format has
# -- the family is ``group_attributes``, which is what
# ``write_groupings_attributes`` creates and what the README promises
# ``attribute_names("group")`` will find.  It silently answered ``()`` for
# every store, and a literal is exactly the kind of thing that drifts
# without anything noticing.
_ATTR_GROUPS: dict[str, str] = {
    "vertex": VERTEX_ATTRIBUTES,
    "fragment": FRAGMENT_ATTRIBUTES,
    "object": OBJECT_ATTRIBUTES,
    "group": GROUP_ATTRIBUTES,
    "link": LINK_ATTRIBUTES,
}


def _or_true(get: Any) -> bool:
    """``get()``, or True when the level cannot say what it is."""
    try:
        return bool(get())
    except (ZVError, KeyError):
        return True


def _narrows(selection: Selection) -> bool:
    """Does ``selection`` cut the result down to less than the whole level?

    Every field of a :class:`~zarr_vectors.api.select.Selection` narrows
    except ``level`` (which chooses one) and the presentation flags, so
    this is the full set that makes a level-ordered column unalignable.
    No I/O: the Selection is a value.
    """
    return any((
        selection.bbox is not None,
        selection.near is not None,
        selection.objects is not None,
        selection.groups is not None,
        selection.where is not None,
        selection.cells is not None,
    ))


def _rows_in(
    rows: npt.NDArray[np.int64], wanted: set[tuple[int, ...]],
) -> npt.NDArray[np.bool_]:
    """Which of ``rows`` appear in ``wanted``, without a Python loop.

    A cell post-filter asks this once per vertex, and asking it with
    ``tuple(row) in wanted`` builds a Python tuple per vertex: 4.4s and
    358 MB to keep one sixty-fourth of five million points.  Viewing each
    row as a single structured scalar turns it into one ``np.isin``.
    """
    if not wanted:
        return np.zeros(len(rows), dtype=bool)
    width = rows.shape[1]
    dt = np.dtype([(f"f{i}", np.int64) for i in range(width)])
    want = np.asarray(sorted(wanted), dtype=np.int64)
    if want.ndim != 2 or want.shape[1] != width:
        # A ref of a different arity cannot match any row, and reshaping
        # it to force a comparison would invent an answer.
        return np.zeros(len(rows), dtype=bool)
    return np.isin(
        np.ascontiguousarray(rows).view(dt).ravel(),
        np.ascontiguousarray(want).view(dt).ravel(),
    )


class Level:
    """One resolution level of a :class:`~zarr_vectors.api.dataset.Dataset`."""

    __slots__ = ("_dataset", "_index", "_meta", "_attr_names", "_held")

    def __init__(self, dataset: Dataset, index: int) -> None:
        self._dataset = dataset
        self._index = int(index)
        self._meta: Any = None
        # Per-family attribute names, listed once.  Lives and dies with
        # this handle exactly as ``_meta`` does: the Dataset drops its
        # Levels on every write it performs.
        self._attr_names: dict[str, tuple[str, ...]] = {}
        # The level group while a query holds it (:meth:`_held_store`).
        self._held: Any = None

    # ---------------- identity ----------------

    @property
    def index(self) -> int:
        return self._index

    @property
    def dataset(self) -> Dataset:
        return self._dataset

    @property
    def kind(self) -> str:
        return self._dataset.kind_of(self._index)

    @property
    def vertex_count(self) -> int:
        """Vertices at this level, from metadata — no data is read."""
        return int(getattr(self._metadata(), "vertex_count", 0) or 0)

    @property
    def scale(self) -> tuple[float, ...]:
        """Physical size of one grid cell at this level.

        The honest data-shaped reading of what the storage layer calls a
        chunk shape: it is a length in the same units as the coordinates,
        and it is what a caller needs to write a compatible store or to
        choose a level for a viewport.
        """
        meta = self._metadata()
        shape = getattr(meta, "chunk_shape", None) or self._dataset._root_meta.chunk_shape
        return tuple(float(v) for v in (shape or ()))

    @property
    def resolution(self) -> tuple[float, ...]:
        """Physical size of one spatial-query cell — the finest region a
        bbox read can isolate without over-reading.

        Assembled rather than read from one place, because it is not
        stored in one place: a level carries its own ``bin_shape`` only
        once it has been coarsened, while level 0 leaves it implicit in
        the root's ``base_bin_shape``.  A caller should not have to know
        which of the two a given store happens to have.
        """
        meta = self._metadata()
        own = getattr(meta, "bin_shape", None)
        if own:
            return tuple(float(v) for v in own)
        base = getattr(self._dataset._root_meta, "base_bin_shape", None)
        if not base:
            return self.scale
        ratio = getattr(meta, "bin_ratio", None) or (1,) * len(base)
        return tuple(float(b) * float(r) for b, r in zip(base, ratio))

    def _metadata(self) -> Any:
        if self._meta is None:
            from zarr_vectors.core.store import read_level_metadata

            self._meta = read_level_metadata(self._dataset._group, self._index)
        return self._meta

    @property
    def objects(self) -> Any:
        """The objects at this level, addressed by id."""
        from zarr_vectors.api.objects import ObjectCatalog

        return ObjectCatalog(self)

    @property
    def groups(self) -> Any:
        """The object groups at this level, keyed by name."""
        from zarr_vectors.api.groups import GroupCatalog

        return GroupCatalog(self)

    @property
    def metadata(self) -> Any:
        """Namespaced application metadata stored beside this level.

        A sanctioned home for what consumers currently put directly in
        the level's ``attrs``, where it can collide with the format's own
        keys and where two writers clobber each other.
        """
        from zarr_vectors.core.user_metadata import Metadata

        return Metadata(self.store)

    @property
    def grid(self) -> Any:
        """This level's cell grid, in physical units.

        Exposed because two questions about it are genuinely a caller's
        business — "will my data fit this allocation" and "which cells is
        this region" — and answering them by hand means re-deriving the
        allocator, which one consumer does and documents as fragile.

        The grid is **spatial**.  On a level chunked by an attribute the
        arrays carry a leading bin axis as well, so ``grid.shape`` is the
        spatial tail of their shape and ``grid.cells`` counts spatial
        cells, not keys.  A cell from the grid selects that cell in every
        bin; :meth:`cells` lists the keys the level actually holds, bin
        included, and one of those selects one bin's cell.
        """
        from zarr_vectors.api.grid import Grid

        bounds = getattr(self._dataset._root_meta, "bounds", None)
        if not bounds or not self.scale:
            return Grid(shape=(), cell_shape=tuple(self.scale))
        return Grid.plan(bounds, cell_size=self.scale)

    # ---------------- introspection ----------------

    def attribute_names(self, kind: str = "vertex") -> tuple[str, ...]:
        """Names of the attributes of one family present at this level.

        Downstream reaches into ``group.zarr_group[...]`` and unions
        ``array_keys()`` with ``group_keys()`` in at least six places
        because there was no way to ask this.  There is now.

        Args:
            kind: ``"vertex"``, ``"fragment"``, ``"object"``, ``"group"``
                or ``"link"``.
        """
        if kind not in _ATTR_GROUPS:
            raise ValueError(
                f"unknown attribute family {kind!r}; expected one of "
                f"{sorted(_ATTR_GROUPS)}"
            )
        # Listed once per handle.  A listing reads every child's
        # ``zarr.json``, and a read asked for it twice -- to plan, then to
        # resolve ``attributes="all"`` -- so on a one-cell query the two
        # listings were a third of the whole read.
        cached = self._attr_names.get(kind)
        if cached is not None:
            return cached
        names = self._list_attribute_names(kind)
        self._attr_names[kind] = names
        return names

    def _list_attribute_names(self, kind: str) -> tuple[str, ...]:
        level_group = self.store
        try:
            family = level_group[_ATTR_GROUPS[kind]]
        except MISSING_ERRORS:
            return ()
        try:
            return tuple(sorted(family.children()))
        except MISSING_ERRORS:
            return ()

    # ---------------- selection ----------------

    @property
    def store(self) -> Any:
        """This LEVEL's :class:`~zarr_vectors.core.group.Group` handle.

        The same escape hatch :attr:`Dataset.store` offers, at the
        granularity every :mod:`zarr_vectors.building` function takes:
        those want a *level* group, so reaching them from an api ``Level``
        otherwise meant ``get_resolution_level(level._dataset._group,
        level.index)`` — two internal reaches to express "read through the
        api, patch through building".

        Deliberately the level group and not the root: the legacy readers
        take a root handle plus ``level=``, so a ``store`` that returned
        the root would look interchangeable with this one and hand every
        ``building`` writer a handle it reads as a level — allocating the
        array families at the store root.
        """
        held = self._held
        if held is not None:
            return held
        from zarr_vectors.core.store import get_resolution_level

        return get_resolution_level(self._dataset._group, self._index)

    @contextlib.contextmanager
    def _held_store(self) -> Iterator[None]:
        """Resolve :attr:`store` once and reuse it until the block ends;
        a read never creates or removes the level, so it cannot go stale."""
        if self._held is not None:
            yield
            return
        self._held = self.store
        try:
            yield
        finally:
            self._held = None

    @contextlib.contextmanager
    def _primed(self) -> Iterator[None]:
        """Resolve what a read of this level needs in one gather; a
        read-only dataset starts from, and keeps, what earlier reads did."""
        dataset = self._dataset
        root = dataset._group
        links = _or_true(lambda: self.kind in (GEOM_MESH, GEOM_GRAPH, GEOM_SKELETON))
        cache = dataset._cache if root._zarr.store.read_only else None
        with _query_nodes.primed(root, self._index, links=links, cache=cache):
            yield

    def select(self, **kw: Any) -> Query:
        """Build a query against this level.  Nothing is read yet."""
        kw.setdefault("level", self._index)
        _check_terms(kw, self._dataset.ndim)
        return Query(self, Selection(**kw))

    def read(self, **kw: Any) -> ReadResult:
        """Shorthand for ``select(**kw).read()``."""
        return self.select(**kw).read()

    async def aread(self, **kw: Any) -> ReadResult:
        """Shorthand for ``select(**kw).aread()``."""
        return await self.select(**kw).aread()

    # ---------------- execution ----------------

    def _reader(self) -> tuple[Any, tuple[str, ...], str]:
        kind = self.kind
        try:
            module_name, func_name, supports, adapter = _READERS[kind]
        except KeyError:
            raise ZVError(
                f"no reader for geometry type {kind!r}; this store declares "
                f"{self._dataset.kinds}"
            ) from None
        import importlib

        return getattr(importlib.import_module(module_name), func_name), supports, adapter

    def _check_supported(self, selection: Selection) -> None:
        """Refuse a selection term this geometry's reader cannot honour.

        ``read_mesh`` and ``read_graph`` have no ``group_ids=``; refusing
        is right -- silently handing back the whole level is the worst
        outcome -- and is said here in the caller's own terms rather
        than as a reader parameter they never passed.
        """
        self._check_attribute_names(selection)
        if selection.objects is None and selection.groups is None:
            return
        self._check_has_objects(selection)
        if selection.objects is not None:
            self._check_object_ids(selection)
        if selection.groups is None:
            return
        if self.kind not in (GEOM_MESH, GEOM_GRAPH, GEOM_SKELETON):
            return
        raise ZVError(
            f"select(groups=...) is not supported for {self.kind!r}: the "
            f"reader behind it cannot scope a read by group. Select the "
            f"group's objects with objects=, or use a geometry that "
            f"supports groups (point clouds, polylines)."
        )

    def _touched_object_ids(self, selection: Selection) -> npt.NDArray[Any]:
        """Distinct ids of the objects with a vertex in ``selection``.

        Cheapest route first: ids the read carries; all present objects
        if nothing narrows; a re-read with ``objects=`` for points and
        meshes; otherwise the manifests tested against the region.
        """
        from zarr_vectors.api.select import SelectionError

        empty = np.zeros((0,), dtype=np.int64)
        result = self._execute(selection)
        for source in (result.part_objects, result.object_ids):
            if source is not None and len(source):
                return np.unique(np.asarray(source))
        if result.vertex_count == 0:
            return empty
        target = self._target(selection)
        try:
            present = np.asarray(target.objects.ids(), dtype=np.int64)
        except (ArrayError, StoreError, MetadataError, KeyError):
            return empty
        if present.size == 0:
            return empty
        if not _narrows(selection) and selection.limit is None:
            return np.unique(present)
        if selection.limit is not None:
            raise SelectionError(
                f"object_ids() with limit= is not supported on a "
                f"{self.kind!r} level: its reader does not tag vertices "
                f"with their object, so which objects the first "
                f"{selection.limit} vertices belong to is not known. "
                f"Drop the limit, or read with objects=."
            )
        if self.kind in (GEOM_POINT_CLOUD, GEOM_MESH):
            from dataclasses import replace as _replace

            tagged = self._execute(
                _replace(selection, objects=[int(i) for i in present]),
            )
            ids = tagged.object_ids
            if ids is None or not len(ids):
                return empty
            return np.unique(np.asarray(ids))
        if selection.where is not None:
            raise SelectionError(
                f"object_ids() with where= is not supported on a "
                f"{self.kind!r} level: its reader does not tag vertices "
                f"with their object. Drop where=, or filter the result."
            )
        return self._object_ids_by_region(target, selection)

    def _object_ids_by_region(
        self, target: Level, selection: Selection,
    ) -> npt.NDArray[Any]:
        """Objects with a fragment vertex inside the selection's ``bbox`` /
        ``near`` / ``cells`` region, found through the manifests."""
        from zarr_vectors.core.arrays import (
            read_chunk_vertices,
            read_object_manifest_rows,
        )

        level_group = target.store
        ids, manifests = read_object_manifest_rows(level_group)
        ndim = self._dataset.ndim
        lo = hi = None
        if selection.bbox is not None:
            lo = np.asarray(selection.bbox[0], dtype=np.float64)
            hi = np.asarray(selection.bbox[1], dtype=np.float64)
        wanted_cells = None
        cell = None
        if selection.cells is not None:
            cell = np.asarray(target.grid.cell_shape, dtype=np.float64)
            wanted_cells = {
                tuple(int(c) for c in getattr(ref, "coords", ref))[-ndim:]
                for ref in selection.cells
            }

        def _keep(points: npt.NDArray[Any]) -> bool:
            if not len(points):
                return False
            p = np.asarray(points, dtype=np.float64).reshape(-1, ndim)
            mask = np.ones(len(p), dtype=bool)
            if lo is not None and hi is not None:
                mask &= np.all((p >= lo) & (p <= hi), axis=1)
            if selection.near is not None:
                centre, radius = selection.near
                off = p - np.asarray(centre, dtype=np.float64)
                mask &= (off ** 2).sum(axis=1) <= float(radius) ** 2
            if wanted_cells is not None and cell is not None:
                idx = np.floor(p / cell).astype(np.int64)
                mask &= _rows_in(idx, wanted_cells)
            return bool(mask.any())

        fragments: dict[tuple[int, ...], list[Any]] = {}
        hit: dict[tuple[tuple[int, ...], int], bool] = {}
        out: list[int] = []
        for oid, manifest in zip(ids.tolist(), manifests):
            for cc, fi in manifest:
                key = tuple(int(c) for c in cc)
                if key not in fragments:
                    try:
                        fragments[key] = read_chunk_vertices(
                            level_group, key, ndim=ndim,
                        )
                    except (ArrayError, StoreError, KeyError):
                        fragments[key] = []
                slot = (key, int(fi))
                if slot not in hit:
                    frags = fragments[key]
                    hit[slot] = int(fi) < len(frags) and _keep(frags[int(fi)])
                if hit[slot]:
                    out.append(int(oid))
                    break
        return np.unique(np.asarray(out, dtype=np.int64))

    def _check_attribute_names(self, selection: Selection) -> None:
        """Refuse an attribute the level does not hold."""
        from zarr_vectors.api.select import SelectionError

        asked = selection.attributes
        if asked == "all" or not asked:
            return
        target = self._target(selection)
        known = target.attribute_names("vertex")
        unknown = [n for n in ([asked] if isinstance(asked, str) else asked) if n not in known]
        if unknown:
            raise SelectionError(
                f"level {target.index} has no vertex attribute {unknown}; it has "
                f"{list(known) or 'none'}"
            )

    def _check_object_ids(self, selection: Selection) -> None:
        """Refuse an id that neither this level nor level 0 knows.

        An id a sparser level dropped is known at level 0 and reads empty.
        """
        from zarr_vectors.api.select import SelectionError
        from zarr_vectors.core.arrays import object_rows_for_ids

        ids = np.asarray([int(i) for i in (selection.objects or ())], dtype=np.int64)
        if not ids.size:
            return
        target = self._target(selection)
        unknown = np.setdiff1d(ids, object_rows_for_ids(target.store, ids)[0])
        if unknown.size and target.index != 0 and 0 in self._dataset.levels:
            base = self._dataset.level(0).store
            unknown = np.setdiff1d(unknown, object_rows_for_ids(base, unknown)[0])
        if unknown.size:
            raise SelectionError(
                f"level {target.index} has no object id {unknown[:10].tolist()}; "
                f"level.objects.ids() lists the ids"
            )

    def _check_has_objects(self, selection: Selection) -> None:
        """Refuse ``objects=`` / ``groups=`` on a level that has none."""
        from zarr_vectors.api.select import SelectionError
        from zarr_vectors.constants import GROUPS

        target = self._target(selection)
        if selection.objects is not None and len(target.objects) == 0:
            raise SelectionError(
                f"select(objects=...) on level {target.index}: this "
                f"{self.kind!r} level holds no object ids (it was written "
                f"without object_ids=), so there are no objects to select."
            )
        if selection.groups is not None:
            group = target.store
            try:
                present = group.array_exists(GROUPS) or group.standalone_array_exists(GROUPS)
            except DamagedDataError:
                raise
            except Exception:  # noqa: BLE001 - unknown: let the reader decide
                present = True
            if not present:
                raise SelectionError(
                    f"select(groups=...) on level {target.index}: this "
                    f"{self.kind!r} level holds no groups (it was written "
                    f"without groups=), so there are none to select."
                )

    def _reader_kwargs(self, selection: Selection, supports: Sequence[str]) -> dict[str, Any]:
        """Selection terms this reader can express, with ``"all"`` resolved.

        A reader given no ``attribute_names`` reads none or all depending on
        its geometry, so the list the selection asks for is always passed.
        """
        kwargs = selection.to_reader_kwargs(supports=supports)
        # A Selection built directly (rather than through Level.select)
        # may carry level=None, meaning "not specified" -- resolve it to
        # the level this query is actually bound to.
        if kwargs.get("level") is None:
            kwargs["level"] = self._index
        if "attribute_names" in supports:
            kwargs["attribute_names"] = list(self._wanted_attributes(selection))
        if "edge_attribute_names" in supports and selection.attributes != ():
            names = self._target(selection).attribute_names("link")
            if names:
                kwargs["edge_attribute_names"] = list(names)
        kwargs.update(self._limit_pushdown(selection, supports))
        return kwargs

    def _limit_pushdown(
        self, selection: Selection, supports: Sequence[str],
    ) -> dict[str, Any]:
        """Reader terms that cut a ``limit`` read down to a prefix.

        ``limit`` keeps the first rows of the whole read, so the reader
        may be narrowed only to something that yields a prefix of those
        rows: the leading cells (``chunks=``) for points, meshes and
        graphs, whose rows come out cell by cell; the leading objects
        (``object_ids=``) for lines, polylines and streamlines, whose
        rows come out object by object and which ``chunks=`` would crop.

        Empty when anything else narrows the selection, when the limit
        covers the level, or when the indices cannot be read.
        """
        limit = selection.limit
        if limit is None or _narrows(selection):
            return {}
        target = self._target(selection)
        from zarr_vectors.octree_chunks.guard import is_octree_level

        try:
            # An octree level's chunks are leaves, which chunks= cannot name.
            if int(limit) >= target.vertex_count > 0 or is_octree_level(target.store):
                return {}
            if self.kind in (GEOM_LINE, GEOM_POLYLINE, GEOM_STREAMLINE):
                ids = target._objects_covering_limit(int(limit))
                return {} if ids is None else {"object_ids": ids}
            if "chunks" not in supports:
                return {}
            cells = target._cells_covering_limit(int(limit))
        except (ArrayError, StoreError, MetadataError, KeyError):
            return {}
        return {} if cells is None else {"chunks": cells}

    def _cells_covering_limit(self, limit: int) -> list[tuple[int, ...]] | None:
        """The leading cells holding more than ``limit`` vertices, or
        ``None`` when that is all of them.  Reads fragment indices only.

        "More than" so that a cut result is known to be cut.
        """
        from zarr_vectors.core.arrays import (
            _fragment_vertex_extent,
            list_chunk_keys,
            read_vertex_fragment_index,
        )

        level_group = self.store
        keys = list_chunk_keys(level_group)
        total = 0
        for n, cc in enumerate(keys, 1):
            total += _fragment_vertex_extent(read_vertex_fragment_index(level_group, cc))
            if total > limit:
                return None if n == len(keys) else [
                    tuple(int(c) for c in k) for k in keys[:n]
                ]
        return None

    def _objects_covering_limit(self, limit: int) -> list[int] | None:
        """The leading object ids holding more than ``limit`` vertices, or
        ``None`` when that is all of them.  Reads the manifests of those
        objects and the fragment indices of the cells they name.
        """
        from zarr_vectors.constants import OBJECT_INDEX, VERTEX_FRAGMENTS
        from zarr_vectors.core.arrays import (
            read_object_manifests,
            read_vertex_fragment_index,
        )

        level_group = self.store
        # The readers enumerate ids in this order for a whole read.
        n_objects = int(level_group.read_array_meta(OBJECT_INDEX)["num_objects"])
        indices: dict[tuple[int, ...], Any] = {}
        total = start = 0
        step = 16
        while start < n_objects:
            ids = range(start, min(start + step, n_objects))
            manifests = read_object_manifests(level_group, ids=list(ids))
            new = sorted({
                cc for m in manifests.values() for cc, _ in m if cc not in indices
            })
            with level_group.batched_reads(
                [(VERTEX_FRAGMENTS, [".".join(map(str, cc)) for cc in new])]
            ):
                for cc in new:
                    indices[cc] = read_vertex_fragment_index(level_group, cc)
            for oid in ids:
                for cc, frag in manifests.get(oid, ()):
                    fi = indices[cc]
                    if 0 <= frag < fi.num_fragments:
                        total += (
                            fi.range(frag)[1] if fi.is_range(frag)
                            else len(fi.indices(frag))
                        )
                if total > limit:
                    return None if oid + 1 >= n_objects else list(range(oid + 1))
            start += step
            step *= 4
        return None

    def cells(
        self, bbox: tuple[Sequence[float], Sequence[float]] | None = None,
    ) -> Any:
        """The cells this level actually holds, optionally within a box.

        The counterpart to :meth:`Grid.cells_in`, which enumerates the
        *allocation*: a grid is a pure value and cannot know what is in
        the store, so a sparse level -- a specimen bounding box with data
        in part of it -- answers ``cells_in`` with a reference per
        allocated cell. Building a million of those takes about nine
        seconds before any read happens, and all but a thousand of them
        name nothing.

        This asks the level instead, so the answer is proportional to the
        data. It is the better argument to ``select(cells=...)`` whenever
        the caller wants "what is here", and ``Grid.cells_in`` remains
        the right one for "what could be here".

        Refused on a level with octree chunks, whose chunks are leaves
        (see :mod:`zarr_vectors.octree_chunks`).
        """
        import numpy as _np

        from zarr_vectors.api.grid import CellRef, CellSet
        from zarr_vectors.core.arrays import list_chunk_keys, resolve_chunk_keys
        from zarr_vectors.octree_chunks.guard import refuse_octree_read

        level_group = self.store
        refuse_octree_read(level_group, "Level.cells()")
        if bbox is None:
            coords = list_chunk_keys(level_group)
        else:
            coords = resolve_chunk_keys(
                level_group,
                tuple(self.scale),
                bbox=(
                    _np.asarray(bbox[0], dtype=_np.float64),
                    _np.asarray(bbox[1], dtype=_np.float64),
                ),
            )
        return CellSet(CellRef(tuple(int(c) for c in cc)) for cc in coords)

    def _count_without_reading(self, selection: Selection) -> int | None:
        """The vertex count, when it can be had from metadata alone.

        ``None`` when the selection narrows anything, because then the
        answer depends on the data and there is nothing stored that
        knows it.  An unnarrowed count is the level's own
        ``vertex_count``, which every writer stamps -- reading five
        million points to count them cost 236 MB of peak memory to
        return a number already on disk.
        """
        if (
            selection.bbox is not None
            or selection.near is not None
            or selection.objects is not None
            or selection.groups is not None
            or selection.cells is not None
            or selection.limit is not None
            or selection.where is not None
        ):
            return None
        target = (
            self if selection.level in (None, self._index)
            else self._dataset.level(selection.level)
        )
        try:
            count = getattr(target._metadata(), "vertex_count", None)
        except (ArrayError, StoreError, MetadataError, KeyError):
            return None
        return None if count is None else int(count)

    def plan(
        self, selection: Selection, kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """The I/O this selection implies, before any of it is performed.

        Metadata arithmetic: the level's attrs and its presence manifest
        are read so a narrowed plan can name the cells that actually
        hold data, and no chunk is fetched.  Inside a
        :meth:`~zarr_vectors.core.group.Group.cached_nodes` block those
        reads are already paid for.

        A ``limit`` is planned as the reader is called (see
        :meth:`_limit_pushdown`); ``kwargs`` passes that in when the
        caller already has it.
        """
        from dataclasses import replace

        from zarr_vectors._engine.resolve import context_from_level, resolve
        from zarr_vectors.api.grid import CellRef

        target = self._target(selection)
        if selection.limit is not None and not _narrows(selection):
            if kwargs is None:
                kwargs = self._limit_pushdown(selection, self._reader()[1])
            if "chunks" in kwargs:
                selection = replace(
                    selection, cells=[CellRef(cc) for cc in kwargs["chunks"]],
                )
            elif "object_ids" in kwargs:
                selection = replace(selection, objects=kwargs["object_ids"])
        return resolve(selection, context_from_level(target))

    def _execute(self, selection: Selection) -> ReadResult:
        """Fetch in batches, then decode.

        The plan is prefetched through the engine and the ordinary
        synchronous reader is then replayed against the snapshot — the
        same prime-and-replay the async path uses, and for the same
        reason: the readers are mostly pure, and only their I/O ever
        needed rearranging.

        ``offline_reads``, not ``batched_reads``, because the readers open
        a ``batched_reads`` block of their own on the level group and
        nesting those raises.  An offline snapshot propagates to derived
        groups instead, and the reader's own block becomes a no-op
        passthrough.

        Any failure falls back to calling the reader directly, and that
        is safe by construction: the fallback is the *identical*
        computation without the optimisation, so either it succeeds — in
        which case the batched attempt was at fault and no caller should
        care — or it raises the genuine error, unobscured.  The cost is
        having done the work twice on the rare read that needs it.

        Levels with octree chunks or deferred presence (see
        :func:`zarr_vectors.building.defer_presence`) skip the engine and
        call the reader once: its plan and offline replay assume uniform,
        listed cells.
        """
        self._check_supported(selection)
        reader, supports, adapter = self._reader()
        kwargs = self._reader_kwargs(selection, supports)
        group = self._dataset._group
        if self._octree_read_once(selection) or self._presence_deferred(selection):
            return self._finish(reader(group, **kwargs), adapter, selection)
        try:
            from zarr_vectors._engine.execute import execute
            from zarr_vectors._engine.fetch import GroupFetcher

            raw = execute(
                group,
                lambda g: reader(g, **kwargs),
                fetcher=GroupFetcher(group),
                plan=self.plan(selection, kwargs),
                strict=True,
                label=reader.__name__,
            )
        except DamagedDataError:
            # Bad data: the direct reader would only find it again.
            raise
        except (ArrayError, StoreError, ZVError, KeyError, ValueError) as e:
            # Narrowed from a bare ``except Exception``.  The fallback is
            # sound -- it is the identical computation without the
            # batching -- but catching everything meant an engine bug and
            # a genuine store failure were indistinguishable, each costing
            # the read twice and neither ever being seen.  A
            # NotImplementedError or a KeyboardInterrupt now propagates.
            import warnings

            warnings.warn(
                f"batched read failed ({type(e).__name__}: {e}); falling "
                f"back to the direct reader. The answer is the same; the "
                f"read is slower, and this is worth reporting.",
                RuntimeWarning, stacklevel=2,
            )
            raw = reader(group, **kwargs)
        return self._finish(raw, adapter, selection)

    def _target(self, selection: Selection) -> Level:
        return (
            self if selection.level in (None, self._index)
            else self._dataset.level(selection.level)
        )

    def _presence_deferred(self, selection: Selection) -> bool:
        """Whether the selection's level declares its presence deferred."""
        try:
            return self._target(selection).store.presence_deferred()
        except (ArrayError, StoreError, KeyError):
            return False

    def _octree_read_once(self, selection: Selection) -> bool:
        """Whether the selection's level has octree chunks."""
        target = self._target(selection)
        try:
            meta = target._metadata()
        except (ArrayError, StoreError, MetadataError, KeyError):
            return False
        return getattr(meta, "octree_chunks", None) is not None

    async def _aexecute(self, selection: Selection) -> ReadResult:
        """The same read, with its I/O awaited.

        Reuses :func:`zarr_vectors.core.aio.read_async`, which supplies
        any reader's I/O up front and replays it offline — so the async
        path is the sync reader, not a second implementation of it.  A
        deferred-presence level runs its reader in a worker thread.
        """
        from zarr_vectors.core.aio import read_async

        self._check_supported(selection)
        reader, supports, adapter = self._reader()
        kwargs = self._reader_kwargs(selection, supports)
        if self._presence_deferred(selection):
            import asyncio

            raw = await asyncio.to_thread(reader, self._dataset._group, **kwargs)
            return self._finish(raw, adapter, selection)
        raw = await read_async(reader, self._dataset._group, **kwargs)
        return self._finish(raw, adapter, selection)

    def _finish(self, raw: Any, adapter: str, selection: Selection) -> ReadResult:
        result = getattr(ReadResult, adapter)(raw, kind=self.kind)
        result = self._gather_attributes(result, selection)
        result = self._add_object_attributes(result, selection)
        return self._post_filter(result, selection)

    def _add_object_attributes(
        self, result: ReadResult, selection: Selection,
    ) -> ReadResult:
        """Fill ``object_attributes`` where the objects read are known."""
        if selection.attributes == () or result.vertex_count == 0:
            return result
        target = self._target(selection)
        names = target.attribute_names("object")
        if not names:
            return result
        ids = result.part_objects
        if ids is None and result.object_ids is not None:
            _, first = np.unique(result.object_ids, return_index=True)
            ids = np.asarray(result.object_ids)[np.sort(first)]
        if ids is None and not _narrows(selection):
            ids = target.objects.ids()
        if ids is None or not len(ids):
            return result
        from dataclasses import replace

        return replace(
            result,
            object_attributes=Attributes(target.objects.attributes(ids, names)),
            attribute_objects=np.asarray(ids),
        )

    def _wanted_attributes(self, selection: Selection) -> tuple[str, ...]:
        """The vertex attributes this selection asks for, resolved."""
        if isinstance(selection.attributes, str):
            if selection.attributes != "all":
                return (selection.attributes,)
            return self.attribute_names("vertex")
        return tuple(selection.attributes)

    def _gather_attributes(
        self, result: ReadResult, selection: Selection,
    ) -> ReadResult:
        """Attach per-vertex attributes for a reader that returned none.

        The readers return them, except on an octree graph level.  This
        gather is level-ordered, so it covers whole reads only; anything
        else leaves ``attributes_read`` False.
        """
        if result.attributes_read or result.vertex_count == 0:
            return result
        wanted = self._wanted_attributes(selection)
        if not wanted:
            return result
        if _narrows(selection):
            # A level-ordered column cannot be aligned to a narrowed
            # reading, so the gather below would be discarded by the
            # count check.  Answered from the Selection, before the
            # scan, because finding it out the expensive way meant
            # decompressing every vertices chunk in the level and
            # throwing the result away — on every narrowed read that
            # asked for attributes.
            return result

        from dataclasses import replace as _replace

        from zarr_vectors.core.arrays import (
            _maybe_batched_reads,
            read_chunk_attribute_rows,
        )
        from zarr_vectors.spatial.boundary import chunk_local_to_global_offsets

        try:
            level_group = (
                self.store if selection.level in (None, self._index)
                else self._dataset.level(selection.level).store
            )
            _offsets, chunk_keys, total = chunk_local_to_global_offsets(level_group)
            if total != result.vertex_count:
                # The reader already narrowed the result (bbox, objects,
                # cells): a level-ordered column cannot be aligned to it
                # without knowing which vertices survived, and guessing
                # would silently mis-pair values with positions.
                return result
            # One gather for every (attribute, cell) pair rather than a
            # sequential read each. On an object store the unbatched form
            # is one round-trip per cell per attribute, and even locally
            # the fixed per-cell cost dominates: reading one attribute of
            # a 64-cell level took 0.96s against 0.04s for the positions.
            from zarr_vectors.constants import VERTEX_ATTRIBUTES, VERTEX_FRAGMENTS

            key_strs = [
                cc if isinstance(cc, str) else ".".join(str(int(c)) for c in cc)
                for cc in chunk_keys
            ]
            plan = [
                (f"{VERTEX_ATTRIBUTES}/{name}", key_strs) for name in wanted
            ]
            plan.append((VERTEX_FRAGMENTS, key_strs))
            gathered: dict[str, Any] = {}
            with _maybe_batched_reads(level_group, plan):
                for name in wanted:
                    # Each chunk's rows whole, not partitioned per
                    # fragment and re-joined: see read_chunk_attribute_rows.
                    flat = [
                        rows for rows in (
                            read_chunk_attribute_rows(level_group, name, cc)
                            for cc in chunk_keys
                        )
                        if len(rows)
                    ]
                    if not flat:
                        continue
                    col = np.concatenate(flat, axis=0)
                    if col.shape[0] == result.vertex_count:
                        gathered[name] = col
            if not gathered:
                return result
            return _replace(
                result,
                attributes=Attributes({**dict(result.attributes), **gathered}),
                attributes_read=True,
            )
        except (ArrayError, StoreError, KeyError):
            return result

    def _post_filter(self, result: ReadResult, selection: Selection) -> ReadResult:
        """Apply the selection terms the reader could not express.

        ``near`` degrades to its bounding box on the way down — the box's
        corners lie outside the sphere — so the sphere is enforced here.
        ``limit`` has no reader equivalent at all.
        """
        if not selection.needs_post_filter or result.vertex_count == 0:
            return result

        _, supports, _ = self._reader()
        keep = np.full(result.vertex_count, not selection.matches_nothing())
        if selection.cells is not None and not selection.cells_pushed_down(
            supports=supports
        ):
            # Only when the reader could not take the cells itself.
            #
            # Vectorised: the per-point ``grid.cell_of(p).key in wanted``
            # this replaces ran a Python call per vertex (~3.9 us), which
            # is minutes on a hundred-million-vertex level -- for a
            # membership test that is one floor-divide and one lookup.
            #
            # Against the grid of the level the SELECTION names, not
            # self.grid: on a pyramid with per-level chunk_scale_factors
            # the two have different cell sizes.
            target = (
                self if selection.level in (None, self._index)
                else self._dataset.level(selection.level)
            )
            grid = target.grid
            cell = np.asarray(grid.cell_shape, dtype=np.float64)
            if cell.size != result.positions.shape[1]:
                raise ZVError(
                    f"level {target.index} declares no cell size, so a "
                    f"cells= selection cannot be resolved against it"
                )
            # On the spatial tail: a ref from ``Level.cells`` on a level
            # chunked by an attribute leads with a bin, and a position has
            # no bin to compare it with.  Such a ref therefore keeps its
            # cell in every bin here -- only a reader that takes the cells
            # itself can tell bins apart.
            rank = cell.size
            wanted = {
                tuple(int(c) for c in getattr(ref, "coords", ref))[-rank:]
                for ref in selection.cells
            }
            # Absolute, matching ref.coords and the keys on disk.  There is
            # no origin term because ``assign_chunks`` has none either; the
            # subtraction that used to be here made this the one place that
            # disagreed with every reference it was comparing against, and
            # it also crashed outright on a level with no declared bounds,
            # where ``grid.origin`` is ``()`` rather than the ``None`` the
            # old guard tested for.
            idx = np.floor(
                np.asarray(result.positions, dtype=np.float64) / cell
            ).astype(np.int64)
            keep &= _rows_in(idx, wanted)
        if selection.near is not None:
            centre, radius = selection.near
            offset = result.positions - np.asarray(centre, dtype=result.positions.dtype)
            inside = (offset ** 2).sum(axis=1) <= float(radius) ** 2
            if self.kind in (GEOM_LINE, GEOM_POLYLINE, GEOM_STREAMLINE):
                # Whole lines, as bbox= returns them.
                for part in result.parts:
                    inside[part] = inside[part].any()
            keep &= inside

        truncated = False
        if selection.limit is not None:
            allowed = int(selection.limit)
            chosen = np.flatnonzero(keep)
            if len(chosen) > allowed:
                keep = np.zeros_like(keep)
                keep[chosen[:allowed]] = True
                truncated = True

        return result.restrict(keep, truncated=truncated)

    def _explain_execution(self, selection: Selection) -> str:
        _, supports, _ = self._reader()
        _, func_name, _, _ = _READERS[self.kind]
        passed = sorted(self._reader_kwargs(selection, supports))
        note = " then filtered in memory" if selection.needs_post_filter else ""
        return f"{func_name}({', '.join(passed)}){note}"

    def __repr__(self) -> str:
        return f"Level({self._index}, kind={self.kind!r}, vertices={self.vertex_count})"


def known_kinds() -> tuple[str, ...]:
    """Geometry types this facade can read."""
    return tuple(sorted(_READERS))


def attribute_families() -> tuple[str, ...]:
    return tuple(sorted(_ATTR_GROUPS))


def _unused(_: Sequence[Any]) -> None:  # pragma: no cover - import hygiene
    pass
