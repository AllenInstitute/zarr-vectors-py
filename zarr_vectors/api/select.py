"""Asking for data by what it is, not by where it is stored.

The five readers already share a selection vocabulary — ``level``,
``bbox``, ``object_ids``, ``group_ids``, ``attribute_filter`` — but they
expose it inconsistently (only ``read_points`` takes ``attribute_names``;
only ``read_lines`` lacks ``chunks``) and two of the terms are storage,
not data: ``chunks=[(3, 1, 2), ...]`` is a list of grid coordinates that
the caller has to know the grid to construct.

:class:`Selection` is that vocabulary said once, with the storage terms
removed.  :class:`Query` is a lazy, chainable handle on one — nothing is
read until a terminal is called, and intersecting two selections is a
value operation, so a caller can build a query up in one place and run it
in another.

**Laziness is not decoration.**  It is what lets this phase delegate to
the eager readers and a later phase run resolvers against the batching
engine, with no visible difference.  If ``select()`` did I/O, that switch
would be a behaviour change and every caller would have to be revisited.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from zarr_vectors.exceptions import ZVError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.api.level import Level
    from zarr_vectors.api.result import ReadResult

__all__ = ["Query", "Selection"]


def _as_bbox(
    value: tuple[Sequence[float], Sequence[float]],
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    lo, hi = value
    return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Selection:
    """What to read.  A value: no store, no I/O, comparable and mergeable.

    Every field narrows.  Combining two selections intersects them, so
    ``level.select(bbox=b).select(objects=ids)`` means "in that box *and*
    among those objects" — the reading a caller expects from chaining.
    """

    level: int | None = None
    """Which resolution level, or ``None`` for "not specified".

    ``None``, not ``0``.  Level 0 is a real level -- the full-resolution
    one -- so using it as the unset sentinel made asking for it
    indistinguishable from not asking, and
    ``ds.level(1).select(...).select(level=0)`` silently stayed on 1.
    :meth:`Level.select` fills this in, so a Selection reaching a reader
    always has a concrete level.
    """
    bbox: tuple[Sequence[float], Sequence[float]] | None = None
    near: tuple[Sequence[float], float] | None = None
    objects: Sequence[int] | None = None
    groups: Sequence[int] | None = None
    where: Mapping[str, Any] | None = None
    cells: Any = None
    """Opaque cell references, from ``level.grid.cells_in(bbox)``.

    The honest replacement for ``chunks=[(3, 1, 2), ...]``: a caller who
    genuinely needs to target storage regions gets the references from
    the grid rather than constructing coordinates they had to derive.

    See ``cells_split`` for the one place the replacement is not exact.
    """
    cells_split: bool = True
    """Whether a partly-kept object is SPLIT at the cell boundary.

    ``read_*(chunks=...)`` emits each surviving contiguous run of a
    polyline as its own polyline, so an object re-entering the region
    comes back as several parts.  Filtering an already-assembled
    ``ReadResult`` instead keeps it as one part with the outside vertices
    dropped.  Both are defensible; they are not the same answer, and
    exporters depend on the split one (a TRK streamline count legitimately
    exceeds the source object count).

    ``True`` (the default) preserves the reader's behaviour by passing
    ``cells`` down as ``chunks=`` where the reader accepts it.  ``False``
    asks for the post-filtered reading.
    """
    attributes: Sequence[str] | str = "all"
    limit: int | None = None

    def intersect(self, other: Selection) -> Selection:
        """Narrow by ``other``.

        Two bboxes intersect geometrically; two id sets intersect as
        sets.  A field set on only one side is simply adopted — there is
        nothing to reconcile.
        """
        bbox = self.bbox
        if other.bbox is not None:
            if bbox is None:
                bbox = other.bbox
            else:
                (a_lo, a_hi), (b_lo, b_hi) = _as_bbox(bbox), _as_bbox(other.bbox)
                bbox = (np.maximum(a_lo, b_lo), np.minimum(a_hi, b_hi))
        return Selection(
            level=other.level if other.level is not None else self.level,
            bbox=bbox,
            near=other.near if other.near is not None else self.near,
            objects=_intersect_ids(self.objects, other.objects),
            groups=_intersect_ids(self.groups, other.groups),
            where={**(self.where or {}), **(other.where or {})} or None,
            cells=other.cells if other.cells is not None else self.cells,
            cells_split=self.cells_split and other.cells_split,
            attributes=(
                other.attributes if other.attributes != "all" else self.attributes
            ),
            limit=(
                min(x for x in (self.limit, other.limit) if x is not None)
                if self.limit is not None or other.limit is not None else None
            ),
        )

    def to_reader_kwargs(self, *, supports: Sequence[str]) -> dict[str, Any]:
        """Translate into the legacy reader's keyword set.

        ``supports`` names the kwargs that reader actually accepts — they
        differ per reader, which is one of the inconsistencies this class
        exists to hide.  A term the reader cannot express is dropped here
        and applied afterwards in Python, so the *answer* is the same
        either way and only the amount of data read differs.
        """
        out: dict[str, Any] = {"level": self.level}
        effective_bbox: tuple[Any, Any] | None = self.bbox
        if self.near is not None:
            centre, radius = self.near
            c = np.asarray(centre, dtype=np.float64)
            sphere = (c - float(radius), c + float(radius))
            effective_bbox = (
                sphere if effective_bbox is None
                else (
                    np.maximum(_as_bbox(effective_bbox)[0], sphere[0]),
                    np.minimum(_as_bbox(effective_bbox)[1], sphere[1]),
                )
            )
        if effective_bbox is not None and "bbox" in supports:
            out["bbox"] = _as_bbox(effective_bbox)
        if self.objects is not None and "object_ids" in supports:
            out["object_ids"] = list(self.objects)
        if self.groups is not None and "group_ids" in supports:
            out["group_ids"] = list(self.groups)
        if self.where and "attribute_filter" in supports:
            out["attribute_filter"] = dict(self.where)
        if self.cells is not None and self.cells_split and "chunks" in supports:
            # Down to the reader, where segment structure still exists, so
            # a partly-kept object splits at the boundary the way
            # read_*(chunks=) has always split it.  Without this the cells
            # term was applied only after assembly and quietly changed the
            # part count.
            out["chunks"] = [tuple(int(c) for c in ref.coords) for ref in self.cells]
        if (
            self.attributes != "all"
            and not isinstance(self.attributes, str)
            and "attribute_names" in supports
        ):
            out["attribute_names"] = list(self.attributes)
        return out

    @property
    def needs_post_filter(self) -> bool:
        """Whether a term has to be applied after the read.

        ``near`` always does — it degrades to its bounding box on the way
        down, and the corners of that box are outside the sphere.
        """
        return (
            self.near is not None
            or self.limit is not None
            or self.cells is not None
            or self.matches_nothing()
        )

    def matches_nothing(self) -> bool:
        """Whether the boxes and sphere asked for do not overlap."""
        box = self.to_reader_kwargs(supports=("bbox",)).get("bbox")
        return box is not None and bool((box[0] > box[1]).any())

    def cells_pushed_down(self, *, supports: Sequence[str]) -> bool:
        """Whether ``cells`` reached the reader rather than the post-filter."""
        return (
            self.cells is not None
            and self.cells_split
            and "chunks" in supports
        )


def _intersect_ids(
    a: Sequence[int] | None, b: Sequence[int] | None,
) -> Sequence[int] | None:
    if a is None:
        return b
    if b is None:
        return a
    keep = set(a) & set(b)
    return [i for i in a if i in keep]


def _check_terms(terms: Mapping[str, Any], ndim: int) -> None:
    """Refuse a box, sphere or limit that cannot mean what was typed.

    Applied to each call's own arguments: two valid boxes that do not
    overlap intersect to an empty one, which is not an error.
    """
    bbox = terms.get("bbox")
    if bbox is not None:
        lo, hi = (np.asarray(c, dtype=np.float64) for c in bbox)
        if lo.shape != (ndim,) or hi.shape != (ndim,):
            raise SelectionError(
                f"bbox corners must each have {ndim} coordinates; got "
                f"{lo.shape} and {hi.shape}"
            )
        if (lo > hi).any():
            raise SelectionError(
                f"bbox is reversed: min corner {lo.tolist()} exceeds max corner "
                f"{hi.tolist()}"
            )
    near = terms.get("near")
    if near is not None:
        centre, radius = near
        if np.shape(centre) != (ndim,) or radius < 0:
            raise SelectionError(
                f"near= takes a {ndim}-coordinate centre and a radius >= 0; "
                f"got {near!r}"
            )
    limit = terms.get("limit")
    if limit is not None and limit < 0:
        raise SelectionError(f"limit must be >= 0; got {limit}")


class Query:
    """A pending read.  Nothing happens until a terminal is called.

    Terminals are :meth:`read`, :meth:`aread`, :meth:`count` and
    :meth:`object_ids`.  Everything else returns a new ``Query``.
    """

    __slots__ = ("_level", "_selection")

    def __init__(self, level: Level, selection: Selection) -> None:
        self._level = level
        self._selection = selection

    # ---------------- narrowing ----------------

    def select(self, **kw: Any) -> Query:
        """Narrow further.  Returns a new query; this one is unchanged."""
        _check_terms(kw, self._level.dataset.ndim)
        return Query(self._level, self._selection.intersect(Selection(**kw)))

    def limit(self, n: int) -> Query:
        _check_terms({"limit": n}, self._level.dataset.ndim)
        return Query(self._level, replace(self._selection, limit=int(n)))

    @property
    def selection(self) -> Selection:
        """What this query is asking for.  Inspectable, comparable."""
        return self._selection

    # ---------------- terminals ----------------

    def read(self) -> ReadResult:
        """Execute and return the whole answer."""
        level = self._level
        with level._primed(), level._held_store():
            return level._execute(self._selection)

    async def aread(self) -> ReadResult:
        """Execute without ever blocking on zarr's ``sync()`` bridge.

        For hosts where a synchronous zarr call cannot work — Pyodide,
        where it needs WebAssembly stack switching and deadlocks the JS
        event loop under concurrency.
        """
        return await self._level._aexecute(self._selection)

    def count(self) -> int:
        """How many vertices this query would return.

        An unnarrowed count comes from the level's stamped vertex count
        without reading a chunk.  Anything narrowed has to be read,
        because what survives a filter is a property of the data.
        """
        exact = self._level._count_without_reading(self._selection)
        if exact is not None:
            return exact
        return self.read().vertex_count

    def object_ids(self) -> npt.NDArray[Any]:
        """The distinct object ids this query touches."""
        return self._level._touched_object_ids(self._selection)

    # ---------------- diagnostics ----------------

    def explain(self) -> str:
        """A human-readable account of what this query will do."""
        sel = self._selection
        bits = [f"level {sel.level}"]
        if sel.bbox is not None:
            lo, hi = _as_bbox(sel.bbox)
            bits.append(f"bbox {lo.tolist()}..{hi.tolist()}")
        if sel.near is not None:
            bits.append(f"within {sel.near[1]} of {list(sel.near[0])}")
        if sel.objects is not None:
            bits.append(f"{len(sel.objects)} object id(s)")
        if sel.groups is not None:
            bits.append(f"{len(sel.groups)} group(s)")
        if sel.where:
            bits.append(f"where {dict(sel.where)}")
        if sel.limit is not None:
            bits.append(f"limit {sel.limit}")
        how = self._level._explain_execution(sel)
        kind = self._level.dataset.kind_of(sel.level)
        return f"{kind} read: " + ", ".join(bits) + f"\n  via {how}"

    def plan(self) -> Any:
        """The I/O this query would perform, without performing any of it.

        Both a debugging tool and the decoupling test: an internal change
        that alters the shape of a read shows up here, in one comparable
        value, rather than as a performance mystery downstream.
        """
        return self._level.plan(self._selection)

    def cells(self) -> Any:
        """The grid cells this query touches — from metadata, reading nothing.

        What a caller shards work across processes on: each worker takes a
        slice of these and reads only its own. :meth:`plan` already
        computes the answer (it is pure metadata arithmetic); this is the
        cell-shaped view of it, without the array paths and without a
        caller having to know that a plan's ``cells`` are
        ``(array, key)`` pairs across several families.

        Deduplicated across families — ``vertices`` and
        ``vertex_fragments`` name the same cell of the same grid — and
        returned as a :class:`~zarr_vectors.api.grid.CellSet`, so it feeds
        straight back into ``select(cells=...)``.  Refused on a level with
        octree chunks, as :meth:`~zarr_vectors.api.level.Level.cells` is.
        """
        from zarr_vectors.api.grid import CellRef, CellSet
        from zarr_vectors.octree_chunks.guard import refuse_octree_read

        level = self._selection.level
        target = (
            self._level if level in (None, self._level._index)
            else self._level._dataset.level(level)
        )
        refuse_octree_read(target.store, "Query.cells()")

        from zarr_vectors.api.level import _narrows

        if not _narrows(self._selection):
            # An unnarrowed plan names no cells: ask the level what it holds.
            return target.cells()
        refs = set()
        for request in self.plan().cells:
            try:
                refs.add(CellRef(tuple(
                    int(part) for part in request.key.split(".")
                )))
            except ValueError:
                continue
        return CellSet(refs)

    def iter_cells(self) -> Any:
        """Stream the result one cell at a time, each cell read on its own.

        * yields ``(CellRef, ReadResult)`` pairs, one per cell that
          :meth:`cells` names, in sorted key order;
        * each :class:`~zarr_vectors.api.result.ReadResult` covers exactly
          that cell, cut into ``parts`` the way ``Selection.cells_split``
          asks for — so the same object spanning two cells appears as one
          part in each, and summing part counts is not the same as
          reading the whole query;
        * per-cell failures arrive in that result's ``errors``, not as an
          exception, so one unreadable cell does not end the stream;
        * ``sum(r.vertex_count for _, r in q.iter_cells()) == q.count()``,
          except for a ``bbox``/``near`` query on lines or polylines (the
          whole read keeps parts reaching outside the region's cells);
        * a ``limit`` is shared across the cells.
        """
        from zarr_vectors.api.grid import CellSet
        from zarr_vectors.api.result import ReadError, ReadResult

        sel = self._selection
        refs = self.cells()
        remaining = sel.limit
        for ref in sorted(refs):
            if remaining is not None and remaining <= 0:
                return
            one = replace(self._selection, cells=CellSet([ref]), limit=remaining)
            try:
                result = self._level._execute(one)
            except (ZVError, KeyError, ValueError, OSError) as e:
                ndim = int(self._level.dataset.ndim)
                result = ReadResult(
                    kind=self._level.kind,
                    positions=np.zeros((0, ndim), dtype=np.float32),
                    attributes_read=False,
                    errors=(ReadError(
                        cell=ref.key, array="vertices",
                        error=f"{type(e).__name__}: {e}",
                    ),),
                )
            if remaining is not None:
                remaining -= result.vertex_count
            yield ref, result

    def __repr__(self) -> str:
        return f"Query({self.explain().splitlines()[0]})"


class SelectionError(ZVError):
    """A selection cannot be expressed against this store."""
