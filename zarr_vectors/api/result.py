"""One result type for every geometry.

The five readers in :mod:`zarr_vectors.types` return five differently
shaped dicts.  They use four names for the vertex array
(``positions`` / ``vertices`` / ``endpoints`` / ``polylines``), seven
distinct count keys, and only one of them carries attributes on every
path.  A caller who wants to handle two geometry types therefore writes
two code paths for what is, structurally, the same answer: some vertices,
optionally cut into parts, optionally connected.

:class:`ReadResult` is that answer said once.  The per-geometry shapes
survive as *derived* properties, so a polyline user still writes
``res.polylines`` and gets the list they had before — but a tool that
does not care which geometry it is given can read ``res.positions`` and
be correct for all of them.

**Parts, not per-type containers.**  A "part" is one emitted run of
consecutive vertices: a polyline, a line segment, a mesh (whole), a point
cloud (whole).  Storing them as slices into one contiguous ``positions``
array rather than as a list of arrays means the common case — "give me
all the coordinates" — needs no concatenation, and the per-part view
costs a slice rather than a copy.  It is also what makes the mapping from
each legacy reader *total*: every one of them can be expressed as
positions plus a cut, and every one can be read back out unchanged.

**Errors are values.**  The lazy layer swallows per-chunk failures in
bare ``except Exception: continue`` blocks, so a corrupt chunk and an
absent one are indistinguishable and both look like "no data here".  A
read that partially failed reports which cells failed in ``errors``
rather than quietly returning less than was asked for.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["Attributes", "ReadError", "ReadResult"]


class Attributes(Mapping[str, "npt.NDArray[Any]"]):
    """Per-vertex attribute arrays, keyed by name.

    A real :class:`~collections.abc.Mapping` rather than a bare dict so
    that a later phase can make it lazy — reading an attribute only when
    it is asked for — without changing a single call site.  Today every
    value is already materialised.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, npt.NDArray[Any]] | None = None) -> None:
        self._data: dict[str, npt.NDArray[Any]] = dict(data or {})

    def __getitem__(self, key: str) -> npt.NDArray[Any]:
        try:
            return self._data[key]
        except KeyError:
            raise KeyError(
                f"no attribute {key!r}; this result carries "
                f"{sorted(self._data) or 'none'}"
            ) from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._data))

    def __repr__(self) -> str:
        return f"Attributes({self.names()!r})"


@dataclass(frozen=True, slots=True)
class ReadError:
    """One cell that could not be read, and why.

    Carried rather than raised because a partial answer is usually more
    useful than none — but only if the caller can tell it apart from a
    complete one.
    """

    cell: str
    """Chunk key, in the usual dotted form."""

    array: str
    """Which array the failure was in, relative to the level."""

    error: str
    """The exception's message."""


def _remap_indices(
    table: npt.NDArray[Any] | None, remap: npt.NDArray[np.int64],
) -> npt.NDArray[Any] | None:
    """Renumber an ``(M, W)`` index table, dropping rows that reference a
    vertex ``remap`` removed (marked ``-1``)."""
    if table is None:
        return None
    table = np.asarray(table)
    if table.size == 0:
        return table
    moved = np.asarray(remap[table])
    kept: npt.NDArray[Any] = moved[(moved >= 0).all(axis=1)]
    return kept


def replace_truncated(result: ReadResult, value: bool) -> ReadResult:
    """``result`` with :attr:`ReadResult.truncated` set.

    A free function rather than ``dataclasses.replace`` because
    ``slots=True`` frozen dataclasses and ``replace`` interact badly with
    the default factory on ``attributes``.
    """
    return ReadResult(
        kind=result.kind,
        positions=result.positions,
        parts=result.parts,
        part_objects=result.part_objects,
        object_ids=result.object_ids,
        edges=result.edges,
        faces=result.faces,
        attributes=result.attributes,
        attributes_read=result.attributes_read,
        truncated=value,
        errors=result.errors,
        edge_attributes=result.edge_attributes,
        object_attributes=result.object_attributes,
        attribute_objects=result.attribute_objects,
    )


def _join_segments(part: Any, ndim: int = 3) -> npt.NDArray[Any]:
    """One part's vertices as a single ``(N, D)`` array.

    ``read_polylines`` yields each polyline as a list of per-chunk
    segments; other readers yield a plain array.  Both are accepted so
    the adapter does not have to care which reader it came from.

    ``ndim`` is only reached for an empty part, where there is no data to
    infer a width from.  It used to be hard-coded to 3, so an empty read
    of a 2-D store reported ``result.ndim == 3``.
    """
    if isinstance(part, (list, tuple)):
        segments = [np.asarray(s) for s in part if len(s)]
        if not segments:
            return np.zeros((0, ndim), dtype=np.float32)
        return np.concatenate(segments, axis=0)
    return np.asarray(part)


def _infer_ndim(polylines: Sequence[Any]) -> int:
    """Coordinate width from the first segment that has one, else 0."""
    for part in polylines:
        for segment in (part if isinstance(part, (list, tuple)) else [part]):
            arr = np.asarray(segment)
            if arr.ndim == 2 and arr.shape[1]:
                return int(arr.shape[1])
    return 0


def _slices_from_lengths(lengths: Sequence[int]) -> tuple[slice, ...]:
    """Consecutive slices covering ``sum(lengths)`` rows."""
    out: list[slice] = []
    start = 0
    for n in lengths:
        out.append(slice(start, start + int(n)))
        start += int(n)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class ReadResult:
    """What a read returned, independent of which geometry it was.

    Construct via the ``from_*`` adapters rather than directly; they are
    the total mapping from each legacy reader's output, and keeping them
    in one place is what makes that mapping checkable.
    """

    kind: str
    """Geometry type, one of :mod:`zarr_vectors.constants`' ``GEOM_*``."""

    positions: npt.NDArray[Any]
    """``(N, D)`` vertex coordinates.  Always this name, for every kind."""

    parts: tuple[slice, ...] = ()
    """One slice into ``positions`` per emitted part.

    A point cloud, mesh or graph is one part covering everything; a
    polyline store has one per polyline; a line store has one per
    segment.  Empty only when there are no vertices.
    """

    part_objects: npt.NDArray[Any] | None = None
    """``(P,)`` source object id of each part, when the store tracks them.

    Distinct from :attr:`object_ids`, and the distinction is load-bearing:
    ``read_polylines`` returns one id per *polyline*, while
    ``read_points``' object path returns one per *vertex*.  Collapsing
    them would silently misalign one of the two.
    """

    object_ids: npt.NDArray[Any] | None = None
    """``(N,)`` per-vertex object id, when the reader supplied one."""

    edges: npt.NDArray[Any] | None = None
    """``(M, 2)`` vertex-index pairs, for graph-like geometry."""

    faces: npt.NDArray[Any] | None = None
    """``(F, L)`` vertex-index tuples, for mesh geometry."""

    attributes: Attributes = field(default_factory=Attributes)
    """Per-vertex attributes.  Empty is not the same as unavailable — see
    :attr:`attributes_read`."""

    attributes_read: bool = True
    """Whether attributes were even attempted.

    ``False`` means the reader did not look, so an empty
    :attr:`attributes` says nothing about the store.  A caller that cannot
    tell those apart will conclude a store has none when it has plenty.

    Every geometry returns them on every query shape, except graphs on an
    octree-chunked level, which return them on whole reads only.
    """

    edge_attributes: Attributes = field(default_factory=Attributes)
    """Per-edge attributes of graphs and skeletons, row ``i`` for
    ``edges[i]``."""

    object_attributes: Attributes = field(default_factory=Attributes)
    """Per-object attributes, row ``i`` for ``attribute_objects[i]``."""

    attribute_objects: npt.NDArray[Any] | None = None
    """Object ids the rows of :attr:`object_attributes` belong to: one per
    part for lines and polylines (equal to :attr:`part_objects`), otherwise
    the distinct objects read."""

    truncated: bool = False
    """A ``limit=`` cut the result short."""

    errors: tuple[ReadError, ...] = ()
    """Cells that failed.  Empty means the answer is complete."""

    # ---------------- derived views ----------------

    @property
    def vertex_count(self) -> int:
        return int(len(self.positions))

    @property
    def part_count(self) -> int:
        return len(self.parts)

    @property
    def ndim(self) -> int:
        return int(self.positions.shape[1]) if self.positions.ndim == 2 else 0

    @property
    def polylines(self) -> list[npt.NDArray[Any]]:
        """Each part as its own ``(N_k, D)`` array.

        The shape ``read_polylines`` returns.  Views, not copies.
        """
        return [self.positions[s] for s in self.parts]

    @property
    def endpoints(self) -> npt.NDArray[Any]:
        """``(M, 2, D)`` line endpoints — the shape ``read_lines`` returns.

        Raises when the parts are not uniformly two vertices long, since
        a "line" that is not a pair is a polyline and the caller has
        reached for the wrong view.
        """
        if any(s.stop - s.start != 2 for s in self.parts):
            raise ValueError(
                "endpoints is only defined when every part is a vertex pair; "
                "this result has parts of length "
                f"{sorted({s.stop - s.start for s in self.parts})}. Use .polylines."
            )
        return self.positions.reshape(len(self.parts), 2, self.ndim)

    @property
    def complete(self) -> bool:
        return not self.errors and not self.truncated

    def __repr__(self) -> str:
        bits = [f"kind={self.kind!r}", f"vertices={self.vertex_count}"]
        if self.part_count != 1:
            bits.append(f"parts={self.part_count}")
        if self.edges is not None:
            bits.append(f"edges={len(self.edges)}")
        if self.faces is not None:
            bits.append(f"faces={len(self.faces)}")
        if self.attributes:
            bits.append(f"attributes={list(self.attributes.names())}")
        if self.edge_attributes:
            bits.append(f"edge_attributes={list(self.edge_attributes.names())}")
        if self.object_attributes:
            bits.append(f"object_attributes={list(self.object_attributes.names())}")
        if self.errors:
            bits.append(f"errors={len(self.errors)}")
        return f"ReadResult({', '.join(bits)})"

    def to_device(self, device: str) -> ReadResult:
        """This result with its arrays on ``device`` (``"cpu"`` or ``"cuda"``).

        One copy per array: positions, part objects, object ids, edges,
        faces and every attribute. Terminal: filter first, because
        :meth:`restrict` works on host arrays. ``"cuda"`` needs the
        optional GPU extension (``pip install "zarr-vectors[gpu]"``).
        """
        from zarr_vectors import _xp

        target = _xp.resolve_device(device)

        def move(a: Any) -> Any:
            return None if a is None else _xp.to_device(a, target)

        return type(self)(
            edge_attributes=Attributes(
                {k: move(v) for k, v in self.edge_attributes.items()}
            ),
            object_attributes=Attributes(
                {k: move(v) for k, v in self.object_attributes.items()}
            ),
            attribute_objects=move(self.attribute_objects),
            kind=self.kind,
            positions=move(self.positions),
            parts=self.parts,
            part_objects=move(self.part_objects),
            object_ids=move(self.object_ids),
            edges=move(self.edges),
            faces=move(self.faces),
            attributes=Attributes({k: move(v) for k, v in self.attributes.items()}),
            attributes_read=self.attributes_read,
            truncated=self.truncated,
            errors=self.errors,
        )

    def restrict(self, keep: npt.NDArray[np.bool_], *, truncated: bool = False) -> ReadResult:
        """This result with only the vertices ``keep`` selects.

        Every index-bearing field is repaired, not merely sliced.  Edges
        and faces are renumbered into the new positions array and any
        that reference a dropped vertex are removed — a filtered mesh
        whose faces still point at the old row numbers is silently
        corrupt, and silently corrupt geometry is the worst thing this
        layer could hand back.

        Parts are re-cut from what survives, so a partly-kept polyline
        stays one part and simply gets shorter.
        """
        from zarr_vectors import _xp
        from zarr_vectors.exceptions import ZVError

        if _xp.is_device_array(self.positions):
            raise ZVError(
                "restrict() works on host arrays; filter before to_device()"
            )
        keep = np.asarray(keep, dtype=bool)
        if keep.all():
            return self if not truncated else replace_truncated(self, True)

        # old row -> new row, with -1 for dropped rows.
        remap = np.full(len(keep), -1, dtype=np.int64)
        remap[keep] = np.arange(int(keep.sum()), dtype=np.int64)

        kept_per_part = [int(keep[s].sum()) for s in self.parts]
        parts = _slices_from_lengths([n for n in kept_per_part if n])
        part_objects = self.part_objects
        if part_objects is not None:
            surviving = [i for i, n in enumerate(kept_per_part) if n]
            part_objects = np.asarray(part_objects)[surviving]

        edge_attributes = self.edge_attributes
        if edge_attributes:
            kept = (remap[np.asarray(self.edges)] >= 0).all(axis=1)
            edge_attributes = Attributes(
                {k: np.asarray(v)[kept] for k, v in edge_attributes.items()}
            )

        # Object rows follow the parts where there is one per part, else the
        # objects that still have a vertex.
        object_attributes = self.object_attributes
        attribute_objects = self.attribute_objects
        if object_attributes and attribute_objects is not None:
            rows: Any = None
            if self.part_objects is not None:
                rows = [i for i, n in enumerate(kept_per_part) if n]
            elif self.object_ids is not None:
                rows = np.isin(attribute_objects, np.asarray(self.object_ids)[keep])
            if rows is not None:
                attribute_objects = np.asarray(attribute_objects)[rows]
                object_attributes = Attributes(
                    {k: np.asarray(v)[rows] for k, v in object_attributes.items()}
                )

        return ReadResult(
            edge_attributes=edge_attributes,
            object_attributes=object_attributes,
            attribute_objects=attribute_objects,
            kind=self.kind,
            positions=self.positions[keep],
            parts=parts,
            part_objects=part_objects,
            object_ids=(
                None if self.object_ids is None else np.asarray(self.object_ids)[keep]
            ),
            edges=_remap_indices(self.edges, remap),
            faces=_remap_indices(self.faces, remap),
            attributes=Attributes(
                {k: np.asarray(v)[keep] for k, v in self.attributes.items()}
            ),
            attributes_read=self.attributes_read,
            truncated=self.truncated or truncated,
            errors=self.errors,
        )

    # ---------------- adapters from the legacy readers ----------------
    #
    # Each of these is total over the corresponding reader's return
    # paths, including its empty-store path.  They are the correctness
    # proof for this phase: the facade delegates to the reader and then
    # comes through here, so if an adapter is wrong the facade is wrong.

    @classmethod
    def from_points(cls, raw: Mapping[str, Any], *, kind: str) -> ReadResult:
        """``{positions, vertex_attributes, vertex_count}``, plus
        ``object_ids`` on the object-id path.

        Both of ``read_points``' paths now run the same attribute gather,
        so both report ``attributes_read``.  The object-id path used to
        return ``vertex_attributes={}`` unconditionally — not because
        there were none, but because it never looked — which is why this
        adapter had to special-case it.
        """
        positions = np.asarray(raw["positions"])
        object_ids = raw.get("object_ids")
        return cls(
            kind=kind,
            positions=positions,
            parts=(slice(0, len(positions)),) if len(positions) else (),
            object_ids=None if object_ids is None else np.asarray(object_ids),
            attributes=Attributes(raw.get("vertex_attributes") or {}),
            attributes_read="vertex_attributes" in raw,
        )

    @classmethod
    def from_lines(cls, raw: Mapping[str, Any], *, kind: str) -> ReadResult:
        """``{endpoints, vertex_attributes, line_count}``.

        ``endpoints`` is ``(M, 2, D)``.  Flattening it to ``(2M, D)`` with
        one two-vertex part per line loses nothing (:attr:`endpoints`
        reverses it exactly) and gains the shared shape.  The synthesised
        ``edges`` makes the connectivity explicit, which the tuple form
        left implicit in the axis layout.

        ``vertex_attributes`` holds two rows per line in the same order,
        so it lines up with ``positions`` as flattened here.  A dict that
        is present but empty means the reader looked and the store had
        none; a dict that is *absent* means the read predates
        ``read_lines`` returning them, and ``attributes_read`` keeps the
        two apart rather than reporting "none" for both.
        """
        endpoints = np.asarray(raw["endpoints"])
        n_lines = int(endpoints.shape[0])
        ndim = int(endpoints.shape[2]) if endpoints.ndim == 3 else 0
        positions = endpoints.reshape(n_lines * 2, ndim)
        edges = (
            np.arange(n_lines * 2, dtype=np.int64).reshape(n_lines, 2)
            if n_lines else np.zeros((0, 2), dtype=np.int64)
        )
        return cls(
            kind=kind,
            positions=positions,
            parts=_slices_from_lengths([2] * n_lines),
            edges=edges,
            attributes=Attributes(raw.get("vertex_attributes") or {}),
            attributes_read="vertex_attributes" in raw,
            part_objects=(
                np.asarray(raw["object_ids"]) if n_lines and "object_ids" in raw else None
            ),
        )

    @classmethod
    def from_polylines(cls, raw: Mapping[str, Any], *, kind: str) -> ReadResult:
        """``{polylines, object_ids, polyline_count, vertex_count}``.

        ``object_ids`` here is one id per *polyline*, so it becomes
        :attr:`part_objects`.  Reading it as per-vertex would misalign it
        against ``positions`` by the length of every polyline.

        Each element is a **list of per-chunk segments**, not a single
        array — even for a polyline that fits in one chunk, which comes
        back as a list of one.  (The quickstart's
        ``result["polylines"][0].shape`` is wrong; there is no ``.shape``
        on a list.)  Concatenating the segments reconstructs the polyline
        exactly: measured across single- and multi-chunk stores, the
        segment lengths sum to the input length with no vertex duplicated
        at a boundary.
        """
        raw_polylines = list(raw.get("polylines") or [])
        # Width from the data where there is any; from the store's own
        # dimensionality otherwise, which the reader reports even on an
        # empty result.  Hard-coding 3 made every empty read of a 2-D
        # store claim three dimensions.
        ndim = int(raw.get("ndim") or 0) or _infer_ndim(raw_polylines) or 3
        arrays = [_join_segments(p, ndim) for p in raw_polylines]
        if arrays:
            positions = np.concatenate(arrays, axis=0)
        else:
            positions = np.zeros((0, ndim), dtype=raw.get("dtype", np.float32))
        part_objects = raw.get("object_ids")
        return cls(
            kind=kind,
            positions=positions,
            parts=_slices_from_lengths([len(a) for a in arrays]),
            part_objects=(
                None if part_objects is None or len(part_objects) == 0
                else np.asarray(part_objects)
            ),
            # Flattened in the same order as ``positions`` above --
            # fragment by fragment, polyline by polyline -- which is what
            # ``read_polylines`` gathers them in.
            attributes=Attributes(raw.get("vertex_attributes") or {}),
            attributes_read="vertex_attributes" in raw,
        )

    @classmethod
    def from_mesh(cls, raw: Mapping[str, Any], *, kind: str) -> ReadResult:
        """``{vertices, faces, vertex_count, face_count}`` — note
        ``vertices``, not ``positions`` — plus a per-vertex ``object_ids``
        on the ``object_ids=`` path."""
        positions = np.asarray(raw["vertices"])
        object_ids = raw.get("object_ids")
        return cls(
            kind=kind,
            positions=positions,
            parts=(slice(0, len(positions)),) if len(positions) else (),
            object_ids=None if object_ids is None else np.asarray(object_ids),
            faces=np.asarray(raw["faces"]),
            attributes=Attributes(raw.get("vertex_attributes") or {}),
            attributes_read="vertex_attributes" in raw,
        )

    @classmethod
    def from_graph(cls, raw: Mapping[str, Any], *, kind: str) -> ReadResult:
        """``{positions, edges, node_count, edge_count}``, plus a
        per-node ``object_ids`` on the ``object_ids=`` path."""
        positions = np.asarray(raw["positions"])
        object_ids = raw.get("object_ids")
        return cls(
            kind=kind,
            positions=positions,
            parts=(slice(0, len(positions)),) if len(positions) else (),
            object_ids=None if object_ids is None else np.asarray(object_ids),
            edges=np.asarray(raw["edges"]),
            attributes=Attributes(raw.get("vertex_attributes") or {}),
            attributes_read="vertex_attributes" in raw,
            edge_attributes=Attributes(raw.get("edge_attributes") or {}),
        )
