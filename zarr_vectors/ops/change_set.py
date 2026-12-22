"""In-memory representation of pending edits.

A :class:`ChunkChangeBuilder` lazily decodes one chunk's ragged
state (vertices, fragment sidecar, per-vertex attributes, links) the
first time the edit engine touches it, lets callers mutate the decoded
state in Python, and re-encodes everything in one shot at flush time.
This is what gives the :class:`~zarr_vectors.ops.edit.EditSession` its
"coalesce many edits to the same chunk into one read-modify-write"
property.

The builder is the source chunk's view of ``links/<delta>/<offsets>/``:
it holds one entry per **cell** it has touched, keyed by
``(delta, offsets)`` — the pair naming the array — with the builder's
own chunk as the cell.  Intra- and cross-chunk links are the same
family and flush through the same per-chunk path; ``offsets is None``
is the all-zero (intra) array.

:class:`EditReport` is the user-facing summary of what changed in a
session: touched chunks, OID remap (atomic edits), dirty pyramid
levels, and (on icechunk) the snapshot id.  It is also the
serialisable diff returned by ``EditSession.change_set()``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from zarr_vectors.core.paths import is_intra
from zarr_vectors.exceptions import DamagedDataError, EditError
from zarr_vectors.typing import ChunkCoords, ObjectManifest

if TYPE_CHECKING:
    from zarr_vectors.core.group import Group


# One touched ``links/<delta>/<offsets>/`` array, as seen from the
# builder's chunk (which is the cell).  ``offsets is None`` is the
# all-zero intra array — the single canonical spelling, so a cell has
# exactly one key.
LinkCell = tuple[int, tuple[ChunkCoords, ...] | None]


def link_cell(
    delta: int, offsets: Sequence[ChunkCoords] | None = None,
) -> LinkCell:
    """Normalise ``(delta, offsets)`` into a :data:`LinkCell` key.

    All-zero offsets collapse to ``None``: they name the intra array, so
    both spellings must key the same builder entry.
    """
    if offsets is None:
        return (int(delta), None)
    norm = tuple(tuple(int(c) for c in offset) for offset in offsets)
    return (int(delta), None if is_intra(norm) else norm)


@dataclass
class ChunkChangeBuilder:
    """Mutable in-memory state for one ``(level, chunk_coords)`` chunk.

    The builder holds:

    - ``vertex_groups``: list of fragments, each a ``(N_k, D)`` array.
      Concatenated in order they are the chunk's vertex rows.
    - ``row_ids``: one int64 array per fragment, a session-wide identity
      for each row.  An edit that moves rows around carries the ids with
      them, which is how link records are re-pointed afterwards.
    - ``attr_groups``: ``{attr_name: list_of_fragment_arrays}`` aligned
      with ``vertex_groups``.  **Every** per-vertex attribute of the level
      is loaded, so no edit can leave one behind.
    - ``fragment_attrs``: ``{name: (F, ...) array}``, one row per fragment.
    - ``link_groups``: ``{LinkCell: list_of_row_groups}`` -- the decoded
      rows of every ``links/<delta>/<offsets>/`` cell this chunk sources,
      with ``link_attrs`` holding the parallel attribute rows.  Row groups
      of the intra cell are kept 1:1 with ``vertex_groups``; other cells
      carry no such alignment and their rows may lead with a ``perm_idx``
      column.

    A new row without a value for an existing attribute is filled with
    :func:`fill_for`: NaN for floats, the minimum for signed integers,
    the maximum for unsigned ones.

    A builder is created lazily by :class:`~zarr_vectors.ops.edit.
    EditSession` when it first sees an edit targeting this chunk; if
    the chunk doesn't exist on disk yet (an ``add_vertex`` to a fresh
    chunk), the builder starts with empty lists.
    """

    level: int
    chunk: ChunkCoords
    vertex_dtype: np.dtype
    vertex_ndim: int

    vertex_groups: list[npt.NDArray[np.floating]] = field(default_factory=list)
    row_ids: list[npt.NDArray[np.int64]] = field(default_factory=list)
    link_groups: dict[LinkCell, list[npt.NDArray[np.integer]]] = field(
        default_factory=dict,
    )
    # Per-cell ``(link_width, directed, store)`` captured on first touch.
    # The flush needs them to re-create the array with the family's own
    # policy rather than the writer defaults, and to know the physical row
    # width (``links_has_perm``).
    link_policy: dict[LinkCell, tuple[int, bool, str]] = field(
        default_factory=dict,
    )
    link_attrs: dict[LinkCell, dict[str, list[npt.NDArray]]] = field(
        default_factory=dict,
    )
    attr_groups: dict[str, list[npt.NDArray]] = field(default_factory=dict)

    # Per-attribute dtype captured on first touch so the encoder uses the
    # store's on-disk dtype (and a future encoder hop doesn't widen it).
    attr_dtype: dict[str, np.dtype] = field(default_factory=dict)
    # Per-attribute ncols (1 for scalar attrs, K for vector attrs).
    attr_ncols: dict[str, int] = field(default_factory=dict)
    fragment_attrs: dict[str, npt.NDArray] = field(default_factory=dict)

    # When True, the flush phase rewrites ``vertices/<cc>`` +
    # ``vertex_fragments/<cc>`` for this chunk.
    vertices_dirty: bool = False
    # ``{LinkCell: True}`` for link cells that need rewrite.
    links_dirty: dict[LinkCell, bool] = field(default_factory=dict)
    link_attrs_dirty: dict[LinkCell, bool] = field(default_factory=dict)
    # Per-attribute dirty flags.
    attrs_dirty: dict[str, bool] = field(default_factory=dict)
    fragment_attrs_dirty: dict[str, bool] = field(default_factory=dict)

    # Fragments that were appended in this session (used by the
    # object-manifest update logic to translate "local in old fragment"
    # references into "local 0 in new fragment").
    appended_fragments: list[int] = field(default_factory=list)

    # Whether the stored fragments are consecutive ranges covering the
    # vertex buffer, which is the only layout a rewrite preserves.
    tiled: bool = True
    # Rows the chunk held on disk, for the level's vertex_count.
    disk_rows: int = 0
    # Allocates ``n`` fresh row ids.
    new_ids: Callable[[int], npt.NDArray[np.int64]] | None = None
    # Called with ``(builder, cell)`` when a link cell is first decoded.
    on_links_loaded: Callable[[ChunkChangeBuilder, LinkCell], None] | None = None
    _id_counter: int = 0

    @classmethod
    def from_disk(
        cls,
        root: Group,
        level: int,
        chunk: ChunkCoords,
        *,
        new_ids: Callable[[int], npt.NDArray[np.int64]] | None = None,
    ) -> ChunkChangeBuilder:
        """Decode the chunk's vertices, fragments and attributes.

        Link arrays are *not* eagerly decoded -- :meth:`require_links`
        loads them the first time an edit touches them.
        """
        from zarr_vectors.constants import (
            FRAGMENT_ATTRIBUTES,
            VERTEX_ATTRIBUTES,
            VERTICES,
        )
        from zarr_vectors.core.arrays import (
            _resolve_attribute_layout,
            read_chunk_fragment_attributes,
            read_chunk_vertices,
            read_vertex_fragment_index,
        )
        from zarr_vectors.core.metadata import RootMetadata
        from zarr_vectors.core.store import get_resolution_level

        meta = RootMetadata.from_dict(root.attrs.to_dict())
        ndim = meta.sid_ndim
        level_group = get_resolution_level(root, level)

        try:
            vmeta = level_group.read_array_meta(VERTICES)
            vdtype = np.dtype(vmeta.get("dtype", "float32"))
        except DamagedDataError:
            raise
        except Exception:
            vdtype = np.dtype(np.float32)

        cc = tuple(int(c) for c in chunk)
        key = ".".join(str(c) for c in cc)
        try:
            groups = read_chunk_vertices(level_group, cc, dtype=vdtype, ndim=ndim)
        except Exception:
            if level_group.chunk_exists(VERTICES, key):
                raise
            groups = []  # the chunk doesn't exist yet

        builder = cls(
            level=level,
            chunk=cc,
            vertex_dtype=vdtype,
            vertex_ndim=ndim,
            vertex_groups=[g.astype(vdtype, copy=True) for g in groups],
            new_ids=new_ids,
        )
        builder.row_ids = [builder._ids(len(g)) for g in builder.vertex_groups]
        n_frag = len(groups)
        total = sum(len(g) for g in groups)
        builder.disk_rows = total
        if n_frag:
            fi = read_vertex_fragment_index(level_group, cc)
            raw = level_group.read_bytes(VERTICES, key)
            n_rows = len(raw) // (vdtype.itemsize * ndim)
            builder.tiled = fi.tiles(n_rows) and n_rows == total
            builder.disk_rows = n_rows

        if VERTEX_ATTRIBUTES in level_group:
            for name in level_group[VERTEX_ATTRIBUTES].children():
                path = f"{VERTEX_ATTRIBUTES}/{name}"
                dtype, ncols = _resolve_attribute_layout(level_group, path, None, None)
                raw = b""
                if level_group.chunk_exists(path, key):
                    raw = level_group.read_bytes(path, key)
                flat = np.frombuffer(raw, dtype=dtype)
                # The row width is what the bytes say when there are rows:
                # not every writer records it in the array's metadata.
                if builder.disk_rows and flat.size and flat.size % builder.disk_rows == 0:
                    ncols = flat.size // builder.disk_rows
                elif not builder.disk_rows and ncols == 1:
                    ncols = _width_elsewhere(level_group, path, dtype, vdtype, ndim)
                if flat.size == total * ncols:
                    buf = flat.reshape((total, ncols) if ncols > 1 else (total,))
                elif not flat.size:
                    buf = builder._fill(total, dtype, ncols)
                else:
                    raise EditError(
                        f"chunk {key} of {path} holds {flat.size} values for "
                        f"{total} vertex rows; it cannot be kept aligned"
                    )
                cuts = np.cumsum([len(g) for g in builder.vertex_groups])[:-1]
                builder.attr_groups[name] = (
                    [part.copy() for part in np.split(buf, cuts)] if n_frag else []
                )
                builder.attr_dtype[name] = dtype
                builder.attr_ncols[name] = ncols

        if FRAGMENT_ATTRIBUTES in level_group and n_frag:
            for name in level_group[FRAGMENT_ATTRIBUTES].children():
                path = f"{FRAGMENT_ATTRIBUTES}/{name}"
                if not level_group.chunk_exists(path, key):
                    continue
                ameta = level_group.read_array_meta(path)
                channels = ameta.get("channel_names")
                arr = read_chunk_fragment_attributes(
                    level_group, name, cc,
                    dtype=np.dtype(ameta.get("dtype", "float32")),
                    ncols=len(channels) if channels else 1,
                )
                arr = np.array(arr)
                if arr.shape[0] == n_frag:
                    builder.fragment_attrs[name] = arr
        return builder

    def _ids(self, n: int) -> npt.NDArray[np.int64]:
        if self.new_ids is not None:
            return self.new_ids(n)
        out = np.arange(self._id_counter, self._id_counter + n, dtype=np.int64)
        self._id_counter += n
        return out

    @staticmethod
    def _fill(n: int, dtype: np.dtype, ncols: int) -> npt.NDArray:
        shape = (n, ncols) if ncols > 1 else (n,)
        return np.full(shape, fill_for(dtype), dtype=dtype)

    def require_tiled(self) -> None:
        """Refuse to rewrite a chunk whose fragments are not plain ranges."""
        if not self.tiled:
            from zarr_vectors.exceptions import EditError
            raise EditError(
                f"level {self.level} chunk {self.chunk} has fragments that "
                f"share, reorder or skip vertex rows; vertex edits cannot "
                f"rewrite it without corrupting it. Rewrite the store from "
                f"source."
            )

    def require_attribute(
        self,
        root: Group,
        name: str,
    ) -> list[npt.NDArray]:
        """The fragment-aligned values of per-vertex attribute ``name``."""
        if name not in self.attr_groups:
            from zarr_vectors.exceptions import EditError
            raise EditError(
                f"level {self.level} has no vertex attribute {name!r} "
                f"(have {sorted(self.attr_groups)})"
            )
        return self.attr_groups[name]

    def attribute_rows(
        self, name: str, value: npt.ArrayLike, n: int,
    ) -> npt.NDArray:
        """``value`` as ``n`` rows of attribute ``name``."""
        from zarr_vectors.exceptions import EditError
        self.require_attribute(None, name)  # type: ignore[arg-type]
        ncols = self.attr_ncols[name]
        shape = (n, ncols) if ncols > 1 else (n,)
        arr = np.asarray(value, dtype=self.attr_dtype[name])
        if arr.size != int(np.prod(shape)):
            raise EditError(
                f"vertex attribute {name!r} needs {shape} values; got shape "
                f"{arr.shape}"
            )
        return arr.reshape(shape).copy()

    def require_links(
        self,
        root: Group,
        delta: int = 0,
        link_width: int = 2,
        offsets: Sequence[ChunkCoords] | None = None,
        *,
        level_group: Group | None = None,
    ) -> list[npt.NDArray[np.integer]]:
        """Lazily decode one ``links/<delta>/<offsets>/`` cell for this chunk.

        ``level_group`` is a handle on this builder's level to read through,
        one that has the cells prefetched when many are loaded.

        ``offsets`` names the array; ``None`` (default) is the all-zero
        intra one.  This chunk is always the cell -- i.e. the **source**
        chunk of every record decoded here.

        For the intra cell the result is padded to one group per vertex
        fragment: link rows there are chunk-local, so the edit engine
        indexes them per vertex fragment, and the on-disk table may hold
        fewer groups (e.g. a graph writer that consolidated every edge
        into one link fragment).  ``write_chunk_links`` does not require
        1:1 alignment -- the padding is internal bookkeeping.

        Other cells get no padding: their rows have no per-vertex-fragment
        meaning.  An absent one starts as a single empty group so callers
        have a group 0 to append into.
        """
        cell = link_cell(delta, offsets)
        if cell in self.link_groups:
            return self.link_groups[cell]

        from zarr_vectors.core.arrays import (
            _decode_link_cell,
            link_family_policy,
            links_has_perm,
        )
        from zarr_vectors.core.paths import intra_offsets
        from zarr_vectors.core.store import get_resolution_level

        if level_group is None:
            level_group = get_resolution_level(root, self.level)

        # The family group carries the policy every cell under it shares.
        # Absent means the family is this session's to create.
        policy = link_family_policy(level_group, delta)
        if policy is not None:
            link_width, _sid_ndim, directed, store = policy
        else:
            directed, store = False, "canonical"
        self.link_policy[cell] = (int(link_width), bool(directed), str(store))

        resolved = (
            intra_offsets(len(self.chunk), link_width)
            if cell[1] is None else cell[1]
        )
        # Physical width: links_has_perm is the single definition writer
        # and reader consult, so the decode never guesses.
        width = link_width + (
            1 if links_has_perm(
                resolved, delta=delta, directed=directed, store=store,
            ) else 0
        )
        groups = _decode_link_cell(
            level_group, self.chunk, delta=delta, offsets=resolved,
            dtype=np.int64, width=width, default=[],
        )
        decoded: list[npt.NDArray[np.integer]] = [
            np.array(g).reshape(-1, width) for g in groups
        ]
        attrs = self._load_link_attrs(level_group, delta, resolved, decoded)
        if cell[1] is None:
            target_len = max(1, len(self.vertex_groups))
        else:
            target_len = 1
        while len(decoded) < target_len:
            decoded.append(np.empty((0, width), dtype=np.int64))
            for name, rows in attrs.items():
                rows.append(rows_template(level_group, name, delta, resolved, 0))
        self.link_groups[cell] = decoded
        self.link_attrs[cell] = attrs
        if self.on_links_loaded is not None:
            self.on_links_loaded(self, cell)
        return decoded

    def _load_link_attrs(
        self,
        level_group: Group,
        delta: int,
        offsets: Sequence[ChunkCoords],
        groups: list[npt.NDArray[np.integer]],
    ) -> dict[str, list[npt.NDArray]]:
        """Every link attribute of this cell, cut like its link groups."""
        from zarr_vectors.constants import LINK_ATTRIBUTES
        from zarr_vectors.core.paths import (
            link_attributes_group_path,
            link_attributes_path,
        )

        out: dict[str, list[npt.NDArray]] = {}
        if not level_group.array_exists(LINK_ATTRIBUTES):
            return out
        key = ".".join(str(c) for c in self.chunk)
        counts = [len(g) for g in groups]
        for name in level_group[LINK_ATTRIBUTES].children():
            if not level_group.array_exists(link_attributes_group_path(name, delta)):
                continue
            template = rows_template(level_group, name, delta, offsets, 0)
            ncols = 1 if template.ndim == 1 else template.shape[1]
            path = link_attributes_path(name, delta, offsets)
            raw = b""
            if level_group.array_exists(path):
                try:
                    raw = level_group.read_bytes(path, key)
                except Exception:
                    if level_group.chunk_exists(path, key):
                        raise
            values = np.frombuffer(raw, dtype=template.dtype).copy()
            if sum(counts) and values.size and values.size % sum(counts) == 0:
                ncols = values.size // sum(counts)
            if ncols > 1:
                values = values.reshape(-1, ncols)
            if len(values) != sum(counts):
                values = self._fill(sum(counts), template.dtype, ncols)
            out[name] = list(np.split(values, np.cumsum(counts)[:-1])) if counts else []
        return out

    # ----- vertex mutations --------------------------------------------

    def _check_row(self, fragment: int, local: int) -> None:
        from zarr_vectors.exceptions import EditError
        self._check_fragment(fragment)
        size = len(self.vertex_groups[fragment])
        if local < 0 or local >= size:
            raise EditError(
                f"local row {local} out of range in fragment {fragment} "
                f"(size {size})"
            )

    def _check_fragment(self, fragment: int) -> None:
        if fragment < 0 or fragment >= len(self.vertex_groups):
            from zarr_vectors.exceptions import EditError
            raise EditError(
                f"fragment index {fragment} out of range for chunk "
                f"{self.chunk} (has {len(self.vertex_groups)} fragments)"
            )

    def flat_ids(self) -> npt.NDArray[np.int64]:
        """Row ids in chunk row order."""
        if not self.row_ids:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(self.row_ids)

    def start_of(self, fragment: int) -> int:
        """Chunk-local row index of the first row of ``fragment``."""
        return sum(len(g) for g in self.vertex_groups[:fragment])

    def fragment_of(self, row: int) -> tuple[int, int] | None:
        """``(fragment, local)`` of chunk-local row ``row``."""
        if row < 0:
            return None
        cursor = 0
        for f, group in enumerate(self.vertex_groups):
            if row < cursor + len(group):
                return f, row - cursor
            cursor += len(group)
        return None

    def rows(
        self, fragment: int, which: npt.ArrayLike | slice,
    ) -> tuple[npt.NDArray, dict[str, npt.NDArray], npt.NDArray[np.int64]]:
        """Copies of rows of ``fragment``: positions, attributes, ids."""
        return (
            self.vertex_groups[fragment][which].copy(),
            {n: v[fragment][which].copy() for n, v in self.attr_groups.items()},
            self.row_ids[fragment][which].copy(),
        )

    def set_fragment(
        self,
        fragment: int,
        rows: npt.NDArray,
        attrs: dict[str, npt.NDArray],
        ids: npt.NDArray[np.int64],
    ) -> None:
        """Replace every row of ``fragment``."""
        self._check_fragment(fragment)
        self.vertex_groups[fragment] = np.asarray(rows, dtype=self.vertex_dtype).reshape(
            -1, self.vertex_ndim,
        )
        self.row_ids[fragment] = np.asarray(ids, dtype=np.int64)
        self.vertices_dirty = True
        for name, groups in self.attr_groups.items():
            groups[fragment] = attrs[name]
            self.attrs_dirty[name] = True

    def insert_rows(
        self,
        fragment: int,
        at: int,
        rows: npt.NDArray,
        attrs: dict[str, npt.NDArray],
        ids: npt.NDArray[np.int64],
    ) -> None:
        """Insert rows before local row ``at`` of ``fragment``."""
        old_rows, old_attrs, old_ids = self.rows(fragment, slice(None))
        self.set_fragment(
            fragment,
            np.concatenate([old_rows[:at], rows, old_rows[at:]]),
            {n: np.concatenate([a[:at], attrs[n], a[at:]]) for n, a in old_attrs.items()},
            np.concatenate([old_ids[:at], ids, old_ids[at:]]),
        )

    def overwrite_vertex_row(
        self,
        fragment: int,
        local: int,
        new_pos: npt.NDArray[np.floating],
        *,
        new_attrs: dict[str, npt.NDArray] | None = None,
    ) -> None:
        """Overwrite one row of one existing fragment in place."""
        self.require_tiled()
        self._check_row(fragment, local)
        self.vertex_groups[fragment][local] = np.asarray(new_pos, dtype=self.vertex_dtype)
        self.vertices_dirty = True
        for name, value in (new_attrs or {}).items():
            self.require_attribute(None, name)  # type: ignore[arg-type]
            self.attr_groups[name][fragment][local] = np.asarray(
                value, dtype=self.attr_dtype[name],
            ).reshape(self.attr_groups[name][fragment].shape[1:])
            self.attrs_dirty[name] = True

    def append_fragment(
        self,
        rows: npt.NDArray[np.floating],
        *,
        attrs: dict[str, npt.ArrayLike] | None = None,
        ids: npt.NDArray[np.int64] | None = None,
        source_fragment: int | None = None,
    ) -> int:
        """Append a new fragment containing ``rows`` to the chunk.

        ``attrs`` gives per-vertex values; attributes it does not name are
        filled.  Per-fragment attributes are copied from
        ``source_fragment`` when given, filled otherwise.

        Returns the new fragment's index.
        """
        from zarr_vectors.exceptions import EditError
        self.require_tiled()
        new_idx = len(self.vertex_groups)
        arr = np.atleast_2d(np.asarray(rows, dtype=self.vertex_dtype))
        if arr.size == 0:
            arr = arr.reshape(0, self.vertex_ndim)
        if arr.shape[1] != self.vertex_ndim:
            raise EditError(
                f"new fragment row arity {arr.shape[1]} != ndim "
                f"{self.vertex_ndim}"
            )
        attrs = dict(attrs or {})
        values: dict[str, npt.NDArray] = {}
        for name, value in attrs.items():
            values[name] = self.attribute_rows(name, value, len(arr))
        for name in self.attr_groups:
            if name not in values:
                values[name] = self._fill(
                    len(arr), self.attr_dtype[name], self.attr_ncols[name],
                )
        self.vertex_groups.append(arr.copy())
        self.row_ids.append(self._ids(len(arr)) if ids is None else np.asarray(ids))
        self.vertices_dirty = True
        self.appended_fragments.append(new_idx)
        for name, groups in self.attr_groups.items():
            groups.append(values[name])
            self.attrs_dirty[name] = True
        for name, column in self.fragment_attrs.items():
            row = (
                column[source_fragment:source_fragment + 1]
                if source_fragment is not None and source_fragment < len(column)
                else np.full((1, *column.shape[1:]), fill_for(column.dtype), column.dtype)
            )
            self.fragment_attrs[name] = np.concatenate([column, row])
            self.fragment_attrs_dirty[name] = True
        # Keep one intra link group per vertex fragment.  Other cells hold
        # records indexed against other chunks, so a new vertex fragment
        # says nothing about their grouping.
        for cell, groups in self.link_groups.items():
            if cell[1] is not None:
                continue
            while len(groups) <= new_idx:
                groups.append(np.empty((0, groups[0].shape[1]), np.int64))
                for values_ in self.link_attrs.get(cell, {}).values():
                    values_.append(values_[0][:0])
                self.links_dirty[cell] = True
        return new_idx

    def drop_fragment_row(self, fragment: int, local: int) -> None:
        """Delete one row from one fragment.  Later rows shift down."""
        self.require_tiled()
        self._check_row(fragment, local)
        keep = np.arange(len(self.vertex_groups[fragment])) != local
        self.set_fragment(fragment, *self.rows(fragment, keep))

    # ----- link mutations ----------------------------------------------

    def _cell_groups(
        self, cell: LinkCell, fragment: int,
    ) -> list[npt.NDArray[np.integer]]:
        """Loaded row groups of ``cell``, with ``fragment`` bounds-checked."""
        from zarr_vectors.exceptions import EditError
        if cell not in self.link_groups:
            raise EditError(
                f"link cell delta={cell[0]} offsets={cell[1]} not loaded -- "
                f"call require_links first"
            )
        groups = self.link_groups[cell]
        if fragment < 0 or fragment >= len(groups):
            raise EditError(
                f"fragment {fragment} out of range for link cell "
                f"delta={cell[0]} offsets={cell[1]} ({len(groups)} groups)"
            )
        return groups

    def append_link_row(
        self,
        cell: LinkCell,
        fragment: int,
        row: npt.NDArray[np.integer],
        *,
        attrs: dict[str, npt.NDArray] | None = None,
    ) -> int:
        """Append a row to one row group of one link cell.

        Returns the new row index inside that group.  Link attributes not
        in ``attrs`` are filled.
        """
        groups = self._cell_groups(cell, fragment)
        arr = np.atleast_2d(np.asarray(row, dtype=np.int64))
        groups[fragment] = np.concatenate([groups[fragment], arr], axis=0)
        for name, values in self.link_attrs.get(cell, {}).items():
            group = values[fragment]
            new = None if attrs is None else attrs.get(name)
            if new is None:
                new = np.full((len(arr), *group.shape[1:]), fill_for(group.dtype), group.dtype)
            values[fragment] = np.concatenate(
                [group, np.asarray(new, group.dtype).reshape(len(arr), *group.shape[1:])],
            )
            self.link_attrs_dirty[cell] = True
        self.links_dirty[cell] = True
        return groups[fragment].shape[0] - 1

    def keep_link_rows(
        self, cell: LinkCell, fragment: int, keep: npt.NDArray[np.bool_],
    ) -> None:
        """Keep only the rows of one group that ``keep`` marks."""
        groups = self._cell_groups(cell, fragment)
        groups[fragment] = groups[fragment][keep]
        for values in self.link_attrs.get(cell, {}).values():
            values[fragment] = values[fragment][keep]
            self.link_attrs_dirty[cell] = True
        self.links_dirty[cell] = True

    def drop_link_row(self, cell: LinkCell, fragment: int, row: int) -> None:
        from zarr_vectors.exceptions import EditError
        groups = self._cell_groups(cell, fragment)
        if row < 0 or row >= groups[fragment].shape[0]:
            raise EditError(f"row {row} out of range in fragment {fragment}")
        self.keep_link_rows(cell, fragment, np.arange(len(groups[fragment])) != row)

    def overwrite_link_row(
        self,
        cell: LinkCell,
        fragment: int,
        row: int,
        new_row: npt.NDArray[np.integer],
    ) -> None:
        from zarr_vectors.exceptions import EditError
        groups = self._cell_groups(cell, fragment)
        if row < 0 or row >= groups[fragment].shape[0]:
            raise EditError(f"row {row} out of range in fragment {fragment}")
        groups[fragment][row] = np.asarray(new_row, dtype=groups[fragment].dtype)
        self.links_dirty[cell] = True

    # ----- introspection -----------------------------------------------

    def is_dirty(self) -> bool:
        """True iff anything in this chunk has been modified."""
        return (
            self.vertices_dirty
            or any(self.links_dirty.values())
            or any(self.link_attrs_dirty.values())
            or any(self.attrs_dirty.values())
            or any(self.fragment_attrs_dirty.values())
        )


def _width_elsewhere(level_group, path, dtype, vdtype, ndim) -> int:
    """Row width of a vertex attribute, read off any chunk that has rows."""
    for key in level_group.list_chunks(path):
        rows = len(level_group.read_bytes("vertices", key)) // (vdtype.itemsize * ndim)
        size = len(level_group.read_bytes(path, key)) // dtype.itemsize
        if rows and size and size % rows == 0:
            return size // rows
    return 1


def fill_for(dtype: np.dtype) -> object:
    """The value a new row gets for an attribute nothing was given for."""
    from zarr_vectors.core.arrays import _default_fill_value_for_dtype

    if np.dtype(dtype).kind == "b":
        return False
    return _default_fill_value_for_dtype(np.dtype(dtype))


def rows_template(
    level_group: Group,
    name: str,
    delta: int,
    offsets: Sequence[ChunkCoords],
    n: int,
) -> npt.NDArray:
    """``n`` filled rows shaped like link attribute ``name`` of ``delta``."""
    from zarr_vectors.core.paths import (
        link_attributes_group_path,
        link_attributes_path,
    )

    path = link_attributes_path(name, delta, offsets)
    if not level_group.array_exists(path):
        # A segment this attribute has not reached yet has the array's rows.
        path = link_attributes_group_path(name, delta)
    meta = level_group.read_array_meta(path) or {}
    dtype = np.dtype(meta.get("dtype", "float32"))
    row_shape = meta.get("row_shape")
    if row_shape is None:
        channels = meta.get("channel_names")
        row_shape = [len(channels)] if channels else []
    return np.full((n, *row_shape), fill_for(dtype), dtype=dtype)


@dataclass
class ManifestOp:
    """One pending edit to ``object_index/manifests``.

    ``new_manifest`` is the post-edit manifest (None for a delete which
    writes an empty manifest).  ``new_oid`` is set under atomic mode
    when a fresh OID is allocated; the original OID's manifest is
    preserved.
    """

    level: int
    object_id: int
    new_manifest: ObjectManifest | None
    new_oid: int | None = None  # atomic mode: append at this OID instead


@dataclass(frozen=True)
class OidPrefix:
    """Disjoint-OID-range allocator for cooperating editors.

    Two ``EditSession``s configured with the same modulus ``k`` and
    different residues ``r`` will never collide on atomic-OID
    allocation: each session emits new OIDs ``n`` such that
    ``n % k == r``.

    Constructors:

    - ``OidPrefix.from_name(name, k)`` — hash ``name`` to a residue
      ``r ∈ [0, k)``.  Useful when editors agree on the modulus and
      pick disjoint identifiers (e.g. ``"alice"`` / ``"bob"``).
    - ``OidPrefix(residue=r, modulus=k)`` — explicit residue.
    """

    residue: int
    modulus: int

    def __post_init__(self) -> None:
        if self.modulus <= 0:
            from zarr_vectors.exceptions import EditError
            raise EditError(
                f"OidPrefix.modulus must be > 0, got {self.modulus}"
            )
        if not (0 <= self.residue < self.modulus):
            from zarr_vectors.exceptions import EditError
            raise EditError(
                f"OidPrefix.residue must be in [0, {self.modulus}), "
                f"got {self.residue}"
            )

    @classmethod
    def from_name(cls, name: str, modulus: int) -> OidPrefix:
        """Stable hash of ``name`` modulo ``modulus``."""
        import hashlib
        digest = hashlib.sha256(name.encode("utf-8")).digest()
        residue = int.from_bytes(digest[:8], "little") % modulus
        return cls(residue=residue, modulus=modulus)

    def next_after(self, lower_bound: int) -> int:
        """Return the smallest OID ``n >= lower_bound`` with
        ``n % modulus == residue``."""
        r = lower_bound % self.modulus
        if r <= self.residue:
            return lower_bound + (self.residue - r)
        return lower_bound + (self.modulus - r) + self.residue


@dataclass
class VacuumReport:
    """Result of :func:`zarr_vectors.ops.vacuum.vacuum`.

    Vacuum is destructive: applying it invalidates external references
    to old OIDs unless the caller composes them through ``oid_remap``.
    """

    oid_remap: dict[int, int] = field(default_factory=dict)
    """``{old_oid: new_oid}`` after OID compaction.  Identity for OIDs
    that were already dense at the head of the table.
    """

    dropped_fragments_per_chunk: dict[tuple[int, ChunkCoords], list[int]] = field(
        default_factory=dict,
    )
    """``{(level, chunk_coords): [dropped_fragment_indices]}`` — empty
    this iteration (filled by the deferred tombstone-GC pass).
    """

    bytes_freed: int = 0
    """Aggregate bytes reclaimed by the vacuum pass.  Best-effort
    estimate based on the pre-vs-post ``object_index/manifests`` size
    and any chunk re-encodes."""

    def to_dict(self) -> dict:
        return {
            "oid_remap": {str(k): v for k, v in self.oid_remap.items()},
            "dropped_fragments_per_chunk": {
                f"{lv}/{'.'.join(str(c) for c in cc)}": list(v)
                for (lv, cc), v in self.dropped_fragments_per_chunk.items()
            },
            "bytes_freed": int(self.bytes_freed),
        }


@dataclass
class EditReport:
    """User-facing summary of what an :class:`EditSession` did.

    Returned by ``EditSession.__exit__`` (via ``ed.report``) and by every
    free-function edit so callers can audit, replay, or queue diffs.
    """

    touched_chunks: list[tuple[int, ChunkCoords]] = field(default_factory=list)
    """``[(level, chunk_coords), ...]`` for every chunk whose bytes
    were rewritten during the session.  Useful for partial-pyramid
    refresh and crash-recovery replay on non-transactional backends.
    """

    oid_remap: dict[int, int] = field(default_factory=dict)
    """``{old_oid: new_oid}`` for atomic edits that allocated a new
    OID.  Empty under ``atomic=False``.
    """

    dirty_pyramid_levels: list[int] = field(default_factory=list)
    """Resolution levels above the edited level that are now stale
    because they were *not* refreshed in this session (i.e. a
    downstream call to ``rebuild_pyramid_from_level`` is required).
    Empty when ``refresh_pyramid`` was ``"batch"`` or ``True``.
    """

    snapshot_id: str | None = None
    """icechunk snapshot id of the commit that flushed this session;
    ``None`` for non-transactional backends.
    """

    n_edits: int = 0
    """Total number of individual edits applied in the session."""

    oid_prefix: OidPrefix | None = None
    """The OID-prefix allocator used during this session (if any).
    ``None`` means atomic OIDs were appended at ``len(manifests)`` with
    no residue constraint.  ``merge_edit_reports`` cross-checks the
    prefix of each input to ensure their atomic OIDs cannot collide.
    """

    def to_dict(self) -> dict:
        """Return a JSON-serialisable view of the report."""
        return {
            "touched_chunks": [
                {"level": lv, "chunk": list(cc)}
                for lv, cc in self.touched_chunks
            ],
            "oid_remap": {str(k): v for k, v in self.oid_remap.items()},
            "dirty_pyramid_levels": list(self.dirty_pyramid_levels),
            "snapshot_id": self.snapshot_id,
            "n_edits": self.n_edits,
            "oid_prefix": (
                None if self.oid_prefix is None
                else {"residue": self.oid_prefix.residue,
                      "modulus": self.oid_prefix.modulus}
            ),
        }
