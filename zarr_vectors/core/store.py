"""Zarr Vectors store creation, opening, and management.

Naming: the format is **Zarr Vectors**.  ``zv`` is its short form, and the
one the wire format uses -- the ``zv_array`` discriminator on every array,
and the ``.zv`` store extension alongside the canonical
``.zarrvectors``.

All storage I/O routes through a :class:`zarr.abc.store.Store` wrapped
by the :class:`Group` abstraction in :mod:`zarr_vectors.core.group`.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

import zarr
from zarr.storage import LocalStore

if TYPE_CHECKING:
    from zarr.storage import StoreLike

    # Imported here as well as at runtime below: a type checker reads this
    # block top-down and has not reached the runtime import yet, so the
    # aliases underneath would otherwise name something undefined.
    from zarr_vectors.core.group import Group

    # What every ``read_*`` entry point accepts: a URL/path string, a
    # pre-built ``zarr.abc.store.Store``, or an already-open Group.  The
    # Group arm is what lets a caller hand in a handle whose caches are
    # already primed — see :func:`open_store` and
    # :mod:`zarr_vectors.core.aio`.
    ReadSource = StoreLike | Group

    # What every ``write_*`` entry point accepts: through
    # ``_create_or_open_store`` that is a path string, a Path, a
    # pre-built Store or an already-open Group.
    WriteTarget = StoreLike | Group

from zarr_vectors.constants import (
    CAP_DENSE_MANIFESTS,
    CAP_OCTREE_SHARDING,
    DEFAULT_AXES_NAMES,
    DEFAULT_BOUNDS_SIDE,
    FORMAT_VERSION,  # noqa: F401  (re-exported for callers)
    PARAMETRIC_GROUP,
    RESOLUTION_PREFIX,
    VALID_OOB_POLICIES,
    VERTICES,
)
from zarr_vectors.core._consolidated import drop_before_next_write, open_write_group
from zarr_vectors.core._damage import reading_metadata
from zarr_vectors.core._fork import renew_after_fork
from zarr_vectors.core.group import Group, check_octree_sharding
from zarr_vectors.core.metadata import (
    EDIT_PENDING_KEY,
    LevelMetadata,
    NgffAxis,
    ParametricTypeDef,
    RootMetadata,
    axes_with_unit,
    check_writable_version,
    deserialise_parametric_types,
    normalise_shard_shape,
    serialise_parametric_types,
    warn_if_unfinished,
)
from zarr_vectors.exceptions import ArrayError, MetadataError, StoreError

# ===================================================================
# Path / URL → Zarr store
# ===================================================================


def _resolve_local_path(path: StoreLike) -> Path:
    """Coerce a path-or-``file://``-URL to a local :class:`Path`.

    Only ``str`` and :class:`pathlib.Path` inputs are meaningful here;
    other ``StoreLike`` variants (``Store``, ``StorePath``, ``FSMap``,
    ``dict``) should be handled by the caller before reaching this
    helper and will raise :class:`TypeError`.
    """
    if isinstance(path, Path):
        return path
    if isinstance(path, str):
        if path.startswith("file://"):
            parsed = urlparse(path)
            p = unquote(parsed.path)
            if os.name == "nt" and len(p) > 2 and p[0] == "/" and p[2] == ":":
                p = p[1:]
            return Path(p)
        return Path(path)
    raise TypeError(
        f"_resolve_local_path expected str | Path, got {type(path).__name__}"
    )


def _detect_scheme(url: StoreLike) -> str:
    """Return the URL scheme of ``url`` lowercased; ``""`` for a
    non-string / non-URL input (pre-built ``Store`` / ``Path`` / etc.).

    Thin wrapper over :func:`zarr_vectors.core.backends.detect_scheme`
    (single source of truth) that tolerates the wider ``StoreLike`` type.
    """
    from zarr_vectors.core.backends import detect_scheme

    return detect_scheme(url) if isinstance(url, (str, Path)) else ""


def _make_obstore_zarr_store(
    url: str,
    *,
    mode: str = "r+",
    storage_options: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Build a :class:`zarr.storage.ObjectStore` for ``url`` via obstore.

    ``obstore.store.from_url`` does its own URL-scheme → service dispatch
    (S3 / GCS / Azure / HTTP / local / memory); we just wrap the result
    in Zarr's ``ObjectStore`` adapter.  ``storage_options`` are forwarded
    verbatim (e.g. ``access_key_id`` / ``region`` / ``skip_signature``).
    """
    try:
        from zarr.storage import ObjectStore
    except ImportError as e:
        raise StoreError(
            f"backend='obstore' requires zarr>=3 (have {zarr.__version__})"
        ) from e
    try:
        import obstore
    except ImportError as e:
        raise StoreError(
            "obstore is not installed. Install: pip install zarr-vectors[obstore]"
        ) from e

    url = str(url)
    if url.lower().startswith("gcs://"):  # obstore spells it gs://
        url = "gs://" + url[len("gcs://"):]
    obs = obstore.store.from_url(url, **(storage_options or {}))
    return ObjectStore(obs, read_only=(mode == "r")), None


def _make_fsspec_zarr_store(
    url: str,
    *,
    mode: str = "r+",
    storage_options: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Build a :class:`zarr.storage.FsspecStore` for ``url``.

    ``storage_options`` are forwarded to the underlying fsspec
    filesystem (e.g. ``key`` / ``secret`` for s3fs, ``token`` for gcsfs,
    ``anon=True`` for public buckets).
    """
    try:
        from zarr.storage import FsspecStore
    except ImportError as e:
        raise StoreError(
            f"backend='fsspec' requires zarr>=3 (have {zarr.__version__})"
        ) from e
    if _detect_scheme(url) in ("", "file"):
        # fsspec does not create parent directories unless asked to.
        storage_options = {"auto_mkdir": True, **(storage_options or {})}
    return (
        FsspecStore.from_url(
            str(url),
            storage_options=(storage_options or None),
            read_only=(mode == "r"),
        ),
        None,
    )


def _reject_unused_backend_kwargs(
    kwargs: dict[str, Any], *, backend: str,
) -> None:
    """Raise ``TypeError`` for loose kwargs a backend that takes no options
    would silently drop.  Explicit ``storage_options=`` is never rejected."""
    if not kwargs:
        return
    names = ", ".join(repr(k) for k in sorted(kwargs))
    raise TypeError(
        f"unexpected keyword argument(s) {names}: the {backend!r} backend "
        f"takes no backend options, so these would be silently ignored. "
        f"If you meant a store option, pass storage_options={{...}}; if you "
        f"meant a zarr-vectors argument, check its spelling against the "
        f"function signature."
    )


def _make_zarr_store_with_session(
    path: StoreLike,
    *,
    mode: str = "r+",
    backend: str | None = None,
    storage_options: dict[str, Any] | None = None,
    **backend_kwargs: Any,
) -> tuple[Any, Any]:
    """Construct a Zarr store for ``path``.

    Returns ``(store, session)`` where ``session`` is non-``None`` only
    for transactional backends (currently just ``icechunk``).  The
    session must be kept alive for the lifetime of the store and is
    flushed via :func:`commit`.

    ``storage_options`` (merged with any loose ``**backend_kwargs`` for
    back-compat) are forwarded verbatim to the underlying store
    constructor — fsspec ``storage_options``, obstore ``from_url`` kwargs,
    or icechunk ``*_storage`` kwargs.

    The three branches that cannot use options at all — a pre-built
    store, a pre-built obstore object, and ``local`` — raise
    :class:`TypeError` on loose ``**backend_kwargs`` rather than
    discarding them.  Explicit ``storage_options=`` is always accepted,
    including there: a caller passing one options dict across several
    backends means it, whereas a loose keyword that fits nothing is a
    misspelling.  The remote backends stay permissive because their
    constructors are genuinely open-ended.

    Dispatch order:

    1. Pre-built :class:`zarr.abc.store.Store` → pass through (honoring
       ``mode="r"`` via ``with_read_only``).
    2. Pre-built :class:`obstore.store.ObjectStore` → wrap in Zarr's
       ``ObjectStore``.
    3. ``backend="icechunk"`` → transactional session (explicit only).
    4. Otherwise resolve the backend name via ``resolve_backend_name``
       (explicit kwarg → ``ZARR_VECTORS_BACKEND`` env → URL-scheme) and
       build ``LocalStore`` / obstore ``ObjectStore`` / ``FsspecStore``.
       An explicit ``backend=`` is honored for **every** scheme,
       including local/``file://``.
    """
    from zarr.abc.store import Store as _ZStore

    opts = {**(storage_options or {}), **backend_kwargs}

    # 1. Pre-built Zarr store: pass through.
    if isinstance(path, _ZStore):
        # Nothing here can act on options -- the store is already built.
        _reject_unused_backend_kwargs(backend_kwargs, backend="pre-built store")
        if mode == "r" and not path.read_only and hasattr(path, "with_read_only"):
            path = path.with_read_only(True)
        if type(path).__module__.startswith("icechunk"):
            from zarr_vectors.core.backends.icechunk_backend import tolerant_store

            path = tolerant_store(path)
        return path, None

    # 2. Pre-built obstore object: wrap in ObjectStore.
    try:
        import obstore.store as _obs_store_mod
    except ImportError:
        _obs_store_mod = None
    if _obs_store_mod is not None and isinstance(path, _obs_store_mod.ObjectStore):
        from zarr.storage import ObjectStore as _ZarrObjStore

        _reject_unused_backend_kwargs(
            backend_kwargs, backend="pre-built obstore store",
        )
        return _ZarrObjStore(path, read_only=(mode == "r")), None

    # 3. icechunk — transactional, explicit only.
    if backend == "icechunk":
        from zarr_vectors.core.backends.icechunk_backend import (
            make_icechunk_session,
        )

        return make_icechunk_session(str(path), mode=mode, **opts)

    # Remaining supported StoreLike variants are `str` (URL/path) and
    # `Path`.  `StorePath`, `FSMap`, `dict[str, Buffer]` aren't routed here.
    if not isinstance(path, (str, Path)):
        raise StoreError(
            f"Unsupported StoreLike variant for backend dispatch: "
            f"{type(path).__name__}. Pass a URL string, a pathlib.Path, "
            f"or a pre-built zarr.abc.store.Store / obstore.store.ObjectStore."
        )

    # 4. Resolve the backend name (explicit → env → scheme) uniformly, so
    #    an explicit backend= is honored even for local/file:// paths.
    from zarr_vectors.core.backends import resolve_backend_name

    name = resolve_backend_name(str(path), backend)
    if name == "local":
        # ``LocalStore`` takes a path and nothing else, so ``opts`` is
        # dropped here. That silent drop is the whole bug: a store-level
        # argument with no parameter to land in was collected by
        # ``**backend_kwargs``, carried this far, and discarded.
        _reject_unused_backend_kwargs(backend_kwargs, backend="local")
        from zarr_vectors.core.backends import detect_scheme

        scheme = detect_scheme(str(path))
        if scheme not in ("", "file"):
            raise StoreError(
                f"the local backend cannot open {path!r}: it has the scheme "
                f"{scheme!r}, not a filesystem path"
            )
        return LocalStore(_resolve_local_path(path)), None
    if name == "obstore":
        return _make_obstore_zarr_store(str(path), mode=mode, storage_options=opts)
    if name == "fsspec":
        return _make_fsspec_zarr_store(str(path), mode=mode, storage_options=opts)
    raise StoreError(f"Unknown backend: {name!r}")


def _make_zarr_store(
    path: str | Path,
    *,
    backend: str | None = None,
    storage_options: dict[str, Any] | None = None,
    **backend_kwargs: Any,
) -> Any:
    """Back-compat wrapper that discards the session.

    Existing call sites that don't care about transactional backends
    can keep calling this; callers that need to keep a session alive
    (``create_store``, ``open_store``) use
    :func:`_make_zarr_store_with_session` directly.
    """
    store, _ = _make_zarr_store_with_session(
        path, backend=backend, storage_options=storage_options, **backend_kwargs,
    )
    return store


# ===================================================================
# Emptiness probes: nothing is created over keys that are already there
# ===================================================================


def _prefix_is_empty(store: Any) -> bool:
    """Whether ``store`` holds no key under its prefix.

    A store that cannot list is asked for the two root metadata keys.
    """
    from zarr_vectors.core._zarr_compat import default_buffer_prototype, sync

    async def probe() -> bool:
        if store.supports_listing:
            async for _key in store.list_prefix(""):
                return False
            return True
        prototype = default_buffer_prototype()
        for key in ("zarr.json", ".zgroup"):
            if await store.get(key, prototype) is not None:
                return False
        return True

    return sync(probe())


def _local_target(path: Any, backend: str | None) -> Path | None:
    """The directory ``path`` names on the local filesystem, else ``None``."""
    from zarr.abc.store import Store as _ZStore

    if (
        backend == "icechunk"
        or isinstance(path, _ZStore)
        or not isinstance(path, (str, Path))
        or _detect_scheme(path) not in {"", "file"}
    ):
        return None
    return _resolve_local_path(path)


def _target_is_empty(
    path: StoreLike,
    *,
    backend: str | None = None,
    storage_options: dict[str, Any] | None = None,
    **backend_kwargs: Any,
) -> bool:
    """Whether there is nothing at ``path``, so a store may be created there.

    Errors reaching the target propagate: an unreadable location is not
    an empty one.
    """
    local_root = _local_target(path, backend)
    if local_root is not None:
        if not local_root.exists():
            return True
        if not local_root.is_dir():
            raise StoreError(f"{local_root} exists and is not a directory")
        return not any(local_root.iterdir())
    try:
        store, _session = _make_zarr_store_with_session(
            path, mode="r", backend=backend,
            storage_options=storage_options, **backend_kwargs,
        )
    except StoreError:
        if backend != "icechunk":
            raise
        return True  # no repository there yet
    return _prefix_is_empty(store)


# ===================================================================
# FsGroup — backwards-compatible shim
# ===================================================================


class FsGroup(Group):
    """Backwards-compatible subclass of :class:`Group` rooted at a local path.

    .. deprecated::
        Direct use of ``FsGroup`` is deprecated.  New code should call
        :func:`create_store` / :func:`open_store`.

    Args:
        path: Filesystem path or :class:`pathlib.Path`.  A ``file://``
            URL is also accepted.
        create: If True, create the directory if it does not already
            exist.  If False, raise :class:`StoreError` if the directory
            is missing (matching the legacy behaviour).
    """

    def __init__(self, path: str | Path, *, create: bool = False) -> None:
        root = _resolve_local_path(path)
        if create:
            root.mkdir(parents=True, exist_ok=True)
        elif not root.is_dir():
            raise StoreError(f"Store path does not exist: {root}")
        store = LocalStore(root)
        # Use mode="a" so the store is read-write but does not clobber
        # any existing root group.
        zg = open_write_group(store, mode="a", zarr_format=3)
        super().__init__(zg)


# ===================================================================
# Store API
# ===================================================================


def create_store(
    path: StoreLike,
    *,
    bounds: tuple[list[float], list[float]] | None = None,
    chunk_shape: tuple[float, ...] | None = None,
    axes: list[NgffAxis] | None = None,
    geometry_types: list[str] | None = None,
    crs: dict[str, Any] | None = None,
    ndim: int | None = None,
    vertex_dtype: str = "float32",
    vertex_encoding: str = "raw",
    compressor: Any = None,
    links_convention: str | None = None,
    object_index_convention: str | None = None,
    cross_chunk_strategy: str | None = None,
    cross_level_depth: int | None = None,
    cross_level_storage: str | None = None,
    reduction_factor: int | None = None,
    base_bin_shape: tuple[float, ...] | None = None,
    format_capabilities: list[str] | None = None,
    attribute_specs: dict[str, dict[str, Any]] | None = None,
    shard_shape: int | Sequence[int] | None = None,
    octree_sharding: dict[str, Any] | None = None,
    manifest_layout: str | None = None,
    manifest_block_dtype: str | None = None,
    name: str | None = None,
    unit: str | None = None,
    backend: str | None = None,
    storage_options: dict[str, Any] | None = None,
    overwrite: bool = False,
    **backend_kwargs: Any,
) -> Group:
    """Create a new ZV store.

    ``create_store(path)`` produces a structurally valid "warm" shell:
    root group with format markers + default ``bounds``, a
    ``0/`` sub-group, and the empty ragged-vertex pair
    ``0/vertices/`` + ``0/vertex_fragments/``.

    ``bounds`` is **mandatory** for every ZV store; when the caller does
    not pass one, the default ``([0,...,0], [128,...,128])`` is stamped
    (using ``ndim`` if given, otherwise inferred from ``axes`` /
    ``chunk_shape`` / ``bounds``, defaulting to 3D).  Subsequent writes
    must fit within these bounds unless the caller passes
    ``out_of_bounds="expand"`` (which grows the bounds in-place) or
    calls :func:`set_bounds` first.

    The ``/parametric`` sub-group is **not** created here; it is created
    lazily on first use via :func:`get_parametric_group`.

    Args:
        path: URL or filesystem path for the new store.
        bounds: ``(min_corner, max_corner)``.  When omitted, defaults to
            ``([0]*ndim, [128]*ndim)``.
        chunk_shape: Spatial chunk size per dimension.  When omitted,
            defaults to a single chunk covering ``bounds``.
        axes: OME-Zarr-style axes list.  When omitted, generated from
            :data:`DEFAULT_AXES_NAMES`.
        geometry_types: List of geometry types the store will contain.
            Defaults to ``[]``.
        crs: Coordinate reference system as a PROJJSON object, stored
            as the root's ``proj:projjson`` (the proj convention).
        ndim: Number of spatial index dimensions.  Useful when no other
            ndim-bearing kwarg is supplied (``axes`` / ``bounds`` /
            ``chunk_shape``).  Defaults to 3.
        vertex_dtype: dtype for the level-0 vertices array.
        vertex_encoding: ``"raw"`` or ``"draco"``.
        compressor: Codec pipeline for the warm-created
            ``vertices``/``vertex_fragments`` arrays — and therefore for
            the life of the store, since a chunk array's codecs are fixed
            at creation and every later ``create_vertices_array`` reuses
            the existing array.  ``None`` (default) stores raw.  See
            :func:`zarr_vectors.encoding.compression.resolve_compressor`
            for accepted values (``"zstd"``, ``"blosc"``, or a codec list).
            Writers that create their own arrays (links, attributes) still
            need the same compressor passed to their own write session.
        links_convention: How edges are encoded
            (``"explicit"`` / ``"implicit_sequential"`` /
            ``"implicit_sequential_with_branches"``).  When omitted the
            store has no convention stamped at create time; the first
            type writer (``write_graph``, ``write_polyline``, ...)
            fills it in via ``_ensure_root_metadata_for_write``.
        object_index_convention: How ``object_index/`` is encoded
            (``"standard"`` / ``"identity"``).  Same lazy-fill rule as
            ``links_convention``.
        cross_chunk_strategy: Cross-chunk connectivity strategy
            (``"boundary_deduplication"`` / ``"explicit_links"`` /
            ``"both"``).  Lazy-filled by type writers.
        cross_level_depth: Maximum ``|delta|`` materialised by
            ``build_pyramid``.  ``0`` disables cross-level link
            arrays.
        cross_level_storage: ``"none"`` / ``"implicit"`` /
            ``"explicit"`` — see
            :data:`zarr_vectors.constants.VALID_XLEVEL_STORAGE`.
        reduction_factor: Default vertex-count fold per pyramid step.
        base_bin_shape: Level-0 supervoxel bin edge lengths.  When
            omitted, defaults to ``chunk_shape`` (one bin per chunk).
        format_capabilities: Optional capability tokens to stamp on
            the root.  See :mod:`zarr_vectors.constants` ``CAP_*``.
        attribute_specs: What the store declares its attributes to be,
            by scope -- ``{"vertex": {name: {...}}, "object": ...,
            "link": ...}``.  Optional and additive; a reader that does
            not know about it is unaffected.  Declaring an attribute does
            not create it.
        shard_shape: Cells per shard per axis, or ``None`` (the default)
            for one storage object per cell.  An ``int`` broadcasts to
            every axis; a per-axis sequence must have one entry per
            spatial dimension.

            Recorded on the root, which is what makes it reach the arrays
            nobody passes it to -- an attribute array or links segment
            allocated on first write, in a worker that never saw this
            call.  Per-call ``shard_shape=`` on a writer reaches only the
            arrays that writer creates, which is how a store ends up
            sharded in some arrays and flat in the rest.

            The units are grid cells, not coordinates, so one declaration
            stays meaningful at every level of a pyramid even though
            their grids differ.  It is a writer default rather than a
            claim about what is on disk: each array's own ``zarr.json``
            remains the truth about that array.
        octree_sharding: Mark the store octree: its sharded per-chunk
            arrays use zarr-octree's ``zarr_octree_sharding`` codec with
            this configuration (``{}`` for its defaults) instead of
            ``sharding_indexed``.  Needs ``shard_shape`` and the
            zarr-octree package, both checked here, before the store
            exists.  ``None`` (the default) writes nothing.  See
            :func:`zarr_vectors.sharding.set_octree` to convert.
        manifest_layout: ``"dense"`` to write object indexes as
            fixed-width integer arrays (``manifest_spans`` +
            ``manifest_blocks``) rather than one vlen blob per object;
            ``None`` or ``"vlen"`` (the default) for blobs. Recorded on
            the root as the default for every index created later; an
            index that exists keeps its layout. See
            :mod:`zarr_vectors.core.dense_manifests`.
        manifest_block_dtype: ``"int32"`` to create dense indexes'
            ``manifest_blocks`` as int32, which halves the bytes a chunk
            decodes to (stored, under zstd, a few percent less), for a
            store whose chunk coordinates and fragment indices all fit
            in it; ``None`` or ``"int64"`` (the default) for int64.
            Recorded on the root as the default for every dense index
            created later (``block_dtype=`` on a writer overrides it); an
            index keeps the dtype it was created with, and every write
            into an int32 one raises :class:`ArrayError` on a value that
            does not fit rather than wrapping it. Spans and ids stay
            int64, and every reader returns int64.
        name: Human-readable store name, recorded on the RFC 8 ``ome``
            node so an OME collection can present it.  Defaults to the
            store path's last segment with its extension stripped.  Not an
            identifier: a collection referencing this store supplies its
            own name for the node, which is what addresses it there.
        unit: What vertex coordinates are measured in -- an NGFF space
            unit such as ``"micrometer"``.  Declared on every space axis
            (``axes`` as given, or the generated defaults), so it is
            recorded in the root ``zarr_vectors.axes`` and written into the
            ``world`` coordinate system of the root ``ome`` scene.
            ``None`` (the default) declares nothing and writes exactly
            what a store created without it always has: a unit is a
            claim, and a store that does not know one must not make it.
            Raises :class:`MetadataError` for a non-NGFF spelling or a
            conflict with a unit already on ``axes``; see
            :func:`zarr_vectors.core.metadata.axes_with_unit`.
        backend: Force a particular backend (``"local"`` / ``"icechunk"``).
        **backend_kwargs: Forwarded to the backend constructor.  A
            backend that takes no options -- ``local``, or a store you
            built yourself -- raises :class:`TypeError` rather than
            discarding them, so a misspelled parameter fails here instead
            of being silently ignored.  Structured ``storage_options=``
            is always accepted.
        overwrite: Delete whatever is under ``path`` (the directory, or
            the store's own key prefix) before creating.  Without it,
            anything already there -- a store or unrelated keys -- is an
            error.

    Returns:
        The root :class:`Group`.

    Raises:
        StoreError: If something already exists at ``path``.
        MetadataError: If kwargs are inconsistent (mismatched ndim).
    """
    resolved_ndim = _resolve_ndim(
        ndim=ndim, axes=axes, chunk_shape=chunk_shape, bounds=bounds,
    )
    # Checked here rather than at first use: a bad shape should fail at
    # the call that declared it, not inside whichever worker later
    # allocates an array from the declaration.
    try:
        normalise_shard_shape(shard_shape, resolved_ndim)
    except ValueError as exc:
        raise MetadataError(f"Invalid shard_shape: {exc}") from exc
    if octree_sharding is not None:
        # Likewise the octree marker, and before the store exists: checked
        # only where an array is allocated, a typo or a node without
        # zarr-octree left a marked, empty store behind for every later
        # attempt to trip over.
        if shard_shape is None:
            raise MetadataError(
                "octree_sharding needs shard_shape: the octree groups the "
                "cells of a shard, so the store must be sharded"
            )
        octree_sharding = check_octree_sharding(octree_sharding, resolved_ndim)
    if axes is None:
        if resolved_ndim > len(DEFAULT_AXES_NAMES):
            raise MetadataError(
                f"Cannot auto-generate axes for ndim={resolved_ndim}; "
                f"pass an explicit `axes` kwarg."
            )
        axes = [
            {"name": n, "type": "space"}
            for n in DEFAULT_AXES_NAMES[:resolved_ndim]
        ]
    if unit is not None:
        axes = axes_with_unit(axes, unit)
    if bounds is None:
        bounds = (
            [0.0] * resolved_ndim,
            [DEFAULT_BOUNDS_SIDE] * resolved_ndim,
        )
    if chunk_shape is None:
        chunk_shape = tuple(
            float(hi - lo) for lo, hi in zip(bounds[0], bounds[1])
        )
    if geometry_types is None:
        geometry_types = []
    if base_bin_shape is not None:
        # Before anything touches disk.
        from zarr_vectors.core.metadata import check_bin_shape_tiles_chunk
        check_bin_shape_tiles_chunk(
            chunk_shape, base_bin_shape, name="base_bin_shape",
        )

    local_root = _local_target(path, backend)
    if local_root is not None:
        if not overwrite and not _target_is_empty(local_root):
            raise StoreError(f"Store already exists at {local_root}")
        local_root.mkdir(parents=True, exist_ok=True)

    try:
        store, session = _make_zarr_store_with_session(
            path, mode="w", backend=backend,
            storage_options=storage_options, **backend_kwargs,
        )
    except StoreError:
        if backend != "icechunk":
            raise
        # The repository exists; whether it holds anything is checked below.
        store, session = _make_zarr_store_with_session(
            path, mode="r+", backend=backend,
            storage_options=storage_options, **backend_kwargs,
        )
    if session is not None:
        store._zv_icechunk_session = session
    if overwrite:
        from zarr_vectors.core._zarr_compat import sync

        sync(store.delete_dir(""))
        if local_root is not None:
            local_root.mkdir(parents=True, exist_ok=True)
    elif not _prefix_is_empty(store):
        raise StoreError(
            f"something already exists at {path}; pass overwrite=True to "
            f"delete it, or open the store with open_store()"
        )
    zg = zarr.open_group(store, mode="a", zarr_format=3)
    root = FsGroup.__new__(FsGroup) if isinstance(store, LocalStore) else Group.__new__(Group)
    root._zarr = zg

    _write_root_attrs(
        root,
        chunk_shape=chunk_shape,
        bounds=bounds,
        axes=axes,
        geometry_types=geometry_types,
        crs=crs,
        links_convention=links_convention,
        object_index_convention=object_index_convention,
        cross_chunk_strategy=cross_chunk_strategy,
        cross_level_depth=cross_level_depth,
        cross_level_storage=cross_level_storage,
        reduction_factor=reduction_factor,
        base_bin_shape=base_bin_shape,
        format_capabilities=format_capabilities,
        attribute_specs=attribute_specs,
        shard_shape=shard_shape,
        octree_sharding=octree_sharding,
        manifest_layout=manifest_layout,
        manifest_block_dtype=manifest_block_dtype,
        name=name,
    )

    # 0/ + empty vertices pair — the "warm" payload.
    level0 = create_resolution_level(
        root, 0,
        LevelMetadata(
            level=0,
            vertex_count=0,
            arrays_present=[VERTICES],
        ),
    )
    # Defer import: arrays.py imports from store.py (FsGroup).
    from zarr_vectors.core.arrays import create_vertices_array
    # The warm create fixes the vertices/vertex_fragments codec pipeline for
    # the life of the store: every later create_vertices_array short-circuits
    # on the existing array, so a compressor passed only to a downstream
    # writer would silently never reach the largest arrays in the store.  Open
    # the codec session here, or not at all.
    if compressor:
        with level0.chunk_array_codecs(compressor):
            create_vertices_array(
                level0, dtype=vertex_dtype, encoding=vertex_encoding,
            )
    else:
        create_vertices_array(
            level0, dtype=vertex_dtype, encoding=vertex_encoding,
        )
    return root


def _resolve_ndim(
    *,
    ndim: int | None,
    axes: list[dict[str, str]] | None,
    chunk_shape: tuple[float, ...] | None,
    bounds: tuple[list[float], list[float]] | None,
) -> int:
    """Resolve a single ``sid_ndim`` from the kwargs that bear it.

    Mismatched values raise.  ``None`` falls back to 3D.
    """
    candidates: list[tuple[str, int]] = []
    if ndim is not None:
        candidates.append(("ndim", ndim))
    if axes is not None:
        candidates.append(("axes", len(axes)))
    if chunk_shape is not None:
        candidates.append(("chunk_shape", len(chunk_shape)))
    if bounds is not None:
        candidates.append(("bounds[0]", len(bounds[0])))
        candidates.append(("bounds[1]", len(bounds[1])))
    if not candidates:
        return 3
    base_name, base = candidates[0]
    for name, value in candidates[1:]:
        if value != base:
            raise MetadataError(
                f"Inconsistent dimensionality: {base_name}={base}, "
                f"{name}={value}"
            )
    return base


def _write_root_attrs(
    root: Group,
    *,
    chunk_shape: tuple[float, ...],
    bounds: tuple[list[float], list[float]],
    axes: list[dict[str, str]],
    geometry_types: list[str],
    crs: dict[str, Any] | None = None,
    links_convention: str | None = None,
    object_index_convention: str | None = None,
    cross_chunk_strategy: str | None = None,
    cross_level_depth: int | None = None,
    cross_level_storage: str | None = None,
    reduction_factor: int | None = None,
    base_bin_shape: tuple[float, ...] | None = None,
    format_capabilities: list[str] | None = None,
    attribute_specs: dict[str, dict[str, Any]] | None = None,
    shard_shape: int | Sequence[int] | None = None,
    octree_sharding: dict[str, Any] | None = None,
    manifest_layout: str | None = None,
    manifest_block_dtype: str | None = None,
    name: str | None = None,
) -> None:
    """Write the root ``zarr_vectors`` object (axes included), the
    multiscales-convention ``multiscales`` block (level 0 only; levels are
    added as the pyramid grows), ``proj:projjson`` when there is a CRS,
    and ``zarr_conventions`` registering all of them.

    Also writes the RFC 8 ``ome`` node (0.9.2+), which is what lets an OME
    collection elsewhere name this store by path.  It is additive and
    derived: nothing in this package reads it, and every field it carries
    is a restatement of one of the two blocks above.  See
    :mod:`zarr_vectors.core.ome`.

    Used by :func:`create_store` (initial) and helpers that update
    structural fields after create (e.g. :func:`set_bounds`).
    """
    full_attrs = root.attrs.to_dict()
    existing = full_attrs.get("zarr_vectors", {})
    zv: dict[str, Any] = dict(existing)
    zv["kind"] = "root"
    zv["zv_version"] = FORMAT_VERSION
    zv["axes"] = [dict(a) for a in axes]
    zv.pop("crs", None)  # pre-0.10 location; the CRS is proj's now
    if format_capabilities is not None:
        zv["format_capabilities"] = list(format_capabilities)
    else:
        zv.setdefault("format_capabilities", list(zv.get("format_capabilities") or []))
    zv["chunk_shape"] = list(chunk_shape)
    zv["bounds"] = [list(bounds[0]), list(bounds[1])]
    zv["geometry_types"] = list(geometry_types)
    if links_convention is not None:
        zv["links_convention"] = links_convention
    if object_index_convention is not None:
        zv["object_index_convention"] = object_index_convention
    if cross_chunk_strategy is not None:
        zv["cross_chunk_strategy"] = cross_chunk_strategy
    if cross_level_depth is not None:
        zv["cross_level_depth"] = int(cross_level_depth)
    if cross_level_storage is not None:
        zv["cross_level_storage"] = cross_level_storage
    if reduction_factor is not None:
        zv["reduction_factor"] = int(reduction_factor)
    if base_bin_shape is not None:
        zv["base_bin_shape"] = list(base_bin_shape)
    if shard_shape is not None:
        # Verbatim: the scalar form is what a reader looks for, and the
        # value is cells-per-shard, which is meaningful against any grid.
        zv["shard_shape"] = (
            int(shard_shape) if isinstance(shard_shape, int)
            else [int(x) for x in shard_shape]
        )
    if octree_sharding is not None:  # create_store has checked shard_shape
        zv["octree_sharding"] = dict(octree_sharding)
        caps = list(zv.get("format_capabilities") or [])
        if CAP_OCTREE_SHARDING not in caps:
            zv["format_capabilities"] = [*caps, CAP_OCTREE_SHARDING]
    if manifest_layout not in (None, "vlen", "dense"):
        raise MetadataError(
            f"manifest_layout={manifest_layout!r}; expected 'vlen' or 'dense'"
        )
    if manifest_layout == "dense":
        # Absent means vlen, so only the non-default value is written and
        # a store that never asks carries no key.
        zv["manifest_layout"] = "dense"
        caps = list(zv.get("format_capabilities") or [])
        if CAP_DENSE_MANIFESTS not in caps:
            zv["format_capabilities"] = [*caps, CAP_DENSE_MANIFESTS]
    if manifest_block_dtype not in (None, "int64", "int32"):
        raise MetadataError(
            f"manifest_block_dtype={manifest_block_dtype!r}; expected 'int64' or 'int32'"
        )
    if manifest_block_dtype == "int32":
        # Absent means int64, as absent manifest_layout means vlen. No
        # capability: every reader already widens the blocks to int64.
        zv["manifest_block_dtype"] = "int32"
    if attribute_specs:
        # Only non-empty scopes, so a store that declares nothing carries
        # no key at all rather than three empty dicts.
        declared = {
            scope: dict(named)
            for scope, named in attribute_specs.items() if named
        }
        if declared:
            zv["attribute_specs"] = declared

    # Multiscales convention block, seeded with level 0; the multiscale
    # module adds an entry per level as the pyramid grows.  Kept as it is
    # when the store already has one (a structural update after create).
    from zarr_vectors.core.multiscale import empty_multiscales

    existing_ms = full_attrs.get("multiscales")
    multiscales = (
        dict(existing_ms) if isinstance(existing_ms, dict) and existing_ms.get("layout")
        else empty_multiscales()
    )

    # RFC 8 node.  At create time no level group exists yet, so ``nodes``
    # is empty for as long as it takes ``create_store`` to make level 0 --
    # which then refreshes this block.  Every store that finished being
    # created has at least one level.
    from zarr_vectors.core.ome import (
        OME_ATTRS_KEY,
        build_root_node,
        derive_store_name,
        read_root_node,
    )
    ome_name = (
        name
        or (read_root_node(full_attrs) or {}).get("name")
        or derive_store_name(root.url)
    )
    ome = build_root_node(
        name=ome_name, axes=list(axes), levels=list_resolution_levels(root),
    )

    from zarr_vectors.core import convention as zvc

    if crs is not None and not isinstance(crs, dict):
        raise MetadataError(
            f"crs must be a PROJJSON object (a dict), got {type(crs).__name__}"
        )
    crs_value = crs if crs is not None else full_attrs.get(zvc.PROJ_PROJJSON_KEY)
    extra = (zvc.MULTISCALES_CMO,) + ((zvc.PROJ_CMO,) if crs_value is not None else ())
    update: dict[str, Any] = {
        "zarr_vectors": zv, "multiscales": multiscales, OME_ATTRS_KEY: ome,
    }
    if crs_value is not None:
        update[zvc.PROJ_PROJJSON_KEY] = crs_value
    root.attrs.update(zvc.with_registration(
        {zvc.CONVENTIONS_KEY: full_attrs.get(zvc.CONVENTIONS_KEY) or [], **update},
        full=True, extra=extra,
    ))


def _ensure_root_metadata_for_write(
    root: Group,
    *,
    inferred_ndim: int,
    geometry_type: str | None = None,
    base_bin_shape: tuple[float, ...] | None = None,
    links_convention: str | None = None,
    object_index_convention: str | None = None,
    cross_chunk_strategy: str | None = None,
) -> RootMetadata:
    """Stamp any writer-specific fields (``geometry_type``, conventions,
    ``base_bin_shape``) onto root attrs and return the parsed metadata.

    Structural fields (``axes`` / ``bounds`` / ``chunk_shape``) are set
    at :func:`create_store` time and are NOT modified here — bounds
    growth is the responsibility of :func:`_apply_out_of_bounds_policy`
    (per-write) and :func:`set_bounds` (explicit).
    """
    full_attrs = root.attrs.to_dict()
    existing = full_attrs.get("zarr_vectors", {})
    zv: dict[str, Any] = dict(existing)
    zv.setdefault("zv_version", FORMAT_VERSION)
    zv.setdefault("format_capabilities", list(zv.get("format_capabilities") or []))

    # Axes live in the root object (format 0.10.0).
    axes_existing = list(zv.get("axes") or [])
    if not axes_existing or len(axes_existing) != inferred_ndim:
        raise MetadataError(
            f"Store ndim={len(axes_existing)} does not match data "
            f"ndim={inferred_ndim}.  Re-create the store with the right "
            f"`ndim`/`axes`/`bounds` shape."
        )
    if not zv.get("bounds") or not zv.get("chunk_shape"):
        raise MetadataError(
            "Store missing required `bounds` / `chunk_shape`. "
            "This should never happen for stores created by the current "
            "`create_store` — the store may have been written by an older "
            "build; re-create it."
        )

    if geometry_type is not None:
        gts = list(zv.get("geometry_types") or [])
        if geometry_type not in gts:
            gts.append(geometry_type)
        zv["geometry_types"] = gts

    if base_bin_shape is not None:
        from zarr_vectors.core.metadata import check_bin_shape_tiles_chunk
        check_bin_shape_tiles_chunk(zv["chunk_shape"], base_bin_shape)
        zv["base_bin_shape"] = list(base_bin_shape)

    if links_convention is not None:
        zv.setdefault("links_convention", links_convention)
    if object_index_convention is not None:
        zv.setdefault("object_index_convention", object_index_convention)
    if cross_chunk_strategy is not None:
        zv.setdefault("cross_chunk_strategy", cross_chunk_strategy)

    root.attrs.update({"zarr_vectors": zv})
    # Re-read the full attrs so strict parsing sees the axes and the
    # CRS written by :func:`_write_root_attrs`.
    return RootMetadata.from_dict(root.attrs.to_dict())


def _apply_out_of_bounds_policy(
    root: Group,
    positions: Any,  # npt.NDArray[np.floating]
    *,
    policy: str,
) -> tuple[Any, Any]:
    """Apply the ``out_of_bounds`` policy to ``positions`` against the
    store's current bounds.

    Returns ``(filtered_positions, kept_mask)``.

    - ``"raise"`` — raise :class:`MetadataError` if any point is out of
      bounds (no filtering).
    - ``"ignore"`` — drop out-of-bounds points; ``kept_mask`` marks the
      survivors so callers can drop aligned attribute arrays / object
      ids in lock-step.
    - ``"expand"`` — grow the store's ``bounds`` (min/max union) to
      include the new points, persist the new bounds, and return all
      points untouched.
    """
    import numpy as np

    if policy not in VALID_OOB_POLICIES:
        raise MetadataError(
            f"unknown out_of_bounds policy {policy!r}; "
            f"valid: {sorted(VALID_OOB_POLICIES)}"
        )
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.size == 0:
        # Nothing to check — empty input or non-(N, D) shape (caller
        # validates downstream).  Return as-is with an all-True mask.
        return positions, np.ones(len(positions), dtype=bool)

    zv = root.attrs.to_dict().get("zarr_vectors", {})
    cur_bounds = zv.get("bounds")
    if not cur_bounds:
        raise MetadataError(
            "Store is missing `bounds`; cannot apply out_of_bounds policy."
        )
    bmin = np.asarray(cur_bounds[0], dtype=positions.dtype)
    bmax = np.asarray(cur_bounds[1], dtype=positions.dtype)
    if positions.shape[1] != len(bmin):
        raise ArrayError(
            f"positions must have shape (N, {len(bmin)}) for this store, "
            f"got {positions.shape}"
        )
    # Fast path: per-column extremes inside the bounds (a NaN fails this
    # test and takes the exact path below).
    ndim = positions.shape[1]
    if bmin.shape == bmax.shape == (ndim,) and all(
        positions[:, k].min() >= bmin[k] and positions[:, k].max() <= bmax[k]
        for k in range(ndim)
    ):
        return positions, np.ones(len(positions), dtype=bool)
    in_bounds = np.all(
        (positions >= bmin) & (positions <= bmax), axis=1,
    )
    if in_bounds.all():
        return positions, in_bounds

    n_out = int((~in_bounds).sum())
    if policy == "raise":
        raise MetadataError(
            f"{n_out} of {len(positions)} points are outside store bounds "
            f"{cur_bounds!r}; pass out_of_bounds='ignore' (on_out_of_bounds= in "
            f"Dataset.add_*) to drop them, 'expand' to grow bounds, or call "
            f"set_bounds() first."
        )
    if policy == "ignore":
        return positions[in_bounds], in_bounds
    # policy == "expand": union the bounds in-place
    pt_min = positions.min(axis=0).tolist()
    pt_max = positions.max(axis=0).tolist()
    new_min = [min(a, b) for a, b in zip(cur_bounds[0], pt_min)]
    new_max = [max(a, b) for a, b in zip(cur_bounds[1], pt_max)]
    zv["bounds"] = [new_min, new_max]
    root.attrs.update({"zarr_vectors": zv})
    return positions, in_bounds


def set_bounds(
    root: Group,
    new_bounds: tuple[list[float], list[float]],
    *,
    force: bool = False,
) -> None:
    """Update the store's ``bounds`` after creation.

    - **Expanding** in any dimension (``new_min <= cur_min`` and
      ``new_max >= cur_max``) is always allowed.
    - **Contracting** in any dimension requires ``force=True``.  When
      forced, any vertices that fall outside the new bounds are pruned
      per-vertex from every level's ``vertices/`` array.  Auxiliary
      arrays (``object_index``, attributes) are NOT rewritten — re-run
      the type writer or :mod:`rechunk` if you need a fully consistent
      store after a contract.

    Args:
        root: Store root group returned by :func:`create_store` /
            :func:`open_store`.
        new_bounds: ``(min_corner, max_corner)`` for the new bounds.
        force: Required when any dimension is contracting.
    """
    import numpy as np

    zv = root.attrs.to_dict().get("zarr_vectors", {})
    cur = zv.get("bounds")
    if not cur:
        raise MetadataError("Store is missing `bounds`; cannot update.")
    cur_min = np.asarray(cur[0], dtype=float)
    cur_max = np.asarray(cur[1], dtype=float)
    new_min = np.asarray(new_bounds[0], dtype=float)
    new_max = np.asarray(new_bounds[1], dtype=float)
    if new_min.shape != cur_min.shape or new_max.shape != cur_max.shape:
        raise MetadataError(
            f"new_bounds shape {new_min.shape}/{new_max.shape} does not "
            f"match store ndim={len(cur_min)}"
        )
    if np.any(new_max < new_min):
        raise MetadataError(
            f"new_bounds inverted: max={new_max.tolist()} < min={new_min.tolist()}"
        )

    contracting = bool(np.any(new_min > cur_min) or np.any(new_max < cur_max))
    if contracting and not force:
        raise StoreError(
            f"new_bounds {new_bounds!r} contract the current bounds "
            f"{cur!r}; pass force=True to remove out-of-bounds vertices."
        )

    if contracting:
        _prune_vertices_outside_bounds(root, new_min, new_max)

    zv["bounds"] = [new_min.tolist(), new_max.tolist()]
    root.attrs.update({"zarr_vectors": zv})


def _prune_vertices_outside_bounds(
    root: Group,
    new_min: Any,  # np.ndarray
    new_max: Any,
) -> None:
    """Per-vertex prune every level's ``vertices/`` array to the new
    bounds.  See :func:`set_bounds`.
    """
    import numpy as np

    from zarr_vectors.core.arrays import (
        list_chunk_keys,
        read_chunk_vertices,
        write_chunk_vertices,
    )

    ndim = len(new_min)
    for level_idx in list_resolution_levels(root):
        level = get_resolution_level(root, level_idx)
        try:
            vmeta = level.read_array_meta(VERTICES)
        except Exception:
            continue
        dtype = np.dtype(vmeta.get("dtype", "float32"))
        for chunk_key in list_chunk_keys(level):
            try:
                vert_groups = read_chunk_vertices(
                    level, chunk_key, dtype=dtype, ndim=ndim,
                )
            except Exception:
                continue
            new_groups: list[Any] = []
            changed = False
            for fragment in vert_groups:
                if len(fragment) == 0:
                    new_groups.append(fragment)
                    continue
                in_b = np.all(
                    (fragment >= new_min) & (fragment <= new_max), axis=1,
                )
                if in_b.all():
                    new_groups.append(fragment)
                else:
                    changed = True
                    new_groups.append(fragment[in_b])
            if changed:
                write_chunk_vertices(level, chunk_key, new_groups, dtype=dtype)


def _create_or_open_store(
    path: StoreLike | Group,
    *,
    backend: str | None = None,
    bounds: tuple[list[float], list[float]] | None = None,
    chunk_shape: tuple[float, ...] | None = None,
    axes: list[dict[str, str]] | None = None,
    geometry_types: list[str] | None = None,
    ndim: int | None = None,
    shard_shape: int | Sequence[int] | None = None,
    manifest_layout: str | None = None,
    level: int = 0,
    overwrite: bool = False,
    **backend_kwargs: Any,
) -> Group:
    """Warm the store with :func:`create_store` if nothing exists at
    ``path``, else open it read-write.  Writers route through this so
    callers can either ``create_store(path)`` first and then write, or
    write directly against a fresh path.

    ``level`` is the level the caller is about to write (every type
    writer writes level 0).  A level that already holds geometry is
    refused (:func:`refuse_populated`).  When it has octree chunks
    (:mod:`zarr_vectors.octree_chunks`) the store is refused here, before
    the writer stamps anything on the root or the level.  See
    :func:`_create_or_open` for the rest.
    """
    root = _create_or_open(
        path, backend=backend, bounds=bounds, chunk_shape=chunk_shape, axes=axes,
        geometry_types=geometry_types, ndim=ndim, shard_shape=shard_shape,
        manifest_layout=manifest_layout, overwrite=overwrite, **backend_kwargs,
    )
    from zarr_vectors.octree_chunks.guard import refuse_octree_levels

    refuse_octree_levels(root, [level], f"writing level {level}")
    name = f"{RESOLUTION_PREFIX}{level}"
    if name in root:
        if incomplete_marker(root[name]) is not None:
            # An interrupted write: discard what it left and start again.
            root.delete_subtree(name)
        else:
            refuse_populated(root[name], str(root.url), level)
    return root


def refuse_populated(level_group: Group, url: str, level: int) -> None:
    """Raise if ``level_group`` holds geometry: a write cannot append.

    Writing again would replace some cells and leave the others, so the
    level would read as a mix of both.
    """
    block = level_group.attrs.get("zarr_vectors")
    count = int((block or {}).get("vertex_count") or 0)
    if count <= 0 and not (
        level_group.array_exists(VERTICES) and level_group.list_chunks(VERTICES)
    ):
        return
    held = f"{count} vertices" if count > 0 else "vertex data"
    raise StoreError(
        f"{url} already holds {held} at level {level}. A store's geometry is "
        f"written once; it cannot append, and writing again would partly "
        f"overwrite what is there. Concatenate the batches and write them in "
        f"one call, write each batch to its own store, or pass overwrite=True "
        f"to replace the store."
    )


def _create_or_open(
    path: StoreLike | Group,
    *,
    backend: str | None = None,
    bounds: tuple[list[float], list[float]] | None = None,
    chunk_shape: tuple[float, ...] | None = None,
    axes: list[dict[str, str]] | None = None,
    geometry_types: list[str] | None = None,
    ndim: int | None = None,
    shard_shape: int | Sequence[int] | None = None,
    manifest_layout: str | None = None,
    overwrite: bool = False,
    **backend_kwargs: Any,
) -> Group:
    """Body of :func:`_create_or_open_store`, without the level check.

    Accepts an already-opened :class:`Group` (e.g. the return value of
    :func:`create_store` / :func:`open_store`) and returns it unchanged
    — this lets callers write through a handle they already hold.

    The create-only kwargs (``bounds`` / ``chunk_shape`` / ``axes`` /
    ``geometry_types`` / ``ndim`` / ``shard_shape`` /
    ``manifest_layout``) are forwarded to
    :func:`create_store` on a fresh path and ignored when opening an
    existing store — the existing store's structural metadata stays
    authoritative.

    ``shard_shape`` is named rather than left to ``**backend_kwargs``
    precisely because it is not a backend option: absorbed there it was
    forwarded to a store constructor that has no notion of sharding, and
    on a local path dropped without a word.  Declaring it here is also
    what makes ``write_points(path, shard_shape=8)`` produce a sharded
    STORE rather than a store with sharded level-0 arrays and flat
    everything a worker adds later.
    """
    # Pass-through for an already-opened Group handle.
    if isinstance(path, Group):
        if overwrite:
            raise StoreError(
                "overwrite=True needs a path, URL or Store, not an open Group"
            )
        return path

    creator_kwargs: dict[str, Any] = {}
    if bounds is not None:
        creator_kwargs["bounds"] = bounds
    if chunk_shape is not None:
        creator_kwargs["chunk_shape"] = chunk_shape
    if axes is not None:
        creator_kwargs["axes"] = axes
    if geometry_types is not None:
        creator_kwargs["geometry_types"] = geometry_types
    if ndim is not None:
        creator_kwargs["ndim"] = ndim
    if shard_shape is not None:
        creator_kwargs["shard_shape"] = shard_shape
    if manifest_layout is not None:
        creator_kwargs["manifest_layout"] = manifest_layout

    # Created only when the location holds nothing. Anything else is
    # opened, and an older format, a foreign group or a damaged root
    # raises what opening it raises.
    if overwrite or _target_is_empty(path, backend=backend, **backend_kwargs):
        return create_store(
            path, backend=backend, overwrite=overwrite,
            **creator_kwargs, **backend_kwargs,
        )
    return open_store(path, mode="r+", backend=backend, **backend_kwargs)


def _finalize_write(root: Group, message: str) -> str | None:
    """Commit the in-flight write transaction if the store is icechunk-backed.

    This is the auto-commit hook the high-level type writers
    (``write_points``, ``write_graph``, etc.) call just before
    returning their summary dict.  For non-transactional backends it
    is a no-op; for icechunk-backed stores it flushes the writable
    session opened by :func:`_create_or_open_store`, otherwise all
    writes would be discarded when the session is GC'd.

    Returns the new snapshot id on icechunk-backed stores, ``None``
    otherwise.
    """
    return commit(root, message)

def open_store(
    path: StoreLike | Group,
    mode: str = "r",
    *,
    backend: str | None = None,
    storage_options: dict[str, Any] | None = None,
    require_zv: bool = True,
    **backend_kwargs: Any,
) -> Group:
    """Open an existing ZV store.

    Args:
        path: URL or filesystem path to the store, a pre-built
            ``zarr.abc.store.Store``, or an already-opened :class:`Group`.
            A Group is returned unchanged — mirroring
            :func:`_create_or_open_store` on the write side, so a caller
            holding a handle can read through it without reopening.  This
            is what lets a caller prime the handle's caches (see
            :meth:`Group.offline_reads`) and then drive an otherwise
            synchronous ``read_*`` with no store I/O at all.  When a Group
            is passed, ``mode`` and the backend kwargs are ignored — the
            handle's existing mode stands.
        mode: ``"r"`` (read-only — writes will raise), ``"r+"``
            (read-write), ``"a"`` (append).  For ``mode="r"`` the
            underlying Zarr store is wrapped via
            ``store.with_read_only(True)`` when the store implementation
            supports it (the LocalStore and FsspecStore do; icechunk
            readonly sessions enforce read-only at the transaction
            layer).  Callers that need to mutate must open with
            ``mode="r+"``.
        backend: Force a particular backend (auto-detect by default).
        require_zv: When True (the default), a root with no
            ``zarr_vectors`` attribute block raises :class:`StoreError`.
            Pass False to get the handle anyway — for
            :func:`zarr_vectors.validate.structure.validate_structure`,
            whose job is to report that condition rather than be stopped
            by it.
        **backend_kwargs: Forwarded to the backend constructor.

    Returns:
        The root :class:`Group`.

    Raises:
        StoreError: If the store does not exist or is structurally invalid.
        MetadataError: If root metadata cannot be parsed.
        UnsupportedFormatVersionError: If the store's format cannot be read,
            or, for any ``mode`` but ``"r"``, is older than the one this
            package writes.
    """
    # Pass-through for an already-opened Group handle, matching
    # ``_create_or_open_store``.  Checked first so none of the path
    # sniffing below ever sees a Group.
    if isinstance(path, Group):
        return path
    root = _open_store(
        path, mode, backend=backend, storage_options=storage_options,
        require_zv=require_zv, **backend_kwargs,
    )
    if mode != "r":
        check_writable_version(root.attrs.get("zarr_vectors"))
    return root


def _open_store(
    path: StoreLike,
    mode: str = "r",
    *,
    backend: str | None = None,
    storage_options: dict[str, Any] | None = None,
    require_zv: bool = True,
    check_layout: bool = True,
    **backend_kwargs: Any,
) -> Group:
    """:func:`open_store` without the refusal to write an older format; with
    ``check_layout=False``, without the refusal to read one either."""

    # Local-FS existence check; transactional backends (icechunk) verify
    # repository existence inside their own session factory.  Pre-built
    # Store objects and cloud schemes skip the local check and rely on
    # ``zarr.open_group`` below to raise ``GroupNotFoundError``.
    from zarr.abc.store import Store as _ZStore
    if (
        backend != "icechunk"
        and not isinstance(path, _ZStore)
        and isinstance(path, (str, Path))
    ):
        scheme = _detect_scheme(path)
        if scheme in {"", "file"}:
            local_root = _resolve_local_path(path)
            if not local_root.is_dir():
                raise StoreError(f"Store not found at {local_root}")

    # Pass mode through so the icechunk backend can pick readonly_session
    # vs writable_session.  For non-icechunk backends the byte-level
    # store is wrapped read-only below when mode="r".
    store, session = _make_zarr_store_with_session(
        path, mode=mode, backend=backend,
        storage_options=storage_options, **backend_kwargs,
    )

    # Enforce read-only when mode="r": wrap the underlying Zarr store
    # via ``with_read_only(True)`` if the store supports it.  Callers in
    # ``zarr_vectors.lazy`` that resurrect a Group via
    # :meth:`Group._from_backend` already know how to unwrap this; the
    # standard path through ``open_store`` honours the requested mode.
    # Skip this for transactional backends (icechunk): they returned a
    # session and already picked the right readonly/writable session
    # inside their factory — wrapping here would create a new store
    # object and break the session linkage below.
    if session is None and mode == "r" and hasattr(store, "with_read_only"):
        try:
            store = store.with_read_only(True)
        except Exception:
            # Some Zarr store implementations don't support runtime
            # mode flips; fall back to opening read-only at the group
            # level only.
            pass
    if session is not None:
        store._zv_icechunk_session = session
    zarr_open_mode = "r" if mode == "r" else "r+"
    try:
        # zarr-vectors stores are Zarr v3 only; without the format zarr
        # also asks for .zgroup and .zattrs, two failed round trips.
        opener = zarr.open_group if mode == "r" else open_write_group
        with reading_metadata(""):
            zg = opener(store, mode=zarr_open_mode, zarr_format=3)
    except (zarr.errors.GroupNotFoundError, zarr.errors.ContainsArrayError) as e:
        raise StoreError(f"Not a valid ZV store at {path}: {e}") from None
    root = FsGroup.__new__(FsGroup) if isinstance(store, LocalStore) else Group.__new__(Group)
    root._zarr = zg

    attrs = root.attrs.to_dict()
    if mode != "r" and attrs.get(EDIT_PENDING_KEY):
        from zarr_vectors.core._journal import finish

        finish(root)
        attrs = root.attrs.to_dict()
    warn_if_unfinished(attrs)
    if "zarr_vectors" not in attrs:
        if not require_zv:
            # The one caller that passes False is the structural
            # validator, whose job is to REPORT this rather than be
            # stopped by it.  Raising here would mean the check exists in
            # two places and the one written to describe it can never run.
            return root
        raise StoreError(
            f"Not a valid ZV store: missing 'zarr_vectors' in root attrs "
            f"at {root.url}"
        )
    # Permissive parse: a freshly-warmed store has no dims/bounds/chunk_
    # _shape yet.  The required `format_version` key is still enforced.
    if check_layout:
        RootMetadata.from_dict(attrs, strict=False)
    return root


# ===================================================================
# Transactional helpers (icechunk)
# ===================================================================


def consolidate(store: StoreLike | Group, *, backend: str | None = None) -> None:
    """Copy every node's metadata into the root ``zarr.json``.

    A read-only open then needs one request for the metadata of the whole
    store.  Do this when writing is finished: the next write through this
    package removes the copy.

    Args:
        store: Path, URL, Store, or a Group opened for writing.
        backend: Force a particular backend.
    """
    import warnings

    root = open_store(store, mode="r+", backend=backend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "not part of the Zarr v3 spec"
        zarr.consolidate_metadata(root.zarr_group.store)
    drop_before_next_write(root.zarr_group.store)
    commit(root, "consolidate metadata")


def session_for(group: Group) -> Any | None:
    """Return the underlying ``icechunk.Session`` if any, else ``None``.

    Looks up the session stashed on the group's Zarr store at
    construction time (see :func:`create_store` / :func:`open_store`).
    Works for root groups *and* any sub-group reached via
    ``root.create_group(...)`` / ``root[name]`` — they all share the
    same underlying Zarr store.

    Useful when callers need branch / snapshot operations that aren't
    surfaced by the zarr-vectors API (creating branches, tagging,
    listing snapshots, etc.).
    """
    zg = getattr(group, "_zarr", None)
    if zg is None:
        return None
    return getattr(zg.store, "_zv_icechunk_session", None)


def commit(group: Group, message: str = "zarr-vectors write") -> str | None:
    """Commit pending changes when the store is backed by a transactional
    backend (currently ``icechunk``).

    For non-transactional backends this is a no-op and returns ``None``:
    each write is visible as soon as it lands. On an object store a
    returned PUT is also durable; on a local filesystem it is atomic
    (renamed into place) but not fsynced unless written inside
    ``batched_writes(durable=True)`` / ``open_write_session(durable=True)``.

    For icechunk-backed stores this calls ``session.commit(message)``
    and returns the new snapshot id (a hex string).  The same session
    continues to be writable after the commit — subsequent ZV writes
    accumulate uncommitted state until the next ``commit(group, ...)``
    call.

    Args:
        group: A :class:`Group` returned by :func:`create_store` or
            :func:`open_store` (or any sub-group of one).
        message: Commit message; defaults to a placeholder.  Empty
            strings are rejected by icechunk.

    Returns:
        Snapshot id (``str``) for icechunk-backed groups, else ``None``.
    """
    session = session_for(group)
    if session is None:
        return None
    return session.commit(message)


def discard_changes(group: Group) -> None:
    """Drop uncommitted changes on a transactional backend.

    No-op for non-transactional backends.
    """
    session = session_for(group)
    if session is None:
        return
    discard = getattr(session, "discard_changes", None)
    if discard is not None:
        discard()


# ===================================================================
# icechunk branch / rebase / merge wrappers (Iteration 2)
# ===================================================================

def branch(group: Group, name: str, *, from_snapshot_id: str | None = None) -> str:
    """Create a new icechunk branch off the current session's tip.

    Returns the snapshot id the branch was anchored at.  Raises
    :class:`StoreError` on non-icechunk backends.
    """
    session = session_for(group)
    if session is None:
        raise StoreError(
            "branch() requires an icechunk-backed store; this store "
            "has no icechunk session."
        )
    from zarr_vectors.core.backends.icechunk_backend import create_branch_wrapper
    return create_branch_wrapper(session, name, from_snapshot_id=from_snapshot_id)


def switch_branch(group: Group, name: str) -> None:
    """Swap the group's underlying session to a writable session on
    branch ``name``.

    Existing references to ``group`` continue to work; the swap is
    transparent.  Pending uncommitted edits on the previous session are
    discarded — caller should commit() first if they want to keep them.
    """
    session = session_for(group)
    if session is None:
        raise StoreError(
            "switch_branch() requires an icechunk-backed store."
        )
    from zarr_vectors.core.backends.icechunk_backend import (
        switch_branch_wrapper,
        tolerant_store,
    )
    new_session = switch_branch_wrapper(session, name)
    # Replace the session on the underlying Zarr store + rewire the
    # zarr.Group so future writes go through the new session's store.
    store = tolerant_store(new_session.store)
    store._zv_icechunk_session = new_session  # type: ignore[attr-defined]
    new_zg = open_write_group(store)
    group._zarr = new_zg


def rebase(group: Group, base: str = "main") -> None:
    """Rebase the group's session's branch onto ``base``."""
    session = session_for(group)
    if session is None:
        raise StoreError("rebase() requires an icechunk-backed store.")
    from zarr_vectors.core.backends.icechunk_backend import rebase_wrapper
    rebase_wrapper(session, base)


def merge_branch(
    group: Group,
    name: str,
    *,
    message: str = "merge branch",
) -> str | None:
    """Merge branch ``name`` into the group's current branch."""
    session = session_for(group)
    if session is None:
        raise StoreError("merge_branch() requires an icechunk-backed store.")
    from zarr_vectors.core.backends.icechunk_backend import merge_branch_wrapper
    return merge_branch_wrapper(session, name, message=message)


def rebind(
    group: Group,
    backend: str | Any,
    *,
    storage_options: dict[str, Any] | None = None,
    **backend_kwargs: Any,
) -> Group:
    """Re-open the underlying store with a different driver (no data move).

    Opens a new Zarr store at the same URL with the given ``backend`` /
    ``storage_options`` and swaps it in.  ``backend`` is either a backend
    name string (``"local"`` / ``"obstore"`` / ``"fsspec"`` /
    ``"icechunk"``) or a pre-built ``zarr.abc.store.Store``.
    """
    old_url = group.url
    if isinstance(backend, str):
        new_store = _make_zarr_store(
            old_url, backend=backend,
            storage_options=storage_options, **backend_kwargs,
        )
        new_url = old_url
    elif hasattr(backend, "set"):  # zarr.abc.store.Store duck-type
        new_store = backend
        new_url = group.url  # accept as-is
    else:
        raise StoreError(
            f"rebind expects a backend name string or a "
            f"zarr.abc.store.Store; got {type(backend).__name__}."
        )

    if _canonical(new_url) != _canonical(old_url):
        raise StoreError(
            f"rebind requires matching URLs; current store is at "
            f"{old_url!r}, new backend is at {new_url!r}. Use "
            f"open_store to point at a different location."
        )
    zg = open_write_group(new_store)
    group._zarr = zg
    return group


def _canonical(url: str) -> str:
    """Normalise a URL for cross-backend equality checks."""
    return url.rstrip("/").lower()


# ===================================================================
# Resolution levels
# ===================================================================


# ===================================================================
# Incomplete levels
# ===================================================================

#: Key of a level's ``zarr_vectors`` object naming the write in progress.
INCOMPLETE_KEY = "incomplete"


#: Stores this process is building levels of, by URL, with a count each.
_building: dict[str, int] = {}
_building_lock = threading.Lock()
renew_after_fork(globals(), _building_lock=threading.Lock)


@contextmanager
def building_levels(root: Group) -> Iterator[None]:
    """Let this process read ``root``'s incomplete levels inside the block.

    Each level of a pyramid is built from the one below, which stays marked
    until the whole pyramid is finished.  Counted per store and not per
    thread, so that a coarsening method's worker threads read them too.
    """
    url = str(root.url)
    with _building_lock:
        _building[url] = _building.get(url, 0) + 1
    try:
        yield
    finally:
        with _building_lock:
            _building[url] -= 1
            if not _building[url]:
                del _building[url]


def incomplete_marker(level_group: Group) -> str | None:
    """What was writing ``level_group`` and never finished, or ``None``."""
    block = level_group.attrs.get("zarr_vectors")
    marker = block.get(INCOMPLETE_KEY) if isinstance(block, dict) else None
    return None if marker is None else str(marker)


def mark_incomplete(level_group: Group, what: str) -> None:
    """Record that ``what`` is writing this level.

    Set before the first cell and cleared with :func:`clear_incomplete`
    after the last, so an interrupted write is refused by readers rather
    than read as a finished level.
    """
    block = dict(level_group.attrs.get("zarr_vectors") or {})
    block[INCOMPLETE_KEY] = str(what)
    level_group.attrs.update({"zarr_vectors": block})


def clear_incomplete(level_group: Group) -> None:
    """Declare the level's write finished."""
    block = dict(level_group.attrs.get("zarr_vectors") or {})
    if block.pop(INCOMPLETE_KEY, None) is not None:
        level_group.attrs.update({"zarr_vectors": block})


def check_complete(level_group: Group) -> None:
    """Raise :class:`StoreError` if the level carries an incomplete marker."""
    marker = incomplete_marker(level_group)
    if marker is not None:
        raise StoreError(
            f"the level at {level_group.url} (group "
            f"{level_group.zarr_group.path!r}) is incomplete: {marker} did not "
            f"finish writing it. Write it again, or delete the level."
        )


def create_resolution_level(
    root: Group,
    level: int,
    level_metadata: LevelMetadata,
    *,
    strict: bool = True,
    incomplete: str | None = None,
) -> Group:
    """Create a new resolution level group within the store.

    ``incomplete`` names the writer filling the level; it is recorded in
    the same metadata write, see :func:`mark_incomplete`.

    The level is listed in the root's ``multiscales`` layout via
    :func:`zarr_vectors.core.multiscale.upsert_level_transform`.  Every
    level stores its vertices in level-0 coordinates, so the layout entry
    carries no transform; a coarse level's ``bin_shape`` and ``bin_ratio``
    go in its own level ``zarr_vectors`` object, where
    :func:`read_level_metadata` reads them.
    """
    level_metadata.validate()
    if strict:
        # LevelMetadata.validate() deliberately checks only what a level
        # can know about itself, so the cross-level invariants had a
        # validator that no write path called: a level whose bins do not
        # tile its chunks was writable, and only a later validate() run --
        # if anyone ran one -- rejected the store it had already produced.
        # strict=False is the escape for a caller deliberately staging an
        # inconsistent level, not a reason to skip the check by default.
        from zarr_vectors.core.metadata import (
            validate_level_chunk_shape_against_root,
        )
        validate_level_chunk_shape_against_root(
            read_root_metadata(root), level_metadata,
        )
    group_name = f"{RESOLUTION_PREFIX}{level}"
    if group_name in root:
        # Rewriting an octree level's metadata drops its octree block
        # and leaves its leaves to be read as uniform cells.
        from zarr_vectors.octree_chunks.guard import refuse_octree_write

        refuse_octree_write(root[group_name], f"writing level {level}")
    level_group = root.require_group(group_name)
    payload = level_metadata.to_dict()
    payload["zarr_vectors"].pop("bin_shape", None)
    payload["zarr_vectors"].pop("bin_ratio", None)
    if incomplete is not None:
        payload["zarr_vectors"][INCOMPLETE_KEY] = str(incomplete)

    from zarr_vectors.core.multiscale import (
        read_level_transform,
        upsert_level_transform,
    )
    if level == 0:
        level_group.attrs.update(payload)
        # Level 0: scale = 1.0 per-axis; translation seeded by base_bin/2 if known.
        try:
            root_meta = read_root_metadata(root)
            ndim = root_meta.sid_ndim
            base_bin = root_meta.effective_bin_shape
            scale = [1.0] * ndim
            translation = [bs / 2.0 for bs in base_bin]
        except Exception:
            scale = [1.0]
            translation = None
        upsert_level_transform(
            root, level, scale=scale, translation=translation,
        )
    else:
        # Vertices are in level-0 coordinates, so the level has no
        # transform of its own; the bin geometry goes in its own block.
        if level_metadata.bin_ratio is not None or level_metadata.bin_shape is not None:
            base_bin: tuple[float, ...] | None = None
            try:
                base_bin = read_root_metadata(root).effective_bin_shape
            except Exception:
                pass
            if level_metadata.bin_shape is not None and base_bin is not None:
                # The ratio as a float off bin_shape, not a rounded
                # bin_ratio: a coarsen factor of 1.5 must read back as 1.5.
                ratio = [
                    (float(bs) / float(bb)) if bb else 1.0
                    for bb, bs in zip(base_bin, level_metadata.bin_shape)
                ]
            elif level_metadata.bin_ratio is not None:
                ratio = [float(r) for r in level_metadata.bin_ratio]
            else:
                ratio = None
            zvl = payload["zarr_vectors"]
            if ratio is not None:
                zvl["bin_ratio"] = ratio
            if level_metadata.bin_shape is not None:
                zvl["bin_shape"] = [float(b) for b in level_metadata.bin_shape]
        level_group.attrs.update(payload)
        scale0, translation0 = read_level_transform(root, 0)
        if scale0 is None:
            try:
                scale0 = [1.0] * read_root_metadata(root).sid_ndim
            except Exception:
                scale0 = [1.0]
        upsert_level_transform(
            root, level, scale=scale0, translation=translation0,
        )

    # Keep the RFC 8 node's level list in step with the level groups.
    # Derived from disk rather than appended to, so it cannot drift.
    from zarr_vectors.core.ome import refresh_root_node
    refresh_root_node(root)
    return level_group


#: Level-metadata fields that are DERIVED, and therefore refused by
#: :func:`update_level_metadata`.
#:
#: ``bin_shape`` / ``bin_ratio`` are fixed when the level is written:
#: :func:`create_resolution_level` derives them (into the level block for a
#: coarse level, from the root ``base_bin_shape`` for level 0), and the level's
#: vertices were binned against them.  ``chunk_shape`` and
#: ``bounds`` are worse than dead -- they feed ``level_grid_layout``, so
#: changing one after arrays exist would size the NEXT allocated array to a
#: different grid than the arrays already on disk, which is a layout change
#: reached through a metadata-only call.
_DERIVED_LEVEL_FIELDS: dict[str, str] = {
    "bin_shape": "the binning the level was written with; rewrite the level",
    "bin_ratio": "the binning the level was written with; rewrite the level",
    "chunk_shape": (
        "the level's array grids; changing it after allocation would "
        "mis-size every later array. Rewrite the level instead"
    ),
    "bounds": (
        "the level's array grids; changing it after allocation would "
        "mis-size every later array. Rewrite the level instead"
    ),
}


def update_level_metadata(
    level_group: Group,
    *,
    arrays_present: list[str] | None = None,
    add_arrays_present: str | list[str] | None = None,
    **fields: Any,
) -> LevelMetadata:
    """Read-modify-write one level's ``zarr_vectors`` object (``kind: "level"``).

    There was nothing between :func:`create_resolution_level` and
    :func:`read_level_metadata`, so a caller needing to correct a count or
    advertise an array after the fact reached around the API entirely --
    one consumer opened the store with raw zarr inside an
    ``except Exception: pass``.  This is the supported spelling.

    Coordinator-side: the level's attrs are ONE blob shared by every array
    in it, so two concurrent callers race exactly the way ``nonempty_chunks``
    does.  Call it once, after a parallel phase, not from inside one.

    Args:
        arrays_present: Replace the family list outright.
        add_arrays_present: Add one or more families, keeping the rest.
        **fields: Any other ``LevelMetadata`` field. Derived fields are
            refused -- see :data:`_DERIVED_LEVEL_FIELDS`.

    Returns:
        The level metadata as it now stands.

    Raises:
        MetadataError: On an unknown field, or a derived one.
    """
    import dataclasses

    if "octree_chunks" in fields:
        # Only the conversions may change it, together with the arrays.
        from zarr_vectors.octree_chunks.guard import is_converting

        if not is_converting(level_group):
            raise MetadataError(
                "update_level_metadata() cannot set octree_chunks: use "
                "zarr_vectors.octree_chunks.to_octree / to_uniform"
            )
    bad = sorted(set(fields) & set(_DERIVED_LEVEL_FIELDS))
    if bad:
        why = "; ".join(f"{k} is owned by {_DERIVED_LEVEL_FIELDS[k]}" for k in bad)
        raise MetadataError(
            f"update_level_metadata() cannot set {bad}: {why}."
        )
    known = {f.name for f in dataclasses.fields(LevelMetadata)}
    unknown = sorted(set(fields) - known)
    if unknown:
        raise MetadataError(
            f"update_level_metadata() got unknown field(s) {unknown}; "
            f"LevelMetadata has {sorted(known)}"
        )

    attrs = level_group.attrs.to_dict()
    block = dict(attrs.get("zarr_vectors", {}))
    block.setdefault("kind", "level")

    if arrays_present is not None and add_arrays_present is not None:
        raise MetadataError(
            "pass arrays_present (replace) or add_arrays_present (extend), "
            "not both"
        )
    if arrays_present is not None:
        block["arrays_present"] = list(arrays_present)
    if add_arrays_present is not None:
        extra = (
            [add_arrays_present] if isinstance(add_arrays_present, str)
            else list(add_arrays_present)
        )
        current = list(block.get("arrays_present", []))
        for name in extra:
            if name not in current:
                current.append(name)
        block["arrays_present"] = current

    for key, value in fields.items():
        block[key] = value

    level_group.attrs.update({"zarr_vectors": block})
    # Built from the level block alone, so the derived fields come back
    # None for level 0, whose bins are the root's ``base_bin_shape`` --
    # which is exactly why they are refused above.  Use read_level_metadata(root, level) for a
    # fully-resolved view.
    return LevelMetadata.from_dict({"zarr_vectors": block})


def update_root_metadata(
    root: Group,
    *,
    add_capabilities: Sequence[str] = (),
    **fields: Any,
) -> RootMetadata:
    """Read-modify-write the root ``zarr_vectors`` block.

    Same contract and same warning as :func:`update_level_metadata`.
    ``add_capabilities`` is separated out because stamping one is the
    common case and appending to a list through ``**fields`` would mean
    reading it first -- which is the read-modify-write this exists to own.

    Raises:
        MetadataError: On an unknown field.
    """
    import dataclasses

    known = {f.name for f in dataclasses.fields(RootMetadata)}
    unknown = sorted(set(fields) - known)
    if unknown:
        raise MetadataError(
            f"update_root_metadata() got unknown field(s) {unknown}; "
            f"RootMetadata has {sorted(known)}"
        )

    attrs = root.attrs.to_dict()
    block = dict(attrs.get("zarr_vectors", {}))
    if add_capabilities:
        caps = list(block.get("format_capabilities", []) or [])
        for cap in add_capabilities:
            if cap not in caps:
                caps.append(cap)
        block["format_capabilities"] = caps
    for key, value in fields.items():
        block[key] = value
    root.attrs.update({"zarr_vectors": block})
    # Re-read rather than construct: RootMetadata is assembled from the
    # whole root attrs (the CRS is outside this block), so building it
    # from this block alone would drop it.
    return read_root_metadata(root)


SWAPPING_KEY = "swapping"
"""Level ``zarr_vectors`` key naming arrays part way through being replaced
(:mod:`zarr_vectors.sharding.swap`)."""


def get_resolution_level(
    root: Group, level: int, *, allow_incomplete: bool = False,
) -> Group:
    """Get an existing resolution level group.

    ``allow_incomplete`` returns a level whose write never finished, for
    the code that writes, repairs or reports on it.

    Raises:
        StoreError: If the level does not exist, is incomplete, or a rewrite
            of its arrays was interrupted part way through switching them.
    """
    group_name = f"{RESOLUTION_PREFIX}{level}"
    try:
        group = root[group_name]
    except StoreError:
        raise StoreError(f"Resolution level {level} not found in store") from None
    block = group.attrs.get("zarr_vectors")
    if isinstance(block, dict) and block.get(SWAPPING_KEY):
        raise StoreError(
            f"level {level} was interrupted while replacing {block[SWAPPING_KEY]}; "
            f"run shard_store, unshard_store, reshard, set_octree, rebin_level or, "
            f"if the store was being migrated, building.migrate_0_11 again to "
            f"finish it"
        )
    if not allow_incomplete and str(root.url) not in _building:
        check_complete(group)
    return group


def list_resolution_levels(root: Group) -> list[int]:
    """Return sorted level indices present in the store.

    Resolution-level group names are bare integers (``0``, ``1``, ...)
    under the 0.4.1+ layout (formerly ``resolution_0`` /
    ``resolution_1``).  Top-level groups whose name doesn't parse as
    ``int`` are some other entity (e.g. ``parametric/``) and are
    silently skipped.
    """
    levels: list[int] = []
    for name in root:
        # Tolerate the legacy ``RESOLUTION_PREFIX`` slice in case it is
        # ever re-introduced; the empty prefix in 0.4.1+ makes this a
        # no-op.
        candidate = name[len(RESOLUTION_PREFIX):] if RESOLUTION_PREFIX else name
        try:
            levels.append(int(candidate))
        except ValueError:
            continue
    return sorted(levels)


def get_parametric_group(root: Group) -> Group:
    """Get the ``/parametric/`` group, creating it if needed."""
    return root.require_group(PARAMETRIC_GROUP)


def read_root_metadata(root: Group) -> RootMetadata:
    """Read and parse root metadata from the store."""
    return RootMetadata.from_dict(root.attrs.to_dict())


def read_level_metadata(root: Group, level: int) -> LevelMetadata:
    """Read and parse level metadata.

    A coarse level's ``bin_shape`` and ``bin_ratio`` are read from its own
    ``zarr_vectors`` object.  A coarse level that records none gets level
    0's (``bin_ratio`` 1, ``bin_shape`` the root ``base_bin_shape``); at
    level 0 both are None.

    Raises:
        StoreError: If the level does not exist.
        MetadataError: If metadata is malformed.
    """
    level_group = get_resolution_level(root, level)
    lm = LevelMetadata.from_dict(level_group.attrs.to_dict())

    # A coarse level's own block wins; older stores encoded the bins in
    # the NGFF transform (scale = bin_ratio, translation = bin_shape / 2).
    if level != 0 and (lm.bin_shape is not None or lm.bin_ratio is not None):
        return lm
    from zarr_vectors.core.multiscale import read_level_transform
    scale, translation = read_level_transform(root, level)
    if scale is not None:
        if level == 0:
            # Level 0 has scale == 1.0 by convention; bin_ratio stays None.
            lm.bin_ratio = None
            lm.bin_shape = None
        else:
            # NOT int(round(s)): the scale is the authoritative record of
            # the fold change, and rounding it here made a fractional
            # factor unable to round-trip even once the writer stamped it
            # correctly — 1.5 went out and 2 came back.
            lm.bin_ratio = tuple(float(s) for s in scale)
            if translation is not None:
                lm.bin_shape = tuple(2.0 * t for t in translation)
    return lm


def write_parametric_types(
    root: Group,
    types: list[ParametricTypeDef],
) -> None:
    """Write parametric type registry to the ``/parametric/`` group's attributes."""
    para = get_parametric_group(root)
    para.attrs.update(serialise_parametric_types(types))


def read_parametric_types(root: Group) -> list[ParametricTypeDef]:
    """Read parametric type registry from the ``/parametric/`` group's attributes."""
    para = get_parametric_group(root)
    return deserialise_parametric_types(para.attrs.to_dict())


def store_info(root: Group) -> dict[str, Any]:
    """Return summary information about a ZV store."""
    meta = read_root_metadata(root)
    levels = list_resolution_levels(root)

    level_summaries: list[dict[str, Any]] = []
    for lvl in levels:
        try:
            lm = read_level_metadata(root, lvl)
            level_summaries.append({
                "level": lm.level,
                "vertex_count": lm.vertex_count,
                "bin_shape": list(lm.bin_shape) if lm.bin_shape else None,
                "bin_ratio": list(lm.bin_ratio) if lm.bin_ratio else None,
                "object_sparsity": lm.object_sparsity,
                "coarsening_method": lm.coarsening_method,
                "arrays_present": lm.arrays_present,
            })
        except (MetadataError, StoreError):
            level_summaries.append({"level": lvl, "error": "unreadable"})

    ptypes = read_parametric_types(root)

    return {
        "zv_version": meta.zv_version,
        "geometry_types": meta.geometry_types,
        "spatial_index_dims": meta.spatial_index_dims,
        "chunk_shape": list(meta.chunk_shape),
        "base_bin_shape": list(meta.base_bin_shape) if meta.base_bin_shape else None,
        "bins_per_chunk": list(meta.bins_per_chunk),
        "bounds": [list(meta.bounds[0]), list(meta.bounds[1])],
        "links_convention": meta.links_convention,
        "object_index_convention": meta.object_index_convention,
        "cross_chunk_strategy": meta.cross_chunk_strategy,
        "reduction_factor": meta.reduction_factor,
        "levels": level_summaries,
        "parametric_types": [t.to_dict() for t in ptypes],
    }


# ===================================================================
# Manual level management
# ===================================================================


def add_resolution_level(
    root: Group,
    level_index: int,
    bin_ratio: tuple[int, ...],
    *,
    object_sparsity: float = 1.0,
    coarsening_method: str = "manual",
    parent_level: int | None = None,
) -> Group:
    """Create a new resolution level with a specified bin ratio."""
    from zarr_vectors.core.metadata import (
        compute_bin_shape,
        validate_bin_shape_divides_chunk,
    )

    meta = read_root_metadata(root)
    base_bin = meta.effective_bin_shape
    chunk_shape = meta.chunk_shape

    bin_shape = compute_bin_shape(base_bin, bin_ratio)
    validate_bin_shape_divides_chunk(chunk_shape, bin_shape)

    if parent_level is None:
        parent_level = max(0, level_index - 1)

    group_name = f"{RESOLUTION_PREFIX}{level_index}"
    if group_name in root:
        raise StoreError(f"Resolution level {level_index} already exists")

    level_meta = LevelMetadata(
        level=level_index,
        vertex_count=0,
        arrays_present=[],
        bin_shape=bin_shape,
        bin_ratio=bin_ratio,
        object_sparsity=object_sparsity,
        coarsening_method=coarsening_method,
        parent_level=parent_level,
    )
    level_meta.validate()
    # Route through create_resolution_level so the multiscales layout is updated
    # via :func:`zarr_vectors.core.multiscale.upsert_level_transform` in
    # the same way as a writer-driven create.
    return create_resolution_level(root, level_index, level_meta)


def remove_resolution_level(root: Group, level_index: int) -> None:
    """Remove the coarsest resolution level from the store.

    Level 0 cannot be removed.
    Nor can a level with a coarser one above it (levels must stay
    contiguous).  Its ``multiscales`` layout entry and every ``links/+k`` /
    ``link_attributes/<name>/+k`` family pointing at it go with it.

    Raises:
        StoreError: If the level does not exist, is level 0, or is not
            the coarsest level.
    """
    from zarr_vectors.constants import LINK_ATTRIBUTES, LINKS
    from zarr_vectors.core.paths import format_delta

    if level_index == 0:
        raise StoreError("Cannot remove level 0 (full resolution)")

    group_name = f"{RESOLUTION_PREFIX}{level_index}"
    if group_name not in root:
        raise StoreError(f"Resolution level {level_index} not found")

    levels = list_resolution_levels(root)
    above = [lv for lv in levels if lv > level_index]
    if above:
        raise StoreError(
            f"Cannot remove resolution level {level_index}: levels "
            f"{above} sit above it and levels must stay contiguous. "
            f"Remove the coarser levels first (from {max(above)} down)."
        )

    # Cross-level families on finer levels that point at this level.
    for lower in levels:
        if lower >= level_index:
            continue
        lg = get_resolution_level(root, lower, allow_incomplete=True)
        families = [LINKS]
        if lg.array_exists(LINK_ATTRIBUTES):
            families += [
                f"{LINK_ATTRIBUTES}/{name}" for name in lg[LINK_ATTRIBUTES]
            ]
        emptied: list[str] = []
        for fam in families:
            if not lg.array_exists(fam):
                continue
            for name in lg[fam].child_names():
                if not name.startswith("+"):
                    continue
                try:
                    delta = int(name)
                except ValueError:
                    continue
                if lower + delta >= level_index:
                    lg.delete_subtree(f"{fam}/{format_delta(delta)}")
            if not lg[fam].child_names():
                lg.delete_subtree(fam)
                emptied.append(fam)
        if lg.array_exists(LINK_ATTRIBUTES) and not list(lg[LINK_ATTRIBUTES]):
            lg.delete_subtree(LINK_ATTRIBUTES)
            emptied.append(LINK_ATTRIBUTES)
        if emptied:
            block = dict(lg.attrs.to_dict().get("zarr_vectors", {}))
            present = block.get("arrays_present")
            if present is not None:
                kept = [a for a in present if a not in emptied]
                if kept != list(present):
                    update_level_metadata(lg, arrays_present=kept)

    root.delete_subtree(group_name)

    # Drop the level's multiscales layout entry.
    attrs = root.attrs.to_dict()
    ms = attrs.get("multiscales")
    if isinstance(ms, dict) and ms.get("layout"):
        layout = list(ms["layout"])
        kept = [e for e in layout if str(e.get("asset")) != group_name]
        if len(kept) != len(layout):
            root.attrs.update({"multiscales": {**ms, "layout": kept}})

    from zarr_vectors.core.ome import refresh_root_node
    refresh_root_node(root)


def list_available_ratios(root: Group) -> list[tuple[int, ...]]:
    """Return bin ratios for all existing resolution levels."""
    from zarr_vectors.core.metadata import compute_bin_ratio

    meta = read_root_metadata(root)
    base_bin = meta.effective_bin_shape
    ndim = meta.sid_ndim
    levels = list_resolution_levels(root)
    ratios: list[tuple[int, ...]] = []

    for lvl in levels:
        if lvl == 0:
            ratios.append(tuple(1 for _ in range(ndim)))
            continue
        try:
            lm = read_level_metadata(root, lvl)
            if lm.bin_ratio is not None:
                ratios.append(lm.bin_ratio)
            elif lm.bin_shape is not None:
                ratios.append(compute_bin_ratio(base_bin, lm.bin_shape))
            else:
                ratios.append(tuple(1 for _ in range(ndim)))
        except Exception:
            ratios.append(tuple(1 for _ in range(ndim)))

    return ratios
