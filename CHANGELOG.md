# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning is described in
[docs/explanation/versioning.md](docs/explanation/versioning.md).

## [0.11.0] - Unreleased

### Added

- `building.migrate_0_11` brings a 0.10 or 0.9 store to format 0.11 in place;
  an interrupted run is finished by running it again.
- `whole_shards=` on `building.defer_presence` and `block_shape=` on
  `Grid.partition`, so that parallel workers can own whole shards.
- `compressor=` on `shard_store`, `unshard_store` and `reshard`.
- Octree chunks carry vertex and fragment attributes through `to_octree` and
  `to_uniform`, and reads return them.
- `EditSession.vertex_ref`, `vertex_at`, `writable_refs`, `writable_object` and
  `current_id`. A session stays usable after `flush()`.
- Reads return edge attributes and per-object attributes:
  `ReadResult.edge_attributes`, `object_attributes` and `attribute_objects`, and
  `level.objects.attributes()`. `attributes=()` turns them off.
- Every `read_*` function takes `attribute_names`, `read_graph` also
  `edge_attribute_names`, and `read_lines` returns `object_ids`.
- `Dataset.refresh()`. A dataset opened read-only keeps metadata and shard
  indexes between queries.
- `ZARR_VECTORS_CONCURRENCY` (default 256) bounds the requests in flight.
- `exceptions.DamagedDataError`, raised when a stored chunk or `zarr.json` does
  not decode, or when cells disagree with each other. It names the damaged
  array and chunk. Before, a truncated chunk raised its codec's own error.
- `building.consolidate()` writes consolidated metadata.
- `abfss`, `s3a`, `adl` and other fsspec URL schemes, and `memory://`.
- `compressor=` on `build_pyramid` and `coarsen_level`. Each level records the
  request that built it (`coarsen_request`).
- `py.typed`, so type checkers use the package's annotations.
- A reader-support table in the codec pipeline docs, a performance page, a
  versioning page and a contributing guide.
- CI on Python 3.13, macOS, Windows and the newest zarr, and a reader interop
  test.
- An interrupted edit can be completed. An edit is saved in the store before it
  is made, and opening the store for writing finishes what was left. It used to
  leave a store that could not be read.
- `ops.vacuum` takes a path as well as an open group.

### Changed

- **Format 0.11.0.** The links of one level delta are one array,
  `links/<delta>`, instead of one array per neighbour offset. On a graph of
  200,000 vertices this halves the files and the space on disk, and a box read
  makes half the requests. Presence lists of more than 256 chunks are stored
  compressed. Stores name v0.2.0 of the Zarr Vectors convention.
- **Creating a store never deletes one.** `create`, `create_store`,
  `open_or_create` and the `write_*` functions create only where nothing exists,
  on every backend. `overwrite=True` deletes what is there first.
- **A second `write_*` into a level that holds vertices raises.** It used to mix
  the two datasets. Pass `overwrite=True` to replace the store.
- The `write_*` functions raise `ArrayError`, before creating anything, on
  out-of-range or fractional indices and ids, positions that are not finite, and
  wrong shapes. Writing zero rows works when bounds are given.
- A store created without a layout gets its chunk size from its first write,
  aiming at 64 MB a chunk. It used to put everything in one chunk.
- Automatic shards of meshes, graphs and skeletons span at most 8 chunks an axis,
  because each shard stores an index entry for every chunk it covers.
- zstd stores carry a checksum in every chunk, 4 bytes each, which any zstd
  reader checks. A changed byte raises `DamagedDataError`; it used to read as
  wrong numbers. This holds for the `"zstd"` preset, which `zv.create` uses by
  default, not for a codec list, which is used as given. The constant
  `encoding.compression.ZARR_V3_DEFAULT_ZSTD_CODEC` is now `DEFAULT_ZSTD_CODEC`.
- The `"blosc"` preset shuffles bytes, not bits, which compresses positions
  better.
- Writing Draco meshes needs DracoPy; the command-line encoder is no longer used,
  because it reorders vertices.
- `write_parametric_objects` appends, as documented; it replaced every object.
- An unknown URL scheme raises instead of writing to a local folder of that name.
- A 0.10 store opened for writing raises and names `migrate_0_11`.
- Decoding packed links on a GPU is not supported yet: `decode="auto"` decodes
  them on the host and `"device"` raises.
- **`Dataset.editing()` edits in place by default** and honours `in_place=`.
  Before, it always made copies of the edited objects under new ids.
- `remove_object` deletes the object at every level and returns `None`.
  `remove_vertex` removes one vertex, also with `atomic=False`.
- Edits refuse positions outside the chunk grid, unknown attribute names, links
  stored in `duplicate` mode, and adding vertices to a level chunked by an
  attribute.
- A reversed or wrong-rank box, a negative limit or radius, or an unknown object
  id or attribute raises `SelectionError`; these returned plausible answers.
- `near=` on lines and polylines returns whole objects.
- Pyramid levels use level 0's codecs, and links between levels are compressed
  with zstd by default. They were uncompressed: a pyramid over a million points
  shrinks from 3.6 to 1.3 times the size of level 0.
- A coarsening or sparsity factor below 1, or not finite, raises `ValueError`.
- `vacuum` renumbers ids once for the whole store.
- Octree-chunked levels return leaves in the order of their anchors.
- Repacking and rebinning find cells by listing the store, keep each array's
  cell codecs, and raise on data they cannot read.
- `set_octree` raises on an Icechunk store.
- Deferred writes to single cells of a sharded array raise outside a shard
  transaction.
- `validate(level=3)` checks every cell's row counts, every link endpoint,
  object counts, object attribute lengths and group members, and reports
  errors for stores it passed before. Vertices outside their chunk's box are a
  warning. A message that repeats is listed five times, then counted.
- The dependency is `zarr>=3.1.6,<4` (was `zarr>=3.0`, although zarr 3.1.1
  failed at import and on write).
- Importing `zarr_vectors` no longer silences zarr's
  `UnstableSpecificationWarning` for the whole process; only the package's own
  zarr calls are quiet.
- `dir(zarr_vectors)` lists the names in `__all__`.

### Fixed

- One-dimensional stores could be written but not read with a box, not read at
  all when they held lines, and never validated. Positions now always have shape
  `(N, D)`, also for `D == 1`, and one space axis is enough.
- The chunk grid covers the bounds a store declares. It was cut to the extent of
  the first write, so an edit could not move a vertex elsewhere inside the
  bounds, and an edit of a grid that does not start at chunk 0 was checked
  against the wrong cells.
- An empty selection has the attributes, edge attributes and dtypes a full one
  has. It had none, and `float32` positions.
- Octree-sharded stores on Icechunk, which refuses a byte range longer than the
  object.
- A forked process no longer hangs on a lock that another thread held at the
  time of the fork.
- A network error while opening a store no longer leads to it being overwritten.
- Writing to a store with consolidated metadata removes the stale copy first;
  before, chunks could vanish from presence lists and new levels stay hidden.
- A lost chunk of `vertex_fragments` raises on reading. Its vertices used to be
  left out without an error.
- `validate` reports an array that holds data but lost its `zarr.json`. An
  attribute damaged that way read as absent, and the store passed.
- An edit that comes to a chunk it cannot decode stops before writing anything.
- Editing a graph with many cross-chunk links read every link cell once per
  neighbour direction. Moving 50 vertices of a graph with 40,000 edges took more
  than 40 s and takes about 3 s.
- `derive_nonempty_chunks` on one segment of a links array returns that segment's
  chunks, not the whole array's. Building the same pyramid twice gives the same
  bytes again.
- Building a pyramid over `float64` positions on the lower bound could fail with
  "out of grid", because coarse positions are rounded to `float32`.
- The first write keeps the compression given to `create()`. `"none"` and
  `"blosc"` were ignored and zstd used.
- Building a pyramid with small bins no longer holds every empty bin in memory
  (542 to 26 times the raw data in one test, 251 s to 2 s).
- A pyramid build that was killed leaves its levels marked incomplete, and
  running it again replaces them. A registered method marks its level only once
  it returns.
- A write that was killed leaves its level marked incomplete. Reads raise,
  `validate` reports it, and writing again starts the level over.
- Draco meshes keep their vertex order, so links and attributes match, and
  `read_mesh` decodes them. Reading a Draco mesh from 0.10 warns: its faces
  across chunks and its attributes refer to the wrong vertices.
- `required_capabilities` is checked on every open.
- Opening a store whose `vacuum` was interrupted warns and says how to finish it.
- `read(limit=n)` returns the first `n` vertices of the whole read, and fetches
  only what it needs: `limit=10` on two million points reads 0.3 MB, not 79 MB.
- A box read of points no longer fetches every object manifest.
- Sharded reads on Icechunk fetch each shard index once (3.8 MB instead of
  512 MB in one test).
- Damaged data raises instead of returning fewer rows or dropping an attribute.
- `ZVWriter.add_attribute` records the attribute's dtype and columns.
- Moving, adding or removing a vertex keeps every other vertex, all vertex
  attributes and all links in step. Before, edits could shift attributes onto
  the wrong vertices and leave links pointing at the wrong rows.
- Refreshing the pyramid after an edit rebuilds each level as it was built, or
  refuses before removing anything.
- `add_object` writes a polyline's cross-chunk links.
- `write_polylines` records the columns of a multi-column vertex attribute.
- `shard_store`, `unshard_store`, `reshard` and `rebin` can be interrupted at any
  point without losing data; the next call finishes or discards the work.
- `to_octree` and `to_uniform` resume after a kill at any point.
- Reading an octree-sharded array without zarr-octree says what to install.
- `validate(level=3)` no longer fails every Draco mesh.
- The docs no longer say that any Zarr reader can decode a store; only
  zarr-python reads the geometry arrays.

### Migration

- 0.10 stores are read as they are. Before writing to one, run
  `zarr_vectors.building.migrate_0_11(path)` (`dry_run=True` counts first).
  0.10 releases cannot read a migrated store.
- Upgrade zarr to 3.1.6 or later.
- A pipeline that writes the links of one chunk from several processes, one per
  neighbour offset, must give each chunk to one process: those links now share a
  cell. Threads of one process may still do so.
- A pipeline that validates its output may now see errors for damage that was
  passed before.

## [0.10.0] - 2026-11-25

### Changed

- Format 0.10.0: metadata follows the Zarr Vectors convention.
- The octree sharding codec is named `octree_sharding`.
- The LinkML schema is the convention's.

### Added

- `durable="deferred"` and `building.sync_store`, and group commit for durable
  writes.
- `shard_transaction(prefetch=True)`.
- Device (GPU) decoding of vertex fragment indices, and zstd checksum checks
  after device decode.

### Fixed

- Durability on Windows; `rechunk` keeps object ids and explicit links;
  `build_pyramid` rolls back every level on failure.

### Migration

- A 0.9.x store is refused until `building.migrate_metadata_0_10` has rewritten
  its metadata.

## [0.9.4] - 2026-11-17

### Added

- A dense object-index layout, optionally with int32 blocks.
- Array-form and GPU readers and writers, and the `gpu` extras.
- Shard transactions, a sharded object layer and row reservation for parallel
  writers.
- Attribute-chunked pyramids and rechunking.
- Bounded mesh reads; mesh, graph and skeleton reads by object id.
- Octree chunks (`to_octree`, `to_uniform`) and octree sharding.
- `durable=True` local writes.

### Changed

- `shard_shape` is a store-wide declaration that every allocation follows.

### Fixed

- A populated array is never deleted over a layout disagreement.
- Range reads work on Windows.
