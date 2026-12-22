# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning is described in
[docs/explanation/versioning.md](docs/explanation/versioning.md).

## [0.11.0] - Unreleased

### Added

- `py.typed`, so type checkers use the package's annotations.
- A reader-support table in the codec pipeline docs, a performance page, a
  versioning page and a contributing guide.
- CI on Python 3.13, macOS, Windows and the newest zarr, and a reader interop
  test.

### Changed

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

- `validate(level=3)` no longer fails every Draco mesh.
- The docs no longer say that any Zarr reader can decode a store; only
  zarr-python reads the geometry arrays.

### Removed

### Migration

- 0.10 stores are read as they are.
- Upgrade zarr to 3.1.6 or later.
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
