# Performance: which settings to use

Which layout, sharding, compression and pyramid settings to choose, and what
each costs.

**Read the numbers as ratios.** They were all measured on one machine (a
shared 64-core Linux server with a local NVMe disk, load 13 to 31) with
zarr 3.4.2 and zarr-vectors 0.10.0. "50 ms per request" means a delay added
to a local store, not a real object store. Nothing was measured on S3, GCS or
Azure, on a GPU, or above 10^7 vertices. Later releases change some of the
storage these figures depend on, so measure your own case before relying on an
absolute value.

## In short

| Choice | Use |
|--------|-----|
| Layout | Always set one. Without it, and without a size hint, a store is one chunk. |
| Chunks | Small enough that a query touches little; more than about 10^4 chunks makes writing and metadata expensive. |
| Compression | `zstd`. `zv.create` uses it by default; `write_*` functions do not. |
| Sharding | Shard to cut the number of files and requests. Keep the shard small for meshes and graphs. |
| Pyramid | Pass `cross_level_depth=0` unless you need links between levels. |

## Layout

With no `layout=` and no size hint, the whole store is one chunk and every box
query reads all of it. A box of side 50 in a 1000-wide space:

| Data | Layout | Files | Returned | Time |
|------|--------|-------|----------|------|
| 20,000 streamlines | one chunk (default) | 13 | all 20,000 | 0.19 s |
| 20,000 streamlines | `cells=8` | 3,088 | 251 | 0.06 s |
| 5 million points | one chunk (default) | 8 | 583 points | 0.17 s |
| 5 million points | `cells=8` | 1,030 | 583 points | 0.01 s |

More chunks are not free. Writing 10^6 points:

| Grid | Write, unsharded | Write, shard 4 | Files unsharded | Stored / raw |
|------|------------------|----------------|-----------------|--------------|
| 8^3 | 0.34 s | 0.39 s | 1,542 | 1.00 |
| 16^3 | 1.73 s | 2.41 s | 12,294 | 1.03 |
| 32^3 | 12.1 s | 17.7 s | 98,310 | 1.26 |

See [Choosing a layout](choose_chunk_and_bin.md).

## Compression

A mesh of 10^6 vertices takes 63.8 MB uncompressed and 18.7 MB
with `zstd` (in the octree-sharded layout; links are most of the difference).
Pass `compressor="zstd"` to the `write_*` functions.

The `blosc` preset (bitshuffle) was larger than `zstd` on points, lines and
graphs, and smaller only on meshes. `blosc` with byte shuffle was 3 to 16 %
smaller than `zstd` on points, lines and meshes, and about 4 % larger on the
graph; pass it as a codec list if size matters (see
[Codec pipeline](../spec/foundations/codec_pipeline.md)).

## Sharding

Sharding packs many cells into one object. It cuts files and read requests; it
does not make the data smaller.

For 2 million points in 512 cells, at 50 ms per request:

| Query | Points | Points, shard 4 |
|-------|--------|-----------------|
| Box of 1 cell | 0.70 s | 0.56 s |
| 1 object | 0.97 s | 0.80 s |
| 100 objects | 1.67 s | 0.93 s |
| Whole store | 1.72 s (2,079 requests) | 0.72 s (131 requests) |

The costs:

- **Writes are slower.** Up to 1.5 times at 32^3 chunks (table above).
- **The shard index can dominate meshes and graphs.** Each link array of a
  shard holds an index entry for every cell of the shard. The 10^6-vertex mesh
  above, with `zstd`:

  | Shard | unsharded | 4 | 8 | 16 | 32 |
  |-------|-----------|---|---|----|----|
  | Store, MB | 18.4 | 22.8 | 30.5 | 44.8 | 57.3 |

  A graph at shard 32 took 25.5 MB against 16.6 MB unsharded. For a mesh or
  graph, set a small shard rather than accepting the automatic one, which can
  pick 32.
- **Parallel writers must own whole shards.** Give each task whole shards, not
  whole cells: two tasks writing cells of one shard lose data. See
  [HPC pipelines](hpc_pipelines.md).

Octree sharding (`zarr-octree`) keeps the index small (18.7 MB at shard 32 for
the mesh above), but it is not on PyPI, needs Python 3.12 or later, and no
reader outside Python implements it. See
[Sharding](../spec/chunking/sharding.md).

## Pyramids

By default `build_pyramid` also stores links between adjacent levels, and they
are most of the pyramid. For 10^6 vertices and three levels at factor 2, size
relative to level 0:

| Data | default | `cross_level_depth=0` |
|------|---------|-----------------------|
| Points | 3.6 times | 1.0 times |
| Polylines | 5.3 times | 2.0 times |

Pass `cross_level_depth=0` if your viewer only switches between levels.
`build_pyramid` holds the level in memory: plan for 22 to 28 times the raw
size of the data.

## Writing

Writing points with one attribute on an 8^3 grid:

| Vertices | Time | Peak memory / raw data |
|----------|------|------------------------|
| 10^6 | 0.34 s | 5.5 times |
| 10^7 | 1.55 s | 4.4 times |

Write a level in one call. The `add_*` methods cannot append.
