# Sharding

## Terms

**Shard**
: One storage object (a file, or an object in a bucket) holding the cells
  of several chunks of one per-chunk array.

**`shard_shape`**
: The number of chunk-grid cells per shard on each axis, for example
  `[4, 4, 4]` for 64 cells per shard. Counted in cells, not in coordinate
  units.

**Sharding codec**
: The Zarr v3 codec in an array's `zarr.json` that packs cells into
  shards: `sharding_indexed` (built into Zarr), or `zarr_octree_sharding`
  from the [zarr-octree](https://github.com/Andrew-Keenlyside/zarr-octree)
  package on a store marked octree.

**Shard index**
: The table in each shard giving the byte range of each cell, so a reader
  can fetch one cell without the whole shard.

---

## Introduction

Unsharded, each per-chunk array stores one object per non-empty chunk.
Many small objects are slow to list and copy, and costly on cloud
storage. Sharding packs a block of cells into one object.

Sharding changes only how bytes are packed: keys, cell contents,
compression and metadata are unchanged. `sharding_indexed` is a core Zarr v3 codec, so sharding adds no requirement
of its own. The cells of a per-chunk array are `variable_length_bytes`,
however, which today only zarr-python reads, sharded or not (see
[Reader support](../foundations/codec_pipeline.md#reader-support)).
zarr-vectors-py creates sharded arrays through
zarr-python's `shards=` argument, which needs zarr-python 3.2 or later. `zarr_vectors.sharding` is `internal`;
`zarr_vectors.building.shard_store` and `shard_object_layer` are
`supported`.

---

## Technical reference

### Declaring a shard shape

The root `zarr_vectors` block may hold `shard_shape`: an `int` for every
axis, or one value per spatial axis. Every per-chunk array allocated
afterwards is sharded with it, including arrays a worker creates on first
write. The default, `None`, is unsharded: one object per non-empty cell.
Because the unit is cells, one value holds at every pyramid level.

```python
from zarr_vectors.building import create_store

create_store("scan.zarrvectors", bounds=[[0, 0, 0], [1000, 1000, 1000]],
             chunk_shape=(200., 200., 200.), geometry_types=["point_cloud"],
             shard_shape=4)
```

The writers (`write_points`, `write_polylines`, `write_graph`, ...) take
the same argument; their default, `shard_shape="inherit"`, uses the root
value, and a value passed to a writer reaches only the arrays that call
creates. Each array's `zarr.json` says how that array is actually packed.
Compression (`compressor=`: `"zstd"`, `"blosc"` or a codec list) is
separate from sharding and defaults to none.

Every array carries a 16-byte index entry per cell of each shard it
touches, and meshes and graphs have many link arrays, so large shards can
make such a store several times bigger (a 1M-vertex mesh went from 18 MB to
57 MB at 32 cells per axis). Keep their shards at 8 cells per axis or fewer,
or use [octree shards](#octree-shards). Layouts chosen automatically by
`zarr_vectors.create` do this.

The shard is the unit of storage: writing one cell rewrites its shard.
Parallel workers that write cells of the same shard can lose each other's
updates, so give each worker whole shards, or write unsharded and run
`shard_store` once at the end. On a level with
[presence deferred](../layout/level_groups.md), writing a cell of a sharded
array raises `StoreError` unless it is inside `shard_transaction` or the level
was declared with `defer_presence(level, whole_shards=True)`.

### On disk

For a 5 × 5 × 5 chunk grid with shard shape 4, the `vertices` array's
`zarr.json` includes a Zarr chunk grid of one shard and a `sharding_indexed`
codec whose inner chunk is one cell:

```json
{
  "shape": [5, 5, 5],
  "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4, 4]}},
  "codecs": [{
    "name": "sharding_indexed",
    "configuration": {
      "chunk_shape": [1, 1, 1],
      "codecs": [{"name": "vlen-bytes", "configuration": {}}]
    }
  }]
}
```

Shard objects sit at `0/vertices/c/<i>/<j>/<k>`, indexed by shard: this
array has `ceil(5 / 4)³ = 8` shard objects in place of 125 cell objects.
The array's `zarr_vectors` object (`kind`, `nonempty_chunks`,
`chunk_grid_origin`, …) is kept, so listing a level's chunks reads no shard index.

### Octree shards

A store marked octree has `octree_sharding` in its root `zarr_vectors`
block (the codec configuration, `{}` for defaults) and in
`format_capabilities`. Its sharded arrays use zarr-octree's
`octree_sharding` codec (by default `"layout": "octree"`,
`"target": 100000.0`, `"unit": "bytes"`). Keys and cells are as with
`sharding_indexed`. Inside a shard, cells are stored in Z order in runs
of about `target` bytes, and the index has one row per stored cell plus
a run table. A partial read fetches one byte range per run it touches.
Reading or writing these arrays needs zarr-octree.

`create_store(..., shard_shape=..., octree_sharding={})` creates a store
marked octree; `octree_sharding` without `shard_shape` raises
`MetadataError`.

### Converting a store

| Function | What it does |
|----------|--------------|
| `shard_store(path, *, shard_shape=8, arrays=None, object_shard_rows=None, compressor=None)` | Repacks every per-chunk array of every level (or those in `arrays`) with `sharding_indexed`. Skips arrays already sharded with that shape. Does not write the root `shard_shape` |
| `unshard_store(path, *, arrays=None, compressor=None)` | Rewrites every sharded array as one object per cell. With `arrays=None`, clears the root `shard_shape`. Removes the octree marker once no octree array is left |
| `reshard(path, shard_shape, *, arrays=None, compressor=None)` | `shard_store` with the new shape, or `unshard_store` when `shard_shape` is `None` |
| `set_octree(path, octree=True, *, arrays=None)` | Marks the store octree and rewrites its sharded arrays with `octree_sharding`. `octree=False` reverses this. The store must be sharded with one shard shape, which is written to the root `shard_shape` if absent |
| `is_sharded(path)`, `get_shard_info(path)` | Report how the store's arrays are packed |

The per-chunk arrays are `vertices`, `vertex_fragments`, `link_fragments`,
`links/<delta>`, `vertex_attributes/*`, `fragment_attributes/*` and
`link_attributes/*/<delta>`. `arrays=` takes array paths. A tuple `shard_shape` must have the array's rank (one more axis
in an attribute-chunked store). Each array's cells are read into memory
before it is rewritten, one array at a time.

On an unsharded point cloud with a 5 × 5 × 5 chunk grid:

```python
from zarr_vectors.sharding import shard_store

shard_store("points.zarrvectors", shard_shape=4)
# {'arrays_sharded': 2, 'chunks_packed': 250, 'shard_shape': [4, 4, 4]}
```

Each array keeps its cell compressors (a `zstd` array stays `zstd`).
`compressor=` names others, as on `create_store`; `"none"` removes them.

The rewriting functions are coordinator operations: nothing else may
write the store meanwhile. They find cells both in each array's
`nonempty_chunks` list and by listing the store, so a list that lags
behind its writers drops nothing.

### Interrupted runs

`shard_store`, `unshard_store`, `reshard`, `set_octree`,
`shard_object_layer` and `rebin_level` never hold the only copy of the
data in memory. Each builds the new arrays in `<level>/__set_octree`
and then swaps them in. A run stopped during the build leaves the old
arrays in use. A run stopped during the swap leaves the level recorded
as `swapping`, and opening it raises `StoreError` until it is finished.
Either way, running any of these functions on the store again finishes
or discards the staged copy. The build needs free space for one extra
copy of the array being replaced.

### Icechunk

`shard_store`, `unshard_store` and `reshard` work on an Icechunk session
store. `set_octree` refuses to mark one, before changing anything:
zarr-octree reads a shard's index in a way Icechunk rejects for small
shards. Commit the session only after a call returns.

### The object layer

The object layer (`object_index/` arrays and `object_attributes/<name>`
columns) has no chunk grid: it is chunked in row buckets of 16,384 (index
arrays) or 65,536 (attribute columns, and a dense index's
`manifest_blocks`). It can be sharded along rows with `sharding_indexed`,
in shards of a positive multiple of 65,536 rows, so both bucket sizes
tile a shard; other counts raise `ArrayError`. Only each array's
`zarr.json` records this.

```python
from zarr_vectors.building import shard_object_layer, shard_store

shard_store("scan.zarrvectors", shard_shape=2, object_shard_rows=65536)
shard_object_layer(level_group, None)    # one object per bucket again
```

Writers that add an object-layer array use the level's existing object
shard size. Appending in small batches rewrites a whole shard each time,
so append in shard-sized blocks.

### Choosing how shards are read

`ZARR_VECTORS_SHARD_READER` selects how sharded arrays are read:

| Value | Behaviour |
|-------|-----------|
| `auto` (default) | `optimised`, for every sharding codec |
| `standard` | Local stores: each shard index once per batch, then one range per cell. Other stores: zarr's array API |
| `optimised` (or `optimized`) | Each shard index once per batch, cell byte ranges coalesced, on any store |
| `zarr` | zarr's array API only |

Any other value raises `ValueError` on the first sharded read.

`ZARR_VECTORS_COALESCE` selects which wanted cells of one shard share a byte
range read (`optimised` reader):

| Value | Behaviour |
|-------|-----------|
| `auto` (default) | Cells in offset order share a read while the gap is at most 64 KiB and the read at most 1 MiB. In an octree shard the cells of one run are never split, and whole runs are what the rule joins |
| `runs` | One read per run in octree shards, one per cell elsewhere |
| `none` | One read per cell |
| `gap:<bytes>:<span>` | As `auto` with these limits, ignoring runs |

### Validation

[`zarr_vectors.validate`](../validation/overview.md) reads sharded and
unsharded arrays alike and has no checks for `shard_shape`. On a level
with octree chunks, level 3 reports leaves that do not fit in one shard;
see [Octree chunks](octree_chunks.md#validation).
