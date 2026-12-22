# Codec pipeline

The Zarr v3 codecs a store's arrays declare, the compression choices
`zarr-vectors-py` offers, and Draco, an optional mesh encoding inside
chunk cells.

## Terms

**Codec**
: A Zarr v3 transformation applied to chunk data on write and reversed
  on read, listed in `codecs` in an array's `zarr.json`. The
  array-to-bytes codec (`vlen-bytes` or `bytes`) comes first; a
  compressor such as `zstd`, `blosc` or `gzip` may follow.

**`sharding_indexed`**
: The Zarr v3 sharding codec. It packs several cells into one stored
  object with an index. See [Sharding](../chunking/sharding.md).

**Encoding**
: The `encoding` attribute of a `vertices` array: `"raw"` (positions as
  little-endian values of the array's `dtype`) or `"draco"` (each cell
  holds a Draco bitstream). It is not a Zarr codec.

## Introduction

Every array uses only codecs that zarr-python 3 provides (`zarr>=3.1.6`,
`numcodecs>=0.12`). The per-chunk cells, and some object arrays, have the
data type `variable_length_bytes`, which few Zarr implementations read:
see [Reader support](#reader-support).
An unwritten cell of a per-chunk array reads as empty bytes; absent rows
of object attributes hold the array's `fill_value` (see
[Object attributes](../object_model/object_attributes.md)).
Compression is chosen when an array is created and does not change.
Draco is applied by the mesh writer inside each `vertices` cell; Zarr
sees the result as ordinary variable-length bytes.

## Technical reference

### Codecs by array kind

| Array kind | Array-to-bytes | Compressor |
|------------|----------------|------------|
| Per-chunk arrays (`vertices`, `vertex_fragments`, `link_fragments`, links, vertex, fragment and link attributes) | `vlen-bytes` | the writer's `compressor` (none by default) |
| Object-index integer arrays (for example `object_index/object_ids`) | `bytes` | `zstd` at level 9 or higher, unless the write session sets another (`manifest_codecs` in `zarr_vectors/core/dense_manifests.py`) |
| Other fixed-size arrays (`object_attributes/<name>`, `object_index/manifests`) | `bytes` or `vlen-bytes` | the write session's compressor |

### The `compressor` argument

The type writers and `create_store` take `compressor`, resolved by
`zarr_vectors.encoding.compression.resolve_compressor`:

| `compressor` | Codecs after `vlen-bytes` |
|--------------|---------------------------|
| `None` (default), `"none"`, `False` | none |
| `"zstd"` | `{"name": "zstd", "configuration": {"level": 0, "checksum": true}}` |
| `"blosc"` | `{"name": "blosc", "configuration": {"cname": "zstd", "clevel": 5, "shuffle": "shuffle", "typesize": 4, "blocksize": 0}}` |
| a list of codec dicts | the list as given |

Any other value raises `ValueError`. Every per-chunk array a call
creates gets the same codecs; there is no per-array choice. `zarr_vectors.create()` uses
`Layout(compression="auto")`, which resolves to `"zstd"`, or to the
`ZARR_VECTORS_COMPRESSION` environment variable when it is set.

`"checksum": true` ends each zstd frame with 4 bytes that every zstd reader
checks, so a changed byte raises `DamagedDataError` instead of reading as wrong
numbers. Uncompressed and `"blosc"` cells carry none. A codec list is used as
given: add `"checksum": true` to a `zstd` entry, or `{"name": "crc32c"}` at the
end of the list. An array keeps the codecs it was created with, so a store
written before 0.11 gains checksums only when it is written again.

```python
import json

import numpy as np
from zarr_vectors.types.points import write_points

rng = np.random.default_rng(0)
positions = rng.uniform(0, 200, (500, 3)).astype(np.float32)

write_points("gzip.zarrvectors", positions,
             chunk_shape=(100.0, 100.0, 100.0),
             compressor=[{"name": "gzip", "configuration": {"level": 5}}])
print(json.load(open("gzip.zarrvectors/0/vertices/zarr.json"))["codecs"])
```

```
[{'name': 'vlen-bytes', 'configuration': {}}, {'name': 'gzip', 'configuration': {'level': 5}}]
```

### With sharding

A sharded array has a single `sharding_indexed` codec. Its
configuration holds the per-cell codecs and an index encoded with
`bytes` and `crc32c`. For `compressor="zstd"` and `shard_shape=2` on a
3-D store:

```json
[{"name": "sharding_indexed",
  "configuration": {
    "chunk_shape": [1, 1, 1],
    "codecs": [{"name": "vlen-bytes", "configuration": {}},
               {"name": "zstd", "configuration": {"level": 0, "checksum": true}}],
    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                     {"name": "crc32c"}],
    "index_location": "end"}}]
```

The array's `chunk_grid` then has chunk shape `[2, 2, 2]`. An octree
store uses the `zarr_octree_sharding` codec from the `zarr-octree`
package instead; see [Octree chunks](../chunking/octree_chunks.md).

### Draco mesh encoding

`write_mesh(..., encoding="draco", draco_quantization_bits=11)` writes
each chunk's vertices and intra-chunk faces as one Draco bitstream in
the chunk's `vertices` cell, and sets `"encoding": "draco"`. Faces that
cross chunks stay in `links/`.

- Draco applies only to 3-D triangle meshes. A store of another
  dimensionality is written `"raw"`; faces that are not triangles raise
  `ArrayError`.
- Vertex and face order are kept (Draco sequential order), because
  boundary faces and vertex attributes name vertices by row. The array
  says so with `"vertex_order": "preserved"`. zarr-vectors 0.10 and earlier
  let Draco reorder vertices and wrote no such key: the boundary faces and
  vertex attributes of those stores refer to the wrong vertices, readers
  warn, and the store has to be written again from the source.
- Positions are quantised to `draco_quantization_bits` (default 11)
  relative to the chunk's bounding box, so they are lossy. The Draco
  compression level is fixed at 7.
- A chunk is a single fragment shared by all its objects, so
  `read_mesh(object_ids=...)` raises `ArrayError`.
- Encoding needs `DracoPy` (extra `zarr-vectors[draco]`); without it
  `DracoError` is raised. The `draco_encoder` tool is not used, since it
  merges duplicate points. Decoding takes `DracoPy` or `draco_decoder`.
- `read_mesh`, `Dataset` mesh reads and `validate` decode the cells. Code
  that reads vertex rows chunk by chunk (`read_chunk_vertices`, `cells()`,
  `build_pyramid`, edits) raises `ArrayError` on a Draco level.

See [Mesh](../geometry_types/mesh.md).

### The `vlen-bytes` serializer

The Zarr v3 specification of variable-length bytes is not final.
zarr-python writes the data type as `variable_length_bytes` and emits
`UnstableSpecificationWarning` when it creates such an array or rewrites
its metadata. `zarr_vectors` silences that warning around its own zarr
calls only, so your own arrays still warn. Stores may need re-encoding if
the final specification is incompatible.

[zarr-extensions](https://github.com/zarr-developers/zarr-extensions/tree/main/data-types)
registers this data type under the name `bytes`. zarr-python 3.2.1 and
3.4.2 open an array whose metadata says `"data_type": "bytes"`, but write
`variable_length_bytes`; tensorstore 0.1.87 reads neither name.

### Reader support

| Array | zarr-python 3 | tensorstore 0.1.87 | zarrs-python 0.2.4, strict |
|-------|---------------|--------------------|----------------------------|
| Numeric arrays (`object_index/object_ids`, `object_attributes/<name>`, the dense object index) | yes | yes | yes |
| `variable_length_bytes` arrays (all per-chunk arrays, sharded or not; the vlen `object_index/manifests` and `groups`) | yes | no | no |
| Arrays of a level with [octree chunks](../chunking/octree_chunks.md) | only after `import zarr_vectors`, which registers their codec | no | no |
| Arrays of a store with octree sharding | only with `zarr-octree` installed | no | no |

The two "no" columns are one gap: neither implements the data type. So no
vertex or link of a store can be read with them. zarrs-python without
`codec_pipeline.strict` appears to work because it hands the array to
zarr-python's own pipeline. `tests/test_interop.py` checks the first two
rows against whichever readers are installed.

### Validation

No level inspects codec lists. Level 3 (`validate/consistency.py`)
decodes cells, so a cell that cannot be decoded is reported there. See
[Validation](../validation/overview.md).
