# Links

## Terms

**Link**
: A record of `link_width` (`L`) endpoints: `L = 2` is an edge, `L = 3`
  a triangle face, `L = 1` a single-vertex reference. Endpoints may sit
  in different chunks and, when `delta != 0`, at different levels.

**Source chunk**
: The chunk of the endpoint a record is filed under. It is the array
  cell that holds the record.

**Relative offset** (`o_k`)
: The chunk-grid displacement from the source chunk to endpoint `k`, a
  signed `sid_ndim`-tuple. `o_0 = 0` and is not stored, so a record
  carries `L - 1` offsets.

**Segment**
: The records of one cell that share the same offsets, named by those
  offsets (`0.0.0`, `0.0.+1`). A cell holds one segment for each set of
  offsets its records have.

**Intra-chunk link**
: A link whose offsets are all zero. It is in the cell's all-zero segment.

**Level delta** (`<delta>`)
: A signed path segment: how many levels a record spans. `0` means all
  endpoints are at the owning level; `+N` means endpoints `1..L-1` are
  `N` levels coarser; `-N` means `N` levels finer. Written `"0"`,
  `"+1"`, `"-1"`, `"+2"`, ….

**Link attribute**
: Per-record data at `link_attributes/<name>/<delta>`, mirroring the link
  array cell for cell and segment for segment.

---

## Introduction

Each level stores its connectivity in one array per level delta:

```
links/<delta>                    ARRAY  one cell per source chunk
link_attributes/<name>/<delta>   ARRAY  mirrors the link array
```

Both are [per-chunk arrays](../layout/chunk_arrays.md) over the level's
chunk grid. A cell holds every record whose source is its chunk, grouped
into segments by where the other endpoints sit. Each stored `vi_k` is a
vertex index local to chunk `src + o_k`. An intra-chunk link and a
cross-chunk link differ only in the segment they are in.

So reading a chunk's links reads one cell, whatever their offsets, and
the number of arrays does not depend on how many neighbours a chunk
links to.

Worked example:
[`examples/07_multiscale_links.ipynb`](../../../examples/07_multiscale_links.ipynb).

---

## Technical reference

### Segment names

A segment name holds `link_width - 1` offsets, joined by `_`. Each offset
is `sid_ndim` signed components joined by `.`, written like `<delta>`
(`0`, `+1`, `-1`).

| Segment | `L` | Meaning |
|---------|-----|---------|
| `0.0.0` | 2 | intra-chunk edge |
| `0.0.+1` | 2 | edge to the neighbour along `+z` |
| `0.0.-1` | 2 | edge to the neighbour along `-z` |
| `0.0.+1_0.+1.0` | 3 | triangle spanning the source, `+z` and `+y` |
| `0.0.0_0.0.0` | 3 | intra-chunk triangle |
| `self` | 1 | no other endpoint; a name cannot be empty |

Build and parse segments with the helpers in
[`zarr_vectors/core/paths.py`](../../../zarr_vectors/core/paths.py):
`format_delta` / `parse_delta`, `format_offsets` / `parse_offsets`,
`intra_offsets`, `is_intra`, `links_group_path`, `links_path`,
`link_attributes_group_path`, `link_attributes_path`. `links_path` returns
`links/<delta>/<segment>`. No node has that path: the package's own `Group`
methods accept it and read or write that segment of `links/<delta>`.

`parse_offsets` rejects a segment unless:

1. it has exactly `link_width - 1` offsets, or is `self`;
2. every offset has exactly `sid_ndim` components;
3. `self` appears if and only if `link_width == 1`.

### Placement

`_cell_placements` in
[`zarr_vectors/spatial/boundary.py`](../../../zarr_vectors/spatial/boundary.py)
gives the permutations `sigma` a record is filed under
(`partition_records_by_offset` applies it to records,
`partition_link_arrays` to arrays). For each `sigma`:

| Item | Value |
|------|-------|
| Cell | chunk of endpoint `sigma[0]` (the source) |
| Offsets | `chunk(sigma[k]) - anchor(source)` for `k > 0` ([anchor](#cross-level-placement-the-anchor)) |
| Stored vertex indices | `[vi(sigma[0]), …, vi(sigma[L-1])]`, each local to its own chunk |
| `perm_idx` | `lehmer(sigma)`, when the segment has that column |

To decode, endpoint `k` is in chunk `anchor(src) + o_k` with the `k`-th
stored `vi`.

### `perm_idx`

A record is `L` ints, or `1 + L` (`[perm_idx, vi_0 … vi_{L-1}]`) when
the segment has a permutation column. `perm_idx` is a Lehmer code in
`[0, L!)` for `sigma`. Readers use it to restore input endpoint order
(face winding, edge direction).

[`links_has_perm`](../../../zarr_vectors/core/arrays.py) decides it from
the segment name and the array's metadata, so it is not stored:

```python
def links_has_perm(offsets, *, delta, directed, store):
    if is_intra(offsets):    return False   # identity placement
    if delta != 0:           return False   # source is always endpoint 0
    if store == "duplicate": return True    # each copy leads with a different endpoint
    return not directed                     # undirected sorts; directed does not
```

Intra-chunk records keep input order, since polyline traversal order is
data.

### Cell encoding

A cell (`encoding: "link_segments_v1"`) is the payload of each segment,
then a directory:

| Part | Type | Content |
|------|------|---------|
| payloads | bytes | Each segment's payload, end to end |
| offsets | `int8`, `int16` or `int32`, `[n, (L - 1) × sid_ndim]` | Each segment's offsets. In octree chunks a further column holds the [depth difference](../chunking/octree_chunks.md#links) when any segment has one |
| lengths | `uint32` or `uint64`, `[n]` | Each payload's length in bytes |
| `n` | `uint32` | Number of segments |
| `L - 1` | `uint8` | Offsets per segment |
| `sid_ndim` | `uint8` | Components per offset |
| widths | `uint8` | Bits 0-2: bytes per offset component (1, 2, 4). Bit 3: the depth column is present. Bits 4-7: bytes per length (4, 8) |
| version | `uint8` | `1` |

All values are little-endian, and the smallest widths that fit are used.
A reader starts from the last 8 bytes. The all-zero segment comes first
and the rest follow in name order (ASCII), so intra-chunk rows start at
byte 0. A segment without records is left out, and a cell without
segments is empty.

The payload of a segment depends on `delta == 0 and is_intra(offsets)`:

| Condition | Payload | Sidecar |
|-----------|---------|---------|
| `delta == 0` and offsets all zero | flat rows (`encode_ragged_ints`) | `link_fragments/<chunk>` |
| otherwise | self-describing ragged blob (`encode_ragged_blob`) | none |

[`link_fragments/<chunk>`](../layout/fragment_index_arrays.md) holds the
per-group row ranges of the flat rows. Link groups need not match the
chunk's vertex fragments.

`pack_link_cell`, `unpack_link_cell` and `link_cell_spans` in
[`zarr_vectors/core/link_cells.py`](../../../zarr_vectors/core/link_cells.py)
write and read a cell.

### `directed` and `store`

Both hold for the whole array.
[`write_links`](../../../zarr_vectors/core/arrays.py) raises `ArrayError`
if a write would change either while the array has other segments.

| Field | Value | Meaning |
|-------|-------|---------|
| `directed` | `false` (default) | Endpoints are sorted by `(chunk_coords, vi)`, so the stored offset is lexicographically positive and each record is stored once. |
| | `true` | Input order is data (for example fine→coarse pyramid links). No sort: `A→B` and `B→A` file under opposite offsets (`0.0.+1`, `0.0.-1`) in different cells. |
| `store` | `"canonical"` (default) | Each record is in one cell. Finding all links touching chunk `C` means reading the cells of every chunk that can reach `C`. |
| | `"duplicate"` | One copy per distinct incident chunk, each led by that chunk. All links touching `C` are in `C`'s cell, at up to `K`× the storage (`K` = chunks touched). `read_links` returns every copy. |

| `directed` | `store` | On disk |
|------------|---------|---------|
| `false` | `canonical` | one cell, sorted, `perm_idx` present |
| `false` | `duplicate` | one copy per incident chunk, `perm_idx` present |
| `true` | `canonical` | one cell, input order, no `perm_idx` |
| `true` | `duplicate` | one copy per incident chunk, `perm_idx` present |

### Endpoint order of skeleton links

| Writer | Family policy | Intra-chunk rows | Cross-chunk records |
|--------|---------------|------------------|---------------------|
| `write_graph(..., kind="skeleton")` | `directed: false`, `canonical` | `[child, parent]` | sorted with `perm_idx`; `read_links` returns `[child, parent]` |
| `write_skeleton_chunk`, `write_skeleton_cross_chunk_links` | `directed: true`, `canonical` | `[child, parent]` | `[child, parent]`, no `perm_idx` |

### Cross-level placement: the anchor

For `delta != 0` the source is always input endpoint 0, at the owning
level. Cross-level records are never sorted.

Levels may have different chunk grids: `LevelMetadata.chunk_shape` is an
optional per-level override, which
[`coarsen_level`](../../../zarr_vectors/multiresolution/coarsen.py) sets to
`source × chunk_scale_factor` (default factor 1). Chunk coordinates from
two such grids cannot be subtracted directly.

Example: root `chunk_shape = 100`, level-1 `chunk_shape = 200`. Both
rows have the target in the level-1 chunk after the one holding the
source:

| Source (level 0) | Target (level 1) | Naive `c_trg - c_src` | Anchored |
|---|---|---|---|
| chunk 3 = `[300, 400)` | chunk 2 = `[400, 600)` | `-1` | `+1` |
| chunk 1 = `[100, 200)` | chunk 1 = `[200, 400)` | `0` | `+1` |

[`anchor_chunk`](../../../zarr_vectors/spatial/boundary.py) maps the
source into the target level's grid first:

```
anchor = floor(c_src * r_src / r_trg)
o      = c_trg - anchor              # decode: c_trg = anchor + o
```

`r_L` is level `L`'s `chunk_shape` as an integer multiple of the root
`chunk_shape`
([`chunk_scale_from_root`](../../../zarr_vectors/core/metadata.py)).
This `r` is relative to the root; the `chunk_scale_factor=` argument of
`coarsen_level` is relative to the parent level. When `r_src == r_trg`, `anchor == c_src`. Floor division rounds toward
`-inf`, as negative chunk coordinates need.

All endpoints of a store share `sid_ndim`; a mismatch raises
`ArrayError`. One `<delta>` covers all non-source endpoints, so a record
spanning three levels (such as a triangle at `(N, N, N+1)`) cannot be
stored.

### Enumeration order

Records are read in order of segment name (ASCII sort), then cell,
then write order within a cell. `+` and `-` sort before `0`, so the
intra segment comes last, although it is first in the cell:

```python
sorted(['0.0.0', '0.0.+1', '0.0.-1', '+1.0.0', '-1.0.0'])
# ['+1.0.0', '-1.0.0', '0.0.+1', '0.0.-1', '0.0.0']
```

[`read_links`](../../../zarr_vectors/core/arrays.py) and
`read_link_attributes` use the same order; it is what aligns attribute
rows with link records. `write_link_attributes` without a
`LinkPartition` expects `attr_data` in this order. Pass the
`LinkPartition` returned by `write_links` to give data in input order.
Under `store="duplicate"` the partition is required.

### Metadata

Each array stores these keys in its `zarr_vectors` attribute, beside
`"zarr_conventions": [{"uuid": "66268a61-7833-4995-bbcb-233bb417dae5"}]`.

`links/<delta>`:

```javascript
{
  "kind":        "links",
  "nonempty_chunks": ["0.0.0", "1.0.0"],
  "level_delta": 0,
  "link_width":  2,
  "directed":    false,
  "store":       "canonical",
  "sid_ndim":    3,
  "dtype":       "int64",
  "encoding":    "link_segments_v1",
  "segments":    {"0.0.0": {}, "0.0.+1": {}},
  "num_links":            12,   // logical record count
  "num_physical_records": 12    // stored rows; > num_links under "duplicate"
}
```

`segments` names every segment that occurs in any cell. A segment's
object holds the fields in which it differs from the array (`dtype`,
`row_shape`), usually none.

`link_attributes/<name>/<delta>`:

```javascript
{
  "kind":        "link_attribute",
  "nonempty_chunks": ["0.0.0", "1.0.0"],
  "level_delta": 0,
  "name":        "weight",
  "dtype":       "float32",
  "row_shape":   [],            // per-record shape; [] for a scalar
  "encoding":    "link_segments_v1",
  "segments":    {"0.0.0": {}, "0.0.+1": {}},
  "num_links":   12
}
```

### Stores of format 0.10

Format 0.10 stored each segment as an array of its own, at
`links/<delta>/<offsets>/`, under a group that held the shared fields
(`kind` `"links_family"`). The payload bytes are the same. This package
reads that layout and refuses to write to it; see
[Migrating from 0.10](../layout/root_metadata.md#migrating-from-010).

### Parallel writes and counts

`write_links` keeps `num_links` and `num_physical_records` up to date.
The per-cell writer `write_link_cells` does not; one
[`finalize_links`](../../../zarr_vectors/core/arrays.py) call sets them
afterwards and rebuilds `nonempty_chunks`. Under `duplicate` it counts
logical records by deduplicating decoded records.

In an unsharded array each cell is its own object. Workers that own
disjoint sets of source chunks can write in parallel; two processes must
not write the same cell, even different segments of it, because a write
reads the cell, replaces its segments and writes it back. In format 0.10
each segment was an array, so a process per segment was safe; it no longer
is. Threads of one process may write different segments of a cell: the
package makes them take turns. Workers pass `record_presence=False`,
because `nonempty_chunks` is shared by the whole array.
`create_links_family` creates the array with no segments.

### Reading

```python
from zarr_vectors.core.store import get_resolution_level, open_store
from zarr_vectors.building import (
    read_links, read_link_attributes, read_links_for_tuple,
    read_chunk_links, list_link_deltas, list_link_offsets,
)

root = open_store("graph.zarrvectors")
lg   = get_resolution_level(root, 0)

records = read_links(lg, delta=0)                       # whole family
weights = read_link_attributes(lg, "weight", delta=0)   # aligned to records
print(list_link_deltas(lg))            # e.g. [0, 1]
print(list_link_offsets(lg, 0))        # intra sorts last
```

`read_links` returns `[]` when the family is absent or has no policy.
`read_chunk_links` reads one cell. `read_links_for_tuple` reads only the
records spanning an exact `L`-chunk tuple. For an undirected `canonical`
family at `delta == 0` the tuple may be in any order; for any other
family it must lead with input endpoint 0's chunk.

### Validation

From [`zarr_vectors/validate/consistency.py`](../../../zarr_vectors/validate/consistency.py)
(see [L3 consistency](../validation/l3_consistency.md)). L1 lists the
deltas under `links/` and checks nothing else.

L3, for every `links/<delta>` with a `sid_ndim`:

| Check | Applies to |
|-------|------------|
| Every segment name parses against `sid_ndim` and `link_width` | all families |
| No offset is lexicographically negative; offsets are non-decreasing across the name | undirected, `canonical`, `delta == 0` only |
| `num_physical_records`, if present, equals the rows `read_links` returns | all families |
| Every endpoint chunk exists in the level's chunk grid | `delta == 0` |
| The source-side endpoint chunk exists in the level's chunk grid | `delta != 0` |
