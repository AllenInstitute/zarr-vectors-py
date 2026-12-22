# L3: Consistency validation

## Terms

**Consistency check**
: A check that reads array data and verifies that one array agrees with
  another. L3 reads every chunk of every level.

**Directory-name invariant**
: A property L3 checks by parsing an `<offsets>` array name instead of
  reading records (see [Links](../object_model/links.md)).

## Introduction

L3 reads every chunk and checks that the arrays agree with one another.
It catches writer bugs, rechunking errors and hand edits. Its cost grows
with the store.

## Technical reference

L3 is `validate_consistency` in `zarr_vectors/validate/consistency.py`.
Each check adds a message to the `ValidationResult` (see
[Validation overview](overview.md#validationresult-api)). Malformed
fragment-index blobs show up as decode errors. Messages start with
`resolution_N:`, left out below.

### Levels and chunks

| Check | Severity | Message | When it fires |
|-------|----------|---------|---------------|
| The level opens | error | `cannot open: ...` | |
| The level has chunks; otherwise the level is skipped | warning | `no chunk data` | |
| The vertex cell and fragment index decode (a Draco cell must decode) | error | `chunk <c> decode failed: ...` | |
| The vertex cell holds exactly the rows its fragments cover | error | `chunk <c> holds <n> vertex rows but its fragments cover <m>` | a warning when there are extra rows and the level has no vertex attributes |
| Every vertex attribute array has a cell where the chunk has vertices | error | `attribute '<a>' has no cell for chunk <c>, ...` | |
| The cell holds one row of the attribute's width per vertex | error | `attribute '<a>' chunk <c> holds <b> bytes, not <m> rows of its <dtype> width` | |
| Positions are finite | warning | `chunk <c> has <n> vertices with NaN/Inf` | not for Draco |
| Positions lie in the chunk's box (upper edge and float rounding allowed) | warning | `chunk <c> has <n> vertices outside its box` | not for Draco |
| `chunk_shape` is the one the cells were written with | error | `chunk_shape <s> does not match the stored chunks: ...` | vertices are outside their boxes, and the cell grid does not span the store bounds or a whole chunk is outside |
| The fragments tile the vertex buffer | error | `fragments_tile is set but chunk <c> does not tile its buffer` | level has `fragments_tile`; once per level |
| Intra-chunk links are filed by vertex fragment | error | `link_fragments_aligned is set but chunk <c>'s intra-chunk links are not filed by vertex fragment` | level has `link_fragments_aligned`; once per level |
| `vertex_count` equals the rows the fragments cover (not their summed lengths, since fragments may share rows) | error | `metadata vertex_count=<v>, actual=<n> stored vertex rows` | level has `vertex_count` |
| `vertex_count` is not a `0` placeholder on a level with rows | warning | `metadata vertex_count=0 (not recorded), actual=<n> stored vertex rows` | level has `vertex_count = 0` |
| A chunk has no more fragments than bins | error | `chunk <c> has <n> fragments, exceeds bins_per_chunk product <m>` | point cloud only (below) |
| Each fragment's points lie in its bin (tolerance `1e-4`) | warning | `chunk <c> fragment[<i>] has <n> points outside bin <b> bounds` | point cloud only (below); first three chunks of each level |

Messages that repeat per chunk or object are listed five times per level,
then counted: `<n> more <kind> problems not listed`.

The two bin checks run only when `geometry_types` has `point_cloud` and
no `line`, `polyline`, `streamline`, `graph`, `skeleton` or `mesh`, the
level has no `object_index/`, and some axis has more than one bin per
chunk. Bins per chunk come from the level's chunk shape and a bin shape:
at level 0 the root `base_bin_shape`; at a coarser level its own
`bin_shape`. A coarse level that records no `bin_shape` skips both
checks, as do bins that do not tile the chunk.

### Object index

| Check | Severity | Message |
|-------|----------|---------|
| A dense index (`object_index/` `layout` is `dense_manifests_v1`) has its three arrays, no vlen `manifests`, and the dtypes and shapes in [Object manifest](../object_model/object_manifest.md#validation) | error | one per problem, such as `manifest_spans has a negative count` |
| Every manifest entry names a chunk present at the level | error | `obj <id> refs non-existent chunk <c>` |
| Every manifest entry's fragment index is below the chunk's fragment count | error | `obj <id> refs fragment_idx=<f> >= <n>` |

| `num_objects` equals the manifest rows and the `object_ids` rows | error | `object_index num_objects=<n> but it holds <m> manifest rows` |
| `num_present` equals the non-empty manifests | error | `object_index num_present=<n> but <m> manifests are non-empty` |
| Every object attribute has `num_objects` rows | error | `object attribute '<a>' has <m> rows for <n> objects` |
| Every group member is an object of the level (in `object_ids`) | error | `group <g> has <n> members that are not objects of this level (...)` |

An append that stopped before its commit leaves rows past `num_objects`,
which the count checks report.


### Links

Each `links/<delta>/` family is checked with the `link_width`,
`sid_ndim`, `directed` and `store` of its group. A family whose metadata
cannot be read, or whose `sid_ndim` is `0`, is skipped. All findings
are errors; messages start with `links[delta=<d>]`.

| Check | Message | When it fires |
|-------|---------|---------------|
| The `<offsets>` name parses | `offsets segment '<s>' malformed: ...` | |
| No offset is lexicographically negative | `segment '<s>' offset <i> is lexicographically negative; ...` | undirected, `canonical`, `delta == 0` |
| The offsets in a name are non-decreasing | `segment '<s>' offsets are not non-decreasing; ...` | undirected, `canonical`, `delta == 0` |
| `num_physical_records` equals the rows on disk, every copy counted | `num_physical_records=<n> != <m> rows on disk` | the family records it |
| Each record's source chunk (endpoint 0) is present | `refs non-existent source chunk <c>` | |
| Every other endpoint's chunk is present, at the level `delta` away | `refs non-existent chunk <c>` | that level exists and has no octree chunks |
| Every endpoint's vertex row is in its chunk (not negative, below the chunk's rows) | `<n> records name a vertex row outside their chunk (endpoint <e>), ...` | |

### Octree levels

A level with octree chunks replaces all the checks above with these.
All are errors unless marked. The
object count, object attribute and group checks above apply too.

- The level is not part way through a conversion.
- The leaf and cell tables read. Every leaf, and nothing else, has a
  vertex chunk at its anchor, with the vertex and fragment counts both
  tables give. The cell table names only existing leaves.
- `vertex_count` matches the leaves.
- Manifests name a leaf's anchor and a fragment it holds.
- There is no cross-level link family. Each link joins stored leaves at
  rows they hold; `num_physical_records` matches.
- `vertices/` carries the octree marker codec (warning).
- No leaf is wider than `max_leaf_cells`. On a sharded level each leaf
  lies inside one shard (warning when no `max_leaf_cells` is set; not
  checked for a level converted with `fit_shards=False`).

### Example

A line store with one vertex chunk deleted and a wrong
`num_physical_records`:

```
Level 3 validation: FAIL
  23 passed, 0 warnings, 2 errors
  ERROR: resolution_0: fragments_tile is set but chunk (-1, -1, 2) does not tile its buffer
  ERROR: resolution_0: links[delta=0] num_physical_records=400 != 388 rows on disk
```
