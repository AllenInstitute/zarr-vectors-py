# Edit and delete

`Dataset.editing()` changes single vertices and whole objects in a store
opened for writing. Edits are queued and written when the block exits.

```python
import zarr_vectors as zv

ds = zv.open("tracts.zv", mode="r+")
with ds.editing() as edit:
    edit.move_vertex(object=7, index=3, to=[10.0, 20.0, 30.0])
    edit.set_attribute("intensity", object=7, index=3, value=0.5)
    edit.remove_vertex(object=7, index=0)
    edit.remove_object(12)
```

A vertex is named by `object=` and `index=` (its position along the
object), or by `at=` (a coordinate). Both address the store as the plan has
changed it so far: after `remove_vertex(object=7, index=0)` the next vertex
is `index=0`.

## What an edit changes

An edit acts on one vertex row. Every other vertex keeps its position and
its values of every vertex attribute, and the links, manifests and vertex
counts are updated to match.

| Edit | Effect on connectivity |
|---|---|
| Move | Links follow the vertex, also into another chunk. |
| Remove, on a polyline, streamline or line | The two neighbours are joined. |
| Remove, on a graph, skeleton or mesh | Edges and faces using the vertex are deleted. In a skeleton, its children become roots. |
| Add, on a polyline, streamline or line | The vertex is threaded between its neighbours. |
| Add, on a graph, skeleton or mesh | The vertex has no links until you add them. |

Through `EditSession.add_vertex`, an added vertex takes a value for each
attribute from `attrs=`. An attribute you do not name is filled with NaN
(floats), the smallest value (signed integers), the largest value
(unsigned integers) or `False`. An attribute name the store does not have
is an error.

## Removing an object

`remove_object` deletes the object's manifest and every vertex that no
other object uses, with their attributes and links, and drops the object
from its groups. It is gone from full reads, bounding-box reads, counts and
the object catalog. Its id is not reused.

Coarser pyramid levels that keep object ids lose the object too. If a
coarser level does not keep ids, the call is refused; open the plan with
`ds.editing(refresh_pyramid="batch")` to rebuild the pyramid instead.

## In place, or copy-on-write

Edits are made in place: ids do not change and every read sees one version.

With `ds.editing(in_place=False)` the first edit of an object copies it
under a new id and changes the copy. The original stays readable by its id,
so **a full read or a bounding-box read then returns both versions**.

```python
with ds.editing(in_place=False) as edit:
    edit.move_vertex(object=7, index=3, to=[10.0, 20.0, 30.0])
new_id = edit.new_id_of(7)
```

The copy holds the object's vertices, their attributes, the links among
them and its object attributes, and replaces the original in its groups.
Links to other objects or to other levels are not copied. `remove_object`
removes the object under either setting.

The lower-level `EditSession(root)` is copy-on-write unless you pass
`atomic=False`. A pure attribute edit made through it is applied in place.

## Coarser levels

Moving, adding and removing vertices changes level 0 only. The report lists
the levels left behind in `dirty_pyramid_levels`; pass
`refresh_pyramid="batch"` to rebuild them when the plan is written.

A refresh rebuilds each level with the parameters it was built with. A level
made by a method that did not record them is refused before anything is
removed. A level that drops objects chooses them again at random unless the
build recorded a `sparsity_seed`.

## If an edit is interrupted

An edit is prepared in memory, saved in the store as one array
(`_edit_journal`), and only then made. A process that is killed before the
save leaves the store as it was. One killed later leaves a store that warns
when it is opened for reading and fails validation; opening it for writing
completes the edit:

```python
zv.open("store.zarrvectors", mode="r+")
```

This covers a process that dies or a write that fails, not a power cut, after
which the file system may have saved the writes in another order. As with every
store without transactions, only one process may edit at a time. Icechunk
stores commit each edit by themselves.

## Edits that are refused

These raise `EditError` and write nothing:

- a position outside the store's chunk grid;
- an attribute name the store does not have;
- adding a vertex to a level chunked by an attribute;
- changing rows where a link family is stored in `duplicate` mode;
- any edit of a level with octree chunks.

## Renumbering ids after deletions

Deleted ids stay as empty rows. `zarr_vectors.ops.vacuum(root)` drops them
and renumbers the rest, using one mapping for every level, the groups and
the object attributes; `report.oid_remap` gives old to new. Ids kept in an
object-id table (segment ids, for example) keep their values. It refuses a
pyramid whose coarser levels do not keep object ids. If it is interrupted,
run it again to finish before reading or editing the store.
