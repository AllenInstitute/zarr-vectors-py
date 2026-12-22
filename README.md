> [!NOTE]
> This package is under active development.

<img src="assets/zarr-vectors.png" alt="zarr-vectors" width="60%" />

**Tools for Zarr Vectors Data**

`zarr-vectors-py` reads, writes and validates vector geometry in the Zarr
Vectors format: point clouds, lines, streamlines, graphs, skeletons and
meshes, stored in chunked, multiscale Zarr v3 stores on disk or in the cloud.
It implements the [Zarr Vectors specification](https://github.com/AllenInstitute/zarr_vectors)
by Forrest Collman, Allen Institute for Brain Science.

```bash
pip install zarr-vectors
```

Requires Python 3.11 or later. File-format converters (LAS, PLY, TRK, SWC,
OBJ, ...) and their command-line tool are in the companion package
`zarr-vectors-tools`; this package installs no console scripts.

```python
import numpy as np
import zarr_vectors as zv

lines = [np.random.default_rng(i).uniform(0, 500, (50, 3)).astype("f4") for i in range(100)]
ds = zv.create("tracts.zarrvectors", schema=zv.Schema(
    bounds=((0, 0, 0), (500, 500, 500)), kind="polyline", layout=zv.Layout(cells=4)))
ds.add_polylines(lines, streamlines=True)

box = zv.open("tracts.zarrvectors").select(bbox=((0, 0, 0), (100, 100, 100))).read()
print(box.part_count, "streamlines,", len(box.positions), "vertices")
```

A read by box returns whole streamlines, those that pass through the chunks the
box touches.

Stores are written in format 0.10.0, whose metadata follows the
[Zarr Vectors convention](https://github.com/Andrew-Keenlyside/zarr-vectors).
A store written by 0.9.x is refused until you migrate it in place; only
its metadata is rewritten:

```python
from zarr_vectors.building import migrate_metadata_0_10

migrate_metadata_0_10("my_store.zarrvectors")
```

## Documentation

Full documentation: https://zarr-vectors-py.readthedocs.io/en/latest

- [Installation](https://zarr-vectors-py.readthedocs.io/en/latest/getting_started/installation.html): optional extras for cloud stores, Icechunk, Draco meshes and GPU arrays.
- [Quickstart](https://zarr-vectors-py.readthedocs.io/en/latest/getting_started/quickstart.html): create, write, query and validate a store.
- [Performance](https://zarr-vectors-py.readthedocs.io/en/latest/how_to/performance.html): which layout, sharding, compression and pyramid settings to use.
- [Versioning](https://zarr-vectors-py.readthedocs.io/en/latest/explanation/versioning.html): what changes between releases, and which stores a release reads.
- [Core concepts](https://zarr-vectors-py.readthedocs.io/en/latest/explanation/concepts.html): chunks, bins, fragments, objects and levels.
- [Specification](https://zarr-vectors-py.readthedocs.io/en/latest/spec/index.html): the format in full.

Changes between releases are in [CHANGELOG.md](CHANGELOG.md), and how to work
on the package in [CONTRIBUTING.md](CONTRIBUTING.md).
