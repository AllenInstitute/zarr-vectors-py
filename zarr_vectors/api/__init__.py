"""The data-oriented public API.

This package and :mod:`zarr_vectors.building` are supported: they do not
change without a deprecation.  :func:`zarr_vectors.stability`
reports the tier of any other module.

The names are re-exported from :mod:`zarr_vectors` itself, so the usual
spelling is::

    import zarr_vectors as zv

    ds = zv.open("scan.zarrvectors")
    result = ds.select(bbox=(lo, hi)).read()
"""

from __future__ import annotations

from zarr_vectors.api.dataset import (
    Dataset,
    FormatError,
    aopen,
    create,
    open,
    open_or_create,
    require_format,
)
from zarr_vectors.api.edit import EditPlan
from zarr_vectors.api.grid import CellRef, CellSet, Grid, GridCapacity
from zarr_vectors.api.level import Level
from zarr_vectors.api.objects import ObjectCatalog
from zarr_vectors.api.result import Attributes, ReadError, ReadResult
from zarr_vectors.api.schema import (
    AttributeSpec,
    Axis,
    Layout,
    Schema,
    SchemaConflict,
    SizeHints,
    StorageOptions,
)
from zarr_vectors.api.select import Query, Selection


def coarsen_methods() -> tuple[str, ...]:
    """The names ``build_pyramid(method=...)`` accepts.

    The built-in ``"per_object"`` plus every strategy registered by an
    imported package, sorted.
    """
    from zarr_vectors.constants import COARSEN_PER_OBJECT
    from zarr_vectors.multiresolution.registry import (
        registered_coarsen_strategies,
    )

    return tuple(sorted({COARSEN_PER_OBJECT, *registered_coarsen_strategies()}))

# Aliases for callers who do not `import zarr_vectors as zv` and would
# otherwise shadow the builtin.
open_dataset = open
create_dataset = create

__all__ = [
    "AttributeSpec",
    "Attributes",
    "Axis",
    "CellRef",
    "CellSet",
    "Dataset",
    "EditPlan",
    "FormatError",
    "Grid",
    "GridCapacity",
    "Layout",
    "Level",
    "ObjectCatalog",
    "Query",
    "ReadError",
    "ReadResult",
    "Schema",
    "SchemaConflict",
    "Selection",
    "SizeHints",
    "StorageOptions",
    "aopen",
    "coarsen_methods",
    "create",
    "create_dataset",
    "open",
    "open_dataset",
    "open_or_create",
    "require_format",
]
