API reference
=============

Two surfaces are supported:

- :doc:`api` (``zarr_vectors.api``) is for **using** data: opening a store,
  selecting a region or objects, reading and editing. It works in bounds,
  axes, geometry kinds and levels, not chunks or shards. Its names are
  re-exported from ``zarr_vectors``.
- :doc:`building` (``zarr_vectors.building``) is for **making** stores:
  ingest converters, pyramid builders, exporters. It names cells, bins,
  shards and arrays directly.

``zarr_vectors.constants`` (:doc:`constants`), ``zarr_vectors.typing``
(:doc:`typing`), ``zarr_vectors.headers`` (:doc:`headers`) and
``zarr_vectors.exceptions`` are also supported. ``exceptions`` has no page:
its classes are named in the signatures that raise them. Converters for
LAS, TRK, SWC, OBJ and other formats are in the companion package
``zarr-vectors-tools``.

Other modules
-------------

``zarr_vectors.types`` (:doc:`types`) and ``zarr_vectors.validate``
(:doc:`validate`) are **undecided**: treat them as internal. The
``write_*`` functions in ``types`` are supported through
``zarr_vectors.building``.
``zarr_vectors.composite``, ``zarr_vectors.octree_chunks`` and
``zarr_vectors.gpu`` are also undecided and have no page; reach the GPU
extension through ``device=`` (see :doc:`../how_to/gpu`).

``zarr_vectors.core``, ``.encoding``, ``.spatial``, ``.lazy``, ``.ops``,
``.sharding``, ``.multiresolution``, ``.rechunk`` and the underscore
modules are **internal** and change without notice. Import the names the
package re-exports from them (``stability``, ``require_api``,
``FEATURES``, ``runtime_capabilities``, ``__api_version__``,
``__version__``) from ``zarr_vectors``.

Asking at runtime
-----------------

:func:`zarr_vectors.stability` gives a name's tier::

    >>> import zarr_vectors as zv
    >>> zv.stability("zarr_vectors.api")
    'supported'
    >>> zv.stability("zarr_vectors.core.arrays")
    'internal'

It answers for the module containing a dotted name. A name on the
top-level package, such as ``zarr_vectors.open``, is ``'supported'`` if it
is in ``zarr_vectors.__all__`` and ``'internal'`` otherwise. A name that
does not exist raises ``KeyError``. :func:`zarr_vectors.require_api` checks an
API version range or feature names from :data:`zarr_vectors.FEATURES`.

Names frozen until 1.0
----------------------

These names will not change signature before 1.0, so a library that
pins ``zarr-vectors>=X,<1`` can rely on them. A function or method keeps
its positional parameters and keyword names, and may gain optional
keyword arguments. A property or field keeps its name and meaning. For
``Level.select``, which takes ``**kw``, the promise covers the
``Selection`` field names it accepts (``bbox``, ``objects`` and the
rest).

- ``zarr_vectors.open``
- ``zarr_vectors.create``
- ``zarr_vectors.Schema``
- ``zarr_vectors.Layout``
- ``zarr_vectors.Axis``
- ``zarr_vectors.Dataset.kind_of``
- ``zarr_vectors.Dataset.level``
- ``zarr_vectors.Dataset.headers``
- ``zarr_vectors.Dataset.metadata``
- ``zarr_vectors.Level.vertex_count``
- ``zarr_vectors.Level.objects``
- ``zarr_vectors.Level.groups``
- ``zarr_vectors.Level.select``
- ``zarr_vectors.ObjectCatalog.__getitem__``
- ``zarr_vectors.ObjectCatalog.count``
- ``zarr_vectors.ObjectCatalog.ids``
- ``zarr_vectors.api.groups.GroupCatalog``
- ``zarr_vectors.api.groups.GroupCatalog.name_rows``
- ``zarr_vectors.api.groups.ObjectGroup.members``
- ``zarr_vectors.ReadResult.positions``
- ``zarr_vectors.ReadResult.parts``
- ``zarr_vectors.ReadResult.part_objects``
- ``zarr_vectors.ReadResult.attributes``
- ``zarr_vectors.ReadResult.errors``
- ``zarr_vectors.headers.HeaderRegistry.get``
- ``zarr_vectors.headers.HeaderRegistry.add``

Other names in the supported modules are supported, so they change only
with a deprecation path, but they are not frozen. The list is also
``zarr_vectors._stability.FROZEN``.

Pages
-----

.. toctree::
   :maxdepth: 1

   api
   building
   zarr_vectors
   constants
   typing
   headers
   types
   validate
