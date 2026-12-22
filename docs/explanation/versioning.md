# Versioning and compatibility

Three version numbers, and what each promises.

| Number | Where | Changes when |
|--------|-------|--------------|
| Package version | `zarr_vectors.__version__` | every release |
| Format version | `zv_version` in a store's root metadata | what is written to disk changes |
| API version | `zarr_vectors.__api_version__` | the supported Python surface changes |

A release tag must equal the format version the package writes, so package
`0.11.x` writes format `0.11.x` or the release does not go out.

The project is Alpha and before 1.0: a minor release (`0.10` to `0.11`) may
change the format or the Python API. Each such change is listed in the
[changelog](https://github.com/AllenInstitute/zarr-vectors-py/blob/main/CHANGELOG.md)
under "Migration".

## Which stores a release reads

| Store written by | Read by 0.10.x | Read by 0.11.x |
|------------------|----------------|----------------|
| before 0.9 | no; write it again from source | no; write it again from source |
| 0.9.x | after migration | after migration |
| 0.10.x | yes | yes; writing needs migration |
| 0.11.x | no | yes |
| newer than the package | no; upgrade the package | no; upgrade the package |

A 0.10 store can be read as it is. Writing to it raises until it is migrated;
a 0.9 store needs migrating to be read as well. Both are done in place by one
call, and an interrupted run is finished by running it again:

```python
from zarr_vectors.building import migrate_0_11

migrate_0_11("my_store.zarrvectors", dry_run=True)   # count what would change
migrate_0_11("my_store.zarrvectors")
```

An older package refuses a newer store with `UnsupportedFormatVersionError`.
To require a format in your own code, use
`zarr_vectors.require_format(ds, ">=0.10")`.

## Python API

`zarr_vectors` (the names in its `__all__`), `zarr_vectors.building`,
`constants`, `exceptions`, `typing` and `headers` are supported. A name there
is deprecated, with a `ZVDeprecationWarning`, before it is removed. Every other
module can change in any release; `zarr_vectors.stability("zarr_vectors.<module>")`
reports its tier.

To require an API level, use `zarr_vectors.require_api`.

## Dependencies

The zarr range is `>=3.1.6,<4`. The package relies on private zarr names, so a
new zarr major version is allowed only after it has been tested. The codecs a
store can be read with are listed in
[Reader support](../spec/foundations/codec_pipeline.md#reader-support).
