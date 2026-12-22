# Contributing

Issues and pull requests are welcome at
<https://github.com/AllenInstitute/zarr-vectors-py>.

## Set up

```bash
git clone https://github.com/AllenInstitute/zarr-vectors-py.git
cd zarr-vectors-py
pip install -e ".[all,dev]"
pip install -r docs/requirements-docs.txt   # to build the docs
```

Python 3.11 or later. The octree tests also need
[zarr-octree](https://github.com/Andrew-Keenlyside/zarr-octree) and Python
3.12; without it they are skipped.

## Before you open a pull request

```bash
ruff check zarr_vectors tests
pytest -n auto -m "not slow" tests/
python schema/regen.py --check      # if you touched the schema
```

- A fix comes with a test that fails without it.
- Update the page under `docs/` that describes the behaviour you changed.
- Add a line to the "Unreleased" section of `CHANGELOG.md`.
- Comments and docstrings say what the code does now; history belongs in the
  commit message and the changelog.
- Private zarr names are imported only in `zarr_vectors/core/_zarr_compat.py`.
- Do not add a warning filter at import; wrap the package's own zarr calls in
  `quiet_unstable_dtype()`.

## Changes to the format

Anything that changes what is written to disk needs an issue first. It must
say how existing stores are read or migrated, and update the specification
under `docs/spec/`. See
[Versioning](docs/explanation/versioning.md) and
[the specification change process](docs/spec/contributing/spec_change_process.md).

## Continuous integration

Pull requests run ruff, the test suite on Python 3.11, 3.12 and 3.13 (Linux),
a subset on macOS and Windows, a check of which readers can open a store, and
a run against the newest zarr, which may fail without failing the pull request.
Pull requests from outside contributors run after a maintainer adds the
`ci-approved` label.
