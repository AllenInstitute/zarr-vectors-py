"""The ``incomplete`` marker on a resolution level.

A level being built carries ``zarr_vectors["incomplete"] = "<what>"`` in its
metadata, cleared as the last write of the build.  A level that still carries
it (the process was killed) is not finished.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from zarr_vectors.exceptions import StoreError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.core.group import Group

INCOMPLETE_KEY = "incomplete"


def _block(level_group: Group) -> dict:
    return dict(level_group.attrs.to_dict().get("zarr_vectors", {}))


def mark_incomplete(level_group: Group, what: str) -> None:
    """Mark ``level_group`` as being written by ``what``."""
    level_group.attrs.update(
        {"zarr_vectors": {**_block(level_group), INCOMPLETE_KEY: what}}
    )


def clear_incomplete(level_group: Group) -> None:
    """Remove the marker; call only once everything else is written."""
    block = _block(level_group)
    if block.pop(INCOMPLETE_KEY, None) is not None:
        level_group.attrs.update({"zarr_vectors": block})


def check_complete(level_group: Group) -> None:
    """Raise :class:`~zarr_vectors.exceptions.StoreError` if the level is marked."""
    what = _block(level_group).get(INCOMPLETE_KEY)
    if what is not None:
        raise StoreError(
            f"level {level_group.prefix.strip('/')} is incomplete: {what} did "
            f"not finish. Run it again to replace the level."
        )
