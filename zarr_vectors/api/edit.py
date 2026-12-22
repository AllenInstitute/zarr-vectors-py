"""Editing, addressed by what a thing *is* rather than where it landed.

The editing layer underneath is physical by design, and rightly so: a
surgical edit has to name the exact fragment row it is changing, and
``VertexRef(level, chunk, fragment, local)`` says that precisely.  Its
own module docstring calls these "physical addresses".

The problem is that a caller rarely *has* one.  What a caller has is "the
third vertex of object 7", or "whatever is at this coordinate", and
turning that into four grid numbers means knowing the chunking, the
fragment layout, and where the object's pieces were scattered.

The resolution already exists — ``VertexRef.from_object`` and
``VertexRef.from_position`` — but only for vertices, and only if you know
to look.  :class:`EditPlan` makes it the normal way in, and leaves the
physical constructors available for the cases that genuinely need them.

Nothing here reimplements the edit semantics.  Manifest propagation,
object-id allocation and the flush are the existing session's, unchanged.

**Edits are made in place.**  The edited object keeps its id and every
read sees one version of it.

``in_place=False`` asks for copy-on-write: the first edit of an object
copies it, under a new id, and the edit is made to the copy.  The original
stays readable by its id, so a read of the whole store (or of a bounding
box) then returns **both** versions.  :meth:`EditPlan.renamed` reports the
mapping.  :meth:`EditPlan.remove_object` removes the object in either mode.

Inside one plan, ``object=``/``index=`` and ``at=`` address the store as
the plan has changed it so far: after ``remove_vertex(object=7, index=0)``
the next vertex is ``index=0``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy.typing as npt

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zarr_vectors.api.dataset import Dataset

__all__ = ["EditPlan"]


class EditPlan:
    """A batch of edits, applied on exit.

    Used as a context manager::

        with dataset.editing() as edit:
            edit.move_vertex(object=7, index=3, to=[10.0, 20.0, 30.0])
            edit.set_attribute("intensity", object=7, index=3, value=0.5)

    Every method takes intent — an object id and an index within it, or a
    coordinate — and resolves it to a physical reference through the
    existing ``from_object`` / ``from_position`` constructors.
    """

    __slots__ = ("_dataset", "_session", "_level", "_report")

    def __init__(
        self, dataset: Dataset, *, level: int = 0, in_place: bool = True,
        **session_kw: Any,
    ) -> None:
        from zarr_vectors.ops.edit import EditSession

        self._dataset = dataset
        self._level = int(level)
        session_kw.setdefault("atomic", not in_place)
        self._session = EditSession(dataset._group, **session_kw)
        self._report: Any = None

    def __enter__(self) -> EditPlan:
        self._session.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._session.__exit__(exc_type, exc, tb)
        self._drop_caches()

    def _drop_caches(self) -> None:
        # Metadata may have moved underneath the facade's caches.
        self._dataset._meta = None
        self._dataset._levels.clear()

    @property
    def session(self) -> Any:
        """The underlying edit session.

        An escape hatch, and a deliberate one: the physical layer has
        operations this wrapper does not cover, and a caller reaching for
        it is a signal about what to add here rather than something to
        prevent.
        """
        return self._session

    def renamed(self) -> dict[int, int]:
        """Old object id to new, for objects copied under ``in_place=False``.

        Empty for in-place plans.  Each old id still reads as it was before
        the edit.
        """
        return dict(getattr(self.report, "oid_remap", None) or {})

    def new_id_of(self, object_id: int) -> int:
        """The id holding ``object_id``'s edited geometry.

        Returns the id unchanged when nothing moved, so a caller can
        apply it unconditionally.
        """
        return self.renamed().get(int(object_id), int(object_id))

    @property
    def report(self) -> Any:
        """What the last flush did.

        ``EditSession.report`` is a property, not a method -- calling it
        raises ``'EditReport' object is not callable``, which is an
        unhelpful way to learn that.
        """
        return self._report or self._session.report

    # ---------------- resolution ----------------

    def _vertex(
        self,
        *,
        object: int | None = None,
        index: int = 0,
        at: Sequence[float] | None = None,
        tolerance: float = 1e-6,
    ) -> Any:
        """Turn intent into a physical vertex reference.

        Exactly one of ``object`` or ``at`` names the vertex.  Both resolve
        against the plan's pending state, not the stored one.
        """
        if (object is None) == (at is None):
            raise ValueError(
                "name the vertex either by object= and index=, or by at= "
                "(a coordinate) -- not both and not neither."
            )
        if object is not None:
            return self._session.vertex_ref(
                level=self._level,
                object_id=self._session.current_id(int(object), level=self._level),
                vertex_index=int(index),
            )
        assert at is not None  # narrowed by the check above
        return self._session.vertex_at(
            level=self._level, pos=list(at), tolerance=tolerance,
        )

    # ---------------- operations ----------------

    def move_vertex(
        self,
        *,
        to: npt.ArrayLike,
        object: int | None = None,
        index: int = 0,
        at: Sequence[float] | None = None,
    ) -> None:
        """Move a vertex to a new position."""
        self._session.edit_vertex(
            self._vertex(object=object, index=index, at=at), new_pos=to,
        )

    def remove_vertex(
        self,
        *,
        object: int | None = None,
        index: int = 0,
        at: Sequence[float] | None = None,
    ) -> None:
        """Delete a vertex, with its attributes and links."""
        self._session.remove_vertex(self._vertex(object=object, index=index, at=at))

    def set_attribute(
        self,
        name: str,
        value: npt.ArrayLike,
        *,
        object: int | None = None,
        index: int = 0,
        at: Sequence[float] | None = None,
    ) -> None:
        """Set a per-vertex attribute."""
        from zarr_vectors.ops.refs import AttributeRef

        target = self._vertex(object=object, index=index, at=at)
        for ref in self._session.writable_refs(target):
            self._session.edit_attribute(
                AttributeRef(scope="vertex", name=name, target=ref), value,
            )

    def set_object_attribute(self, name: str, object: int, value: npt.ArrayLike) -> None:
        """Set a per-object attribute."""
        from zarr_vectors.ops.refs import AttributeRef, ObjectRef

        self._session.edit_attribute(
            AttributeRef(
                scope="object", name=name,
                target=ObjectRef(
                    level=self._level,
                    object_id=self._session.writable_object(
                        int(object), level=self._level,
                    ),
                ),
            ),
            value,
        )

    def remove_object(self, object: int) -> None:
        """Delete an object and everything belonging to it.

        It disappears from reads of the store, here and at coarser levels,
        whatever ``in_place`` says.  A copy this plan made of it goes too.
        """
        current = self._session.current_id(int(object), level=self._level)
        for oid in dict.fromkeys((int(object), current)):
            self._session.remove_object(oid, level=self._level)

    def flush(self) -> Any:
        """Apply everything queued so far, without closing the plan."""
        self._report = self._session.flush()
        self._drop_caches()
        return self._report

    def __repr__(self) -> str:
        return f"EditPlan(level={self._level})"
