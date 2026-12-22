"""Locks that a forked child may use.

A fork copies the memory of every thread but keeps only the thread that
called it.  A lock another thread held at that moment stays locked in the
child for good, and the first use of it there hangs.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any


def renew_after_fork(namespace: dict[str, Any], **make: Callable[[], Any]) -> None:
    """In a forked child, set ``namespace[name] = make()`` for each name.

    ``namespace`` is a module's ``globals()``; its functions must use the
    names as globals, not keep a reference of their own.
    """

    def renew() -> None:
        for name, factory in make.items():
            namespace[name] = factory()

    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=renew)
