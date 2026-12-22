"""Module locks in a forked child, and after an interrupt."""

from __future__ import annotations

import os
import signal
import sys
import threading
import warnings

import pytest

from zarr_vectors.core import _batch_writer, _link_locks, _zarr_compat, store

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")


def _exit_code_of_child(work) -> int:
    """Run ``work`` in a fork; -SIGALRM when it hangs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads
        pid = os.fork()
    if pid == 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(5)
        try:
            work()
        except BaseException:  # noqa: BLE001 - the parent sees the code
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


@pytest.fixture
def other_thread():
    """Run a context manager in another thread until the test ends."""
    done, threads = threading.Event(), []

    def hold(section):
        inside = threading.Event()

        def run():
            with section:
                inside.set()
                done.wait(30)

        threads.append(threading.Thread(target=run))
        threads[-1].start()
        assert inside.wait(5)

    yield hold
    done.set()
    for t in threads:
        t.join()


def test_child_can_take_a_cell_another_thread_held(other_thread):
    unit = ("store/links/0", (0, 0, 0))
    other_thread(_link_locks.exclusive([unit]))

    def child():
        with _link_locks.exclusive([unit]):
            pass

    assert _exit_code_of_child(child) == 0


def test_child_keeps_what_the_forking_thread_holds():
    unit = ("store/links/0", (1, 0, 0))

    def child():
        assert unit in _link_locks._busy
        with _link_locks.exclusive([unit]):
            pass
        assert unit in _link_locks._busy

    with _link_locks.exclusive([unit]):
        assert _exit_code_of_child(child) == 0
    assert unit not in _link_locks._busy


@pytest.mark.parametrize("module, name", [
    (_link_locks, "_changed"),
    (_zarr_compat, "_quiet_lock"),
    (_batch_writer, "_MADE_DIRS_LOCK"),
    (store, "_building_lock"),
    (sys.modules["zarr_vectors._query_nodes"], "_lock"),
])
def test_child_gets_new_locks(other_thread, module, name):
    other_thread(getattr(module, name))

    def child():
        with getattr(module, name):
            pass

    assert _exit_code_of_child(child) == 0


def test_an_interrupted_wait_takes_nothing(other_thread, monkeypatch):
    unit = ("store/links/0", (2, 0, 0))
    other_thread(_link_locks.exclusive([unit]))

    def interrupted(predicate):
        assert not predicate()
        raise KeyboardInterrupt

    monkeypatch.setattr(_link_locks._changed, "wait_for", interrupted)
    with pytest.raises(KeyboardInterrupt), _link_locks.exclusive([unit]):
        pass
    assert unit in _link_locks._busy          # still the other thread's
    assert unit not in _link_locks._held.units


def test_an_interrupt_after_taking_releases(monkeypatch):
    unit = ("store/links/0", (3, 0, 0))

    class Interrupting(dict):
        def update(self, *a, **k):
            super().update(*a, **k)
            raise KeyboardInterrupt

    monkeypatch.setattr(_link_locks, "_busy", Interrupting())
    with pytest.raises(KeyboardInterrupt), _link_locks.exclusive([unit]):
        pass
    assert unit not in _link_locks._busy
