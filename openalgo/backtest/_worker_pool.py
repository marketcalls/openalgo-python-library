"""The one place the worker processes of `bt.optimize`, `bt.robustness` and
`bt.walk_forward` are started (`worker_pool`).

Process pools use the spawn start method, the only one Windows has, everywhere: a worker
starts a fresh interpreter and imports what it runs (`_sweep_pool` says what that asks of
a strategy).

**Single-threaded numerics.** NumPy's linear algebra library starts one thread per core
when a process imports it, each with its own buffers, so a pool of N workers on a machine
of C cores starts N times C threads; on a loaded machine that fails ("OpenBLAS error:
Memory allocation still failed") before a worker runs anything. The library reads its
thread count from the environment once, when NumPy is imported, and a spawned worker
imports NumPy before any code of the pool runs in it (it imports the caller's main module
first), so the count must be in the environment the worker starts with. Every worker
therefore starts with each of `THREAD_VARIABLES` at 1, unless the user set any of them:
then none is added and the worker starts with the user's environment unchanged. A 1 for
the variables the user left unset would override the one the user set, because OpenBLAS
reads OPENBLAS_NUM_THREADS before OMP_NUM_THREADS: a user's OMP_NUM_THREADS=3 beside an
added OPENBLAS_NUM_THREADS=1 runs one thread, not three.

A spawned process copies the environment of the process that starts it, and the Python
library starts a pool's workers as work is submitted to it. So the pool sets the
variables in this process's environment only while a submission may start a worker, and
removes them again at once (`_started_single_threaded`): this process's own numerical
library was loaded before and keeps its threads, and after each submission its
environment is as it was. A lock keeps two pools started at the same time from removing
each other's variables early. The pool never sets `max_tasks_per_child`, so no worker is
started anywhere but in a submission.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any

START_METHOD = "spawn"
#: The thread-count variables of the numerical libraries NumPy may be built with
#: (OpenBLAS, OpenMP, Intel MKL).
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
#: The value a worker gets for each of them when the user set none.
ONE_THREAD = "1"
#: Held while the variables are set for a submission (module docstring).
_STARTING = threading.Lock()


@contextlib.contextmanager
def _started_single_threaded() -> Iterator[None]:
    """This process's environment with each of `THREAD_VARIABLES` at `ONE_THREAD` when the
    user set none of them, for as long as the block runs; the ones it set are removed
    after. With any of them set by the user, the environment is left as it is."""
    with _STARTING:
        user_set = any(name in os.environ for name in THREAD_VARIABLES)
        added = [] if user_set else list(THREAD_VARIABLES)
        for name in added:
            os.environ[name] = ONE_THREAD
        try:
            yield
        finally:
            for name in added:
                os.environ.pop(name, None)


class _SingleThreadedPool(ProcessPoolExecutor):
    """A process pool whose workers start single-threaded (module docstring)."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        """Submit `fn(*args, **kwargs)`, starting a worker for it if the pool has no idle
        one and fewer than its workers, as `ProcessPoolExecutor.submit` does."""
        with _started_single_threaded():
            return super().submit(fn, *args, **kwargs)


def worker_pool(workers: int) -> ProcessPoolExecutor:
    """A pool of up to `workers` spawned processes, each running its numerical library
    single-threaded unless the user set a thread count (module docstring). Use it as a
    context manager, or shut it down, so the workers stop."""
    context = multiprocessing.get_context(START_METHOD)
    return _SingleThreadedPool(max_workers=workers, mp_context=context)


__all__ = ["START_METHOD", "THREAD_VARIABLES", "worker_pool"]
