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
therefore starts with each of `THREAD_VARIABLES` at 1, except where the user's own value
is read (the lead's ruling N5e-1 keeps it): a value the user set is never changed, and a
variable is not added when the library it is for reads a variable the user set in its
place (`READ_IN_ORDER`). OpenBLAS reads OPENBLAS_NUM_THREADS, then GOTO_NUM_THREADS, then
OMP_NUM_THREADS, so a 1 added beside the user's OMP_NUM_THREADS=3 would run one thread,
not three (review round 1 of unit N5e, finding 3). A variable a library does not read is
still added: a user's MKL_NUM_THREADS=3 alone, which an OpenBLAS build of NumPy ignores,
still gives the workers OPENBLAS_NUM_THREADS=1 (round 2, finding 5).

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
#: For each of them, the variables its library reads for its thread count, the first one
#: set winning: OpenBLAS's `blas_get_cpu_number` (OPENBLAS_NUM_THREADS, GOTO_NUM_THREADS,
#: OMP_NUM_THREADS), MKL's documented order (MKL_NUM_THREADS, then OMP_NUM_THREADS) and an
#: OpenMP runtime's (OMP_NUM_THREADS).
READ_IN_ORDER = {
    "OPENBLAS_NUM_THREADS": ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS"),
    "OMP_NUM_THREADS": ("OMP_NUM_THREADS",),
    "MKL_NUM_THREADS": ("MKL_NUM_THREADS", "OMP_NUM_THREADS"),
}
#: The value a worker gets for each variable it is given.
ONE_THREAD = "1"
#: Held while the variables are set for a submission (module docstring).
_STARTING = threading.Lock()


@contextlib.contextmanager
def _started_single_threaded() -> Iterator[None]:
    """This process's environment with each of `THREAD_VARIABLES` at `ONE_THREAD` where
    no variable the user set is read in its place (`READ_IN_ORDER`), for as long as the
    block runs; the ones it set are removed after."""
    with _STARTING:
        added = [
            name
            for name in THREAD_VARIABLES
            if not any(read in os.environ for read in READ_IN_ORDER[name])
        ]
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
    single-threaded unless the user set the thread count it reads (module docstring). Use
    it as a context manager, or shut it down, so the workers stop."""
    context = multiprocessing.get_context(START_METHOD)
    return _SingleThreadedPool(max_workers=workers, mp_context=context)


__all__ = ["START_METHOD", "THREAD_VARIABLES", "worker_pool"]
