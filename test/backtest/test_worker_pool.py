"""The worker processes of `bt.optimize`, `bt.robustness` and `bt.walk_forward` run their
numerical library single-threaded (the lead's ruling N5e-1).

NumPy's linear algebra library starts a thread per core when a process imports it, so a
pool of N workers would start N times the cores in threads, which on a loaded machine
failed with "OpenBLAS error: Memory allocation still failed". Each worker is therefore
started with OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS at 1, unless the
user set any of them: the worker then starts with the user's environment unchanged, as
the ruling keeps a user's own value (review round 1 of unit N5e, finding 3). This process
is not changed.

A worker answers `os.getenv(name)` with its own environment, the one it was started with.
"""

import os

import pytest
from strategy_samples import EmaCross, blas_threads, wave_with_history

import openalgo.backtest as bt
from openalgo.backtest._robust._reruns import Reruns, Workers
from openalgo.backtest._worker_pool import worker_pool

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@pytest.fixture
def unset_by_the_user(monkeypatch):
    """None of the thread variables set in this process, as on a machine where the user
    never set them (the test runs may set OPENBLAS_NUM_THREADS themselves)."""
    for name in THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def worker_sees(pool) -> dict[str, str | None]:
    """The thread variables as a worker of `pool` sees them."""
    return {name: pool.submit(os.getenv, name).result() for name in THREAD_VARIABLES}


@pytest.mark.worker_pool
def test_a_worker_runs_its_numerical_library_single_threaded(unset_by_the_user):
    with worker_pool(1) as pool:
        seen = worker_sees(pool)

    assert seen == dict.fromkeys(THREAD_VARIABLES, "1")


@pytest.mark.worker_pool
@pytest.mark.parametrize("name", THREAD_VARIABLES)
def test_a_thread_count_the_user_set_reaches_the_worker_alone(unset_by_the_user, monkeypatch, name):
    # OpenBLAS reads OPENBLAS_NUM_THREADS before OMP_NUM_THREADS: a 1 added beside the
    # user's OMP_NUM_THREADS=3 would make the library run one thread, not three.
    monkeypatch.setenv(name, "3")

    with worker_pool(1) as pool:
        seen = worker_sees(pool)

    assert seen == dict.fromkeys(THREAD_VARIABLES) | {name: "3"}


@pytest.mark.worker_pool
def test_starting_the_workers_leaves_this_process_environment_as_it_was(unset_by_the_user):
    with worker_pool(1) as pool:
        worker_sees(pool)
        during = {name: os.environ.get(name) for name in THREAD_VARIABLES}

    assert during == dict.fromkeys(THREAD_VARIABLES)


@pytest.mark.worker_pool
def test_the_workers_of_a_sweep_run_single_threaded(unset_by_the_user):
    # The first combination runs here, the other two in the workers (`bt.optimize`).
    result = bt.optimize(
        EmaCross,
        data=wave_with_history(),
        capital=1_000_000,
        costs=None,
        slippage=0,
        workers=2,
        objective=blas_threads,
        fast=(3,),
        slow=(10, 15, 20),
    )

    assert list(result.table["objective"]) == [0.0, 1.0, 1.0]


@pytest.mark.worker_pool
def test_the_workers_of_the_robustness_reruns_run_single_threaded(unset_by_the_user):
    with Reruns(setup=None, workers=Workers(2, "")) as reruns:
        seen = worker_sees(reruns._executor())

    assert seen == dict.fromkeys(THREAD_VARIABLES, "1")
