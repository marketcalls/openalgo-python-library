"""The crash-point sweep of the positional live session (the lead's ruling N5d-5), the second
half of its cases (`crash_sweep_cases`, which says what each case runs and checks; the
first half is `test_session_crash_sweep`'s), split off so each file finishes in a few
minutes (the review of unit N5d, round 5, finding 6).
"""

from __future__ import annotations

import logging

import pytest
from crash_sweep_cases import case_id, cases, run_case
from fake_openalgo.fixtures import *  # noqa: F403

from openalgo.backtest._live._types import LOGGER_NAME


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


@pytest.mark.parametrize("case", cases(1), ids=case_id)
def test_every_crash_point_continues_with_the_invariants_kept(
    make_fake_openalgo, tmp_path, caplog, case
):
    run_case(make_fake_openalgo, tmp_path, caplog, case)
