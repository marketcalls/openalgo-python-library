"""The crash-point sweep of the positional live session (the lead's ruling N5d-5;
`crash_sweep` holds the scenarios, the crash points, the continuations and the invariants).

Each case runs its scenario once to record its crash points, then, for each crash point in
turn, ends the process there and continues it twice (a restart the same day, and a start on
the next trading day), each on a fresh world, and checks the invariants. Every broken one
is named with its crash point, and the case fails listing them all.

The full sweep (every scenario on both legs, in sandbox and broker modes, on both GTT book
shapes) takes well over the suite's few minutes, so it runs only with the environment
variable `OPENALGO_CRASH_SWEEP=full`; by default a representative subset runs (`DEFAULT`):
the CNC leg's entry, its fired stop GTT and its GTT entry, and the NRML leg's target exit,
each in one of the modes and book shapes in turn, with every crash point of each.
"""

from __future__ import annotations

import logging
import os

import pytest
from crash_sweep import (
    CNC,
    CNC_ONLY,
    NRML,
    SCENARIOS,
    alerted,
    build,
    check,
    continue_next_day,
    continue_same_day,
    run_first,
)
from fake_openalgo.fixtures import *  # noqa: F403

from openalgo.backtest._live._types import LOGGER_NAME

#: The environment variable that runs the full sweep, and its value.
FULL_SWEEP = ("OPENALGO_CRASH_SWEEP", "full")
#: (analyzer, history rows) of the fake: broker and sandbox modes, both GTT book shapes.
SHAPES = ((False, True), (True, False), (False, False), (True, True))
#: The default subset (module docstring): (scenario, leg) of each case run by default.
DEFAULT = (("entry", "Cnc"), ("fired", "Cnc"), ("gtt_entry", "Cnc"), ("target", "Nrml"))


def _cases() -> list[tuple[str, str, bool, bool]]:
    """(scenario, leg, analyzer, history) of each case (module docstring)."""
    full = os.environ.get(FULL_SWEEP[0]) == FULL_SWEEP[1]
    cases = []
    for scenario in SCENARIOS:
        for leg in (CNC, NRML):
            if leg is NRML and scenario.name in CNC_ONLY:
                continue
            if full:
                cases += [(scenario.name, leg.name, a, h) for a, h in SHAPES]
            elif (scenario.name, leg.name) in DEFAULT:
                analyzer, history = SHAPES[DEFAULT.index((scenario.name, leg.name))]
                cases.append((scenario.name, leg.name, analyzer, history))
    return cases


def _id(case: tuple[str, str, bool, bool]) -> str:
    scenario, leg, analyzer, history = case
    mode = "sandbox" if analyzer else "broker"
    shape = "history rows" if history else "active only"
    return f"{leg}-{scenario}-{mode}-{shape}"


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


@pytest.mark.parametrize("case", _cases(), ids=_id)
def test_every_crash_point_continues_with_the_invariants_kept(
    make_fake_openalgo, tmp_path, caplog, case
):
    name, leg_name, analyzer, history = case
    scenario = next(s for s in SCENARIOS if s.name == name)
    leg = CNC if leg_name == CNC.name else NRML
    shape = {"analyzer": analyzer, "history": history}
    with pytest.MonkeyPatch.context() as patch:
        recorded = build(
            make_fake_openalgo, patch, tmp_path / "record", scenario, leg, **shape, target=None
        )
        assert run_first(recorded) is not None
        points = list(recorded.points.seen)
    assert points, f"{name} on {leg_name} made no journal write or venue call in its window"
    broken = []
    for target, (event, _) in enumerate(points):
        for continuation in (continue_same_day, continue_next_day):
            folder = tmp_path / f"{target}-{continuation.__name__}"
            caplog.clear()
            with pytest.MonkeyPatch.context() as patch:
                sweep = build(
                    make_fake_openalgo, patch, folder, scenario, leg, **shape, target=target
                )
                if run_first(sweep) is not None:
                    broken.append(f"{target} {event}: the process did not end there")
                    continue
                outcome = continuation(sweep)
                found = check(sweep, outcome, alerted(caplog))
            where = f"crash point {target} ({event}), {continuation.__name__}"
            broken += [f"{where}: {each}" for each in found]
    if broken:
        pytest.fail(f"{len(broken)} broken:\n" + "\n".join(broken), pytrace=False)
