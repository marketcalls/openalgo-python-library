"""The crash-point sweep of the positional live session (the lead's ruling N5d-5;
`crash_sweep` holds the scenarios, the crash points, the continuations and the invariants).

Each case runs its scenario once to record its crash points, then, for each crash point in
turn, ends the process there and continues it (a restart the same day, and a start on the
next trading day; and each of them with the leg sold by hand while no session runs), each
on a fresh world, and checks the invariants. A crash point at a GTT's place or modify is
continued too with the price fallen through the stop while no session runs, the same day
and the next (`crash_sweep.FIRE_POINTS`), in a case without the sale by hand; the partial
exit's cut that reached the broker and then fired is named for the lead (`CUT_FIRED`).
Every broken one is named with its crash point, and the case fails listing them all.

The full sweep (every scenario on both legs, in sandbox and broker modes, on both GTT book
shapes, with all four continuations) takes well over the suite's few minutes, so it runs
only with the environment variable `OPENALGO_CRASH_SWEEP=full`; by default a representative
subset runs (`DEFAULT`): the CNC leg's entry, its fired stop GTT, its GTT entry and its
partial exit, and the NRML leg's target exit, continued without a sale by hand, and the
NRML leg's trailed stop continued with one, each in one of the modes and book shapes in
turn, with every crash point of each.
"""

from __future__ import annotations

import logging
import os

import pytest
from crash_sweep import (
    CNC,
    CNC_ONLY,
    FIRE_POINTS,
    NRML,
    SCENARIOS,
    alerted,
    build,
    check,
    continue_fired_next_day,
    continue_fired_same_day,
    continue_next_day,
    continue_next_day_sold_by_hand,
    continue_same_day,
    continue_sold_by_hand,
    run_first,
)
from fake_openalgo.fixtures import *  # noqa: F403

from openalgo.backtest._live._types import LOGGER_NAME

#: The environment variable that runs the full sweep, and its value.
FULL_SWEEP = ("OPENALGO_CRASH_SWEEP", "full")
#: (analyzer, history rows) of the fake: broker and sandbox modes, both GTT book shapes.
SHAPES = ((False, True), (True, False), (False, False), (True, True))
#: The continuations of a crash point, without and with a sale by hand of the leg while no
#: session runs (module docstring).
PLAIN = (continue_same_day, continue_next_day)
SOLD = (continue_sold_by_hand, continue_next_day_sold_by_hand)
#: The continuations of a crash point at a GTT's place or modify (`crash_sweep.FIRE_POINTS`)
#: with the price fallen through the stop while no session runs, besides the plain ones.
FIRED = (continue_fired_same_day, continue_fired_next_day)
#: The fire's continuations of a crash point the sweep names for the lead instead of
#: passing (the review of unit N5d, round 4, put to the lead for a ruling): the partial
#: exit's cut of the stop GTT to 5 units reached the broker with its answer lost, and the
#: price then fell through the stop while no session ran, so the GTT fired on the cut's
#: terms and its child sold 5 units. The engine holds the GTT on its terms from before the
#: cut (the same day's settle of the cut, which finds the GTT gone, answers it refused; the
#: next day carries it so), so its child is for 10 units: the same day ends flat with a
#: reconciliation lock for the 5 units the child did not fill; the next day cannot tell the
#: fall by the cut's units, holds 10 against the broker's 5 with entries locked and ERROR
#: alerts, and leaves the 5 units with no stop at the broker. A fix makes the engine follow
#: the child on the terms its units show (`_gtt_send`, `_venue_gtts`) and carries the cut's
#: terms in the rebuilt record (`_carry_rebuild_gtts`). Each such case must still break: a
#: named case that passes fails the sweep, so the name goes with the fix.
CUT_FIRED = frozenset(
    {
        ("partial", "after modifygttorder", continue_fired_same_day.__name__),
        ("partial", "after modifygttorder", continue_fired_next_day.__name__),
    }
)
#: The default subset (module docstring): (scenario, leg, whether the leg is sold by hand) of
#: each case run by default; the shapes go round `SHAPES` in this order.
DEFAULT = (
    ("entry", "Cnc", False),
    ("fired", "Cnc", False),
    ("gtt_entry", "Cnc", False),
    ("target", "Nrml", False),
    ("trail", "Nrml", True),
    ("partial", "Cnc", False),
)

Case = tuple[str, str, bool, bool, bool]


def _cases() -> list[Case]:
    """(scenario, leg, analyzer, history, sold by hand) of each case (module docstring)."""
    full = os.environ.get(FULL_SWEEP[0]) == FULL_SWEEP[1]
    cases = []
    for scenario in SCENARIOS:
        for leg in (CNC, NRML):
            if leg is NRML and scenario.name in CNC_ONLY:
                continue
            if full:
                cases += [
                    (scenario.name, leg.name, a, h, s) for a, h in SHAPES for s in (False, True)
                ]
                continue
            for index, (name, leg_name, sold) in enumerate(DEFAULT):
                if (name, leg_name) == (scenario.name, leg.name):
                    analyzer, history = SHAPES[index % len(SHAPES)]
                    cases.append((name, leg_name, analyzer, history, sold))
    return cases


def _id(case: Case) -> str:
    scenario, leg, analyzer, history, sold = case
    mode = "sandbox" if analyzer else "broker"
    shape = "history rows" if history else "active only"
    return f"{leg}-{scenario}-{mode}-{shape}" + ("-sold by hand" if sold else "")


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


@pytest.mark.parametrize("case", _cases(), ids=_id)
def test_every_crash_point_continues_with_the_invariants_kept(
    make_fake_openalgo, tmp_path, caplog, case
):
    name, leg_name, analyzer, history, sold = case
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
        fired = FIRED if not sold and event in FIRE_POINTS else ()
        for continuation in (*(SOLD if sold else PLAIN), *fired):
            folder = tmp_path / f"{target}-{continuation.__name__}"
            caplog.clear()
            with pytest.MonkeyPatch.context() as patch:
                sweep = build(
                    make_fake_openalgo, patch, folder, scenario, leg, **shape, target=target
                )
                if run_first(sweep) is not None:
                    broken.append(f"{target} {event}: the process did not end there")
                    continue
                since = len(caplog.records)
                outcome = continuation(sweep)
                found = check(sweep, outcome, alerted(caplog), alerted(caplog, since))
            where = f"crash point {target} ({event}), {continuation.__name__}"
            if (name, event, continuation.__name__) in CUT_FIRED:
                # Named for the lead (`CUT_FIRED`): it must still break.
                broken += [] if found else [f"{where}: named in CUT_FIRED, and passes"]
                continue
            broken += [f"{where}: {each}" for each in found]
    if broken:
        pytest.fail(f"{len(broken)} broken:\n" + "\n".join(broken), pytrace=False)
