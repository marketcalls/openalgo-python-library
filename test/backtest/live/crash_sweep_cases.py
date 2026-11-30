"""The cases of the crash-point sweep of the positional live session (the lead's ruling
N5d-5) and the run of one of them; `crash_sweep` holds the scenarios, the crash points, the
continuations and the invariants, and the sweep's two test files (`test_session_crash_sweep`
and `test_session_crash_sweep_more`) each run half of the cases (`cases`), so each file
finishes in a few minutes (the review of unit N5d, round 5, finding 6).

Each case runs its scenario once to record its crash points, then, for each crash point in
turn, ends the process there and continues it (a restart the same day, and a start on the
next trading day; and each of them with the leg sold by hand while no session runs), each
on a fresh world, and checks the invariants. A crash point at a GTT's place or modify, or
after a GTT modify reached the broker up to the place of the exit that waited for it
(`crash_sweep.fire_points`), is continued too with the price fallen through the stop while
no session runs, the same day and the next, in a case without the sale by hand; in a case
with it, the same day with the price gapped through the stop's child limit, the child
cancelled and the leg sold by hand (`crash_sweep.continue_cancelled_child_sold`). The
partial exit's cut that reached the broker and then fired, continued the next day, is
named for the lead (`CUT_FIRED`). Every broken one is named with its crash point, and the
case fails listing them all (`run_case`).

The full sweep (every scenario on both legs, in sandbox and broker modes, on both GTT book
shapes, with all four continuations) takes well over the suite's few minutes, so it runs
only with the environment variable `OPENALGO_CRASH_SWEEP=full`; by default a representative
subset runs (`DEFAULT`): the CNC leg's entry, its fired stop GTT, its GTT entry and its
partial exit, and the NRML leg's target exit, continued without a sale by hand, and the
NRML leg's trailed stop continued with one, each in one of the modes and book shapes in
turn, with every crash point of each.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from crash_sweep import (
    CNC,
    CNC_ONLY,
    NRML,
    SCENARIOS,
    alerted,
    build,
    check,
    continue_cancelled_child_sold,
    continue_fired_next_day,
    continue_fired_same_day,
    continue_next_day,
    continue_next_day_sold_by_hand,
    continue_same_day,
    continue_sold_by_hand,
    fire_points,
    run_first,
)

#: The environment variable that runs the full sweep, and its value.
FULL_SWEEP = ("OPENALGO_CRASH_SWEEP", "full")
#: (analyzer, history rows) of the fake: broker and sandbox modes, both GTT book shapes.
SHAPES = ((False, True), (True, False), (False, False), (True, True))
#: The continuations of a crash point, without and with a sale by hand of the leg while no
#: session runs (module docstring).
PLAIN = (continue_same_day, continue_next_day)
SOLD = (continue_sold_by_hand, continue_next_day_sold_by_hand)
#: The continuations of a crash point a fire's continuations follow
#: (`crash_sweep.fire_points`) with the price fallen through the stop while no session
#: runs, besides the plain ones; and with a sale by hand, the cancelled child's.
FIRED = (continue_fired_same_day, continue_fired_next_day)
CANCELLED = (continue_cancelled_child_sold,)
#: The fire's continuations the sweep names for the lead instead of passing (the review of
#: unit N5d, rounds 4 and 5, finding 3, put to the lead for a ruling), as (scenario, leg,
#: crash point by its place in the recorded order, continuation): the CNC leg's partial
#: exit, its cut of the stop GTT to 5 units reached the broker (crash point 6, after
#: modifygttorder), and the process ended there or after it before the exit's place (7
#: write set_gtt_terms, 8 write set_gtt_state, 10 write put_rms_state, 11 write
#: record_intent, 12 before placeorder; at 9 the save holds the cut confirmed), then the
#: price fell through the stop while no session ran, so the GTT fired on the cut's terms
#: and its child sold 5 units. The same day's restart follows the child on the cut's terms
#: (`_venue_gtts.fired_on_modify`) and ends flat. The next day the rebuilt record carries
#: the GTT on its terms from before the cut, which cover the 10 units the exit never sold
#: (`_carry_rebuild_gtts`, the review of round 3), so the fall by the cut's 5 units cannot
#: be told: the engine holds 10 against the broker's 5 with entries locked and ERROR
#: alerts, and the 5 units have no stop at the broker (at 8, both end flat under a
#: mismatch lock). A fix carries the cut's confirmed terms in the rebuilt record as terms
#: the broker may hold, by which the follower judges the fall. Each such case must still
#: break: a named case that passes fails the sweep, so the name goes with the fix.
CUT_FIRED = frozenset(
    ("partial", "Cnc", point, continue_fired_next_day.__name__) for point in (6, 7, 8, 10, 11, 12)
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
#: How many test files share the cases (module docstring).
PARTS = 2

Case = tuple[str, str, bool, bool, bool]


def cases(part: int) -> list[Case]:
    """(scenario, leg, analyzer, history, sold by hand) of each case of `part` (0 or 1, of
    `PARTS`; the cases in their order taken by turns): of the full sweep with
    `FULL_SWEEP` set, else of `DEFAULT` (module docstring)."""
    full = os.environ.get(FULL_SWEEP[0]) == FULL_SWEEP[1]
    every = []
    for scenario in SCENARIOS:
        for leg in (CNC, NRML):
            if leg is NRML and scenario.name in CNC_ONLY:
                continue
            if full:
                every += [
                    (scenario.name, leg.name, a, h, s) for a, h in SHAPES for s in (False, True)
                ]
                continue
            for index, (name, leg_name, sold) in enumerate(DEFAULT):
                if (name, leg_name) == (scenario.name, leg.name):
                    analyzer, history = SHAPES[index % len(SHAPES)]
                    every.append((name, leg_name, analyzer, history, sold))
    return every[part::PARTS]


def case_id(case: Case) -> str:
    """The test id of `case`."""
    scenario, leg, analyzer, history, sold = case
    mode = "sandbox" if analyzer else "broker"
    shape = "history rows" if history else "active only"
    return f"{leg}-{scenario}-{mode}-{shape}" + ("-sold by hand" if sold else "")


def run_case(make_fake_openalgo: Any, tmp_path: Any, caplog: Any, case: Case) -> None:
    """Run `case` (module docstring) on the fake OpenAlgo factory `make_fake_openalgo`, in
    `tmp_path`, its logs in `caplog`; the test fails naming every invariant broken."""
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
    firing = fire_points([event for event, _ in points])
    for target, (event, _) in enumerate(points):
        fired = (CANCELLED if sold else FIRED) if target in firing else ()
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
            if (name, leg_name, target, continuation.__name__) in CUT_FIRED:
                # Named for the lead (`CUT_FIRED`): it must still break.
                broken += [] if found else [f"{where}: named in CUT_FIRED, and passes"]
                continue
            broken += [f"{where}: {each}" for each in found]
    if broken:
        pytest.fail(f"{len(broken)} broken:\n" + "\n".join(broken), pytrace=False)


__all__ = [
    "CANCELLED",
    "CUT_FIRED",
    "DEFAULT",
    "FIRED",
    "FULL_SWEEP",
    "PARTS",
    "PLAIN",
    "SHAPES",
    "SOLD",
    "Case",
    "case_id",
    "cases",
    "run_case",
]
