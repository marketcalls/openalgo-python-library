"""A partial exit's cut of the stop GTT that reached the broker, then a fire on the cut's
terms while no session ran, continued by the same day's restart (the review of unit N5d,
round 5, finding 3), on the fake OpenAlgo, in sandbox and broker modes and on both GTT book
shapes.

The crash sweep's partial scenario on the CNC leg: 10 SBIN bought at 500.00 with a stop GTT
(trigger 497.00, limit 492.00) and two targets, half at 502.00 and half at 504.00. At 14:43
SBIN trades at 502.50: the first target cuts the stop GTT to the 5 units its exit leaves,
and the exit waits for the cut. The process ends once the cut reached the broker: its
answer lost (after modifygttorder), its confirmed terms not written (write set_gtt_terms),
or its state not written (write set_gtt_state). While no session runs SBIN falls to 496.00
(`crash_sweep.FALL_WHILE_DOWN`), through the stop and above the child's limit: the GTT
fires on the cut's terms and its child sells 5 units. The
restart follows that child on the cut's terms: its 5 units fill as the leg's stop, the
first target's exit sells the other 5, and the leg ends flat with no lock and no ERROR
alert. Before this, the engine followed a child of 10 units, took the broker's complete
child of 5 as a mismatch and locked the strategy's entries.

The same fire continued on the next trading day (the review of unit N5d, round 6, finding
3; the lead's ruling 3 of 2026-11-30), from those crash points and from the later ones up to
the exit's place (the save written with the cut confirmed, the exit's intent not recorded,
or recorded and not sent): the start's books show the leg fallen by the cut's 5 units, the
broker's GTT gone, so the GTT fired on the cut's terms. The 5 units are recorded at the
cut's limit (492.00) flagged price_unverified, and the 5 the broker holds get one stop GTT
for them, with no lock.

Expected values come from the scenario and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from crash_sweep import (
    CNC,
    alerted,
    check,
    continue_fired_next_day,
    continue_fired_same_day,
    crashed_at,
    units_held,
)
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES
from session_samples import alerts

from openalgo.backtest._live._types import LOGGER_NAME

#: The crash points after the cut reached the broker, each as (event, the event it follows).
POINTS = pytest.mark.parametrize(
    "point",
    [
        ("after modifygttorder", None),
        ("write set_gtt_terms", "after modifygttorder"),
        ("write set_gtt_state", "write set_gtt_terms"),
    ],
    ids=["after the cut", "before its terms were written", "before its state was written"],
)
#: The locks that say the session could not tell something.
CANNOT_TELL = {"gtt_unresolved", "reconciliation"}


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


@MODES
@BOOKS
@POINTS
def test_a_cut_that_reached_the_broker_and_fired_is_followed_on_the_cuts_terms(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, point
):
    event, after = point
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "partial", CNC, analyzer, history, event, after=after
    )
    try:
        fake = sweep.world.fake
        caplog.clear()
        outcome = continue_fired_same_day(sweep)
        assert not isinstance(outcome, Exception), outcome
        name = sweep.strategy.__name__
        (child,) = [o for o in fake.orders(fake.mode) if o.price_type == "LIMIT"]
        assert (child.action, child.quantity, child.filled) == ("SELL", 5, 5)
        sold = sorted(
            (round(f.units), f.order_id == child.order_id)
            for f in outcome.fills
            if f.strategy == name and f.action == "SELL"
        )
        assert sold == [(5, False), (5, True)]
        assert units_held(sweep.world.fake._venue, CNC) == 0
        assert not [p for p in outcome.open_positions if p.strategy == name]
        assert not {lock.reason for lock in outcome.locks if lock.strategy == name} & CANNOT_TELL
        assert not alerts(caplog, "error")
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


#: The next day's crash points: those above, and the later ones up to the exit's place, each
#: as (event, the event it follows).
NEXT_DAY_POINTS = pytest.mark.parametrize(
    "point",
    [
        ("after modifygttorder", None),
        ("write set_gtt_terms", "after modifygttorder"),
        ("write set_gtt_state", "write set_gtt_terms"),
        ("write record_intent", "write set_gtt_state"),
        ("before placeorder", "write set_gtt_state"),
    ],
    ids=[
        "after the cut",
        "before its terms were written",
        "before its state was written",
        "before the exit's intent was written",
        "before the exit's place",
    ],
)


@MODES
@BOOKS
@NEXT_DAY_POINTS
def test_a_cut_that_reached_the_broker_and_fired_leaves_the_next_day_one_stop_for_the_rest(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, point
):
    event, after = point
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "partial", CNC, analyzer, history, event, after=after
    )
    try:
        fake = sweep.world.fake
        caplog.clear()
        since = len(caplog.records)
        outcome = continue_fired_next_day(sweep)
        assert not isinstance(outcome, Exception), outcome
        name = sweep.strategy.__name__
        assert units_held(fake._venue, CNC) == 5
        (position,) = [p for p in outcome.open_positions if p.strategy == name]
        assert (round(position.units), position.stop_confirmed) == (5, True)
        stops = [g.quantity for g in fake.gtts(fake.mode) if g.active and g.strategy == name]
        assert stops == [5]
        assert not {lock.reason for lock in outcome.locks if lock.strategy == name} & CANNOT_TELL
        assert check(sweep, outcome, alerted(caplog), alerted(caplog, since)) == []
    finally:
        patch.undo()
