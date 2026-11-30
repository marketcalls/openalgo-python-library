"""A stop GTT that fired on an earlier trading day while no session ran, its LIMIT child
unfilled and ended by that day's close (the review of unit N5d, round 5, finding 2), on the
fake OpenAlgo, in sandbox and broker modes and on both GTT book shapes.

The crash sweep's trail scenario: the stop GTT trailed to 3 points below the 4-point rise
(CNC 10 SBIN: trigger 501.00; NRML 65 units of a NIFTY future: trigger 121.00), then the
session kept by a Ctrl+C, or ended by a crash after the trail's modify reached the broker
(its answer lost). While no session runs the price gaps through the trigger and the
child's limit, so the GTT fires and its child rests unfilled until the day's close ends
it. The next trading day's start finds the GTT triggered in a book that keeps history rows
(gone from a book of active GTTs only), no child in that day's order book, and the
position unchanged: the GTT ended, and the leg is protected again (20-positional-live 3.4)
with no lock and no ERROR alert. The next day's price stands at the leg's base, below the
trailed stop, so the leg is exited at market flagged `stop_crossed`; with the price above
the stop, a stop GTT is placed again for the units held, at the stop.

Expected values come from the scenarios and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from crash_sweep import (
    CNC,
    GAP_WHILE_DOWN,
    NRML,
    SCENARIOS,
    alerted,
    build,
    check,
    continue_next_day,
    crashed_at,
    fall_while_down,
    run_first,
    units_held,
)
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES
from session_samples import alerts

from openalgo.backtest._live._types import LOGGER_NAME

LEGS = pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
#: The trailed stop of each leg (rupees): 3 points below the scenario's 4-point rise.
TRAILED = {CNC.name: CNC.base + 1.0, NRML.name: NRML.base + 1.0}
#: How far above the trailed stop the next day's price stands in the place-again case.
ABOVE_STOP = 3.0
#: The locks that say the session could not tell something.
CANNOT_TELL = {"gtt_unresolved", "reconciliation"}


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def kept_by_ctrl_c(make_fake_openalgo, tmp_path, leg, analyzer, history):
    """The trail scenario on `leg` run to its own Ctrl+C, which keeps the leg with its
    trailed stop GTT resting: the sweep and its patch, which the caller undoes."""
    patch = pytest.MonkeyPatch()
    scenario = next(s for s in SCENARIOS if s.name == "trail")
    shape = {"analyzer": analyzer, "history": history}
    sweep = build(make_fake_openalgo, patch, tmp_path / "c", scenario, leg, **shape, target=None)
    assert run_first(sweep) is not None
    return sweep, patch


def modify_reached(make_fake_openalgo, tmp_path, leg, analyzer, history):
    """The trail scenario on `leg` ended by a crash after the trail's modify reached the
    broker, its answer lost."""
    return crashed_at(
        make_fake_openalgo, tmp_path, "trail", leg, analyzer, history, "after modifygttorder"
    )


VARIANTS = pytest.mark.parametrize(
    "variant", [kept_by_ctrl_c, modify_reached], ids=["after a Ctrl+C", "after the modify"]
)


def next_day_after_fire(sweep, before_start=None):
    """The gap through the trailed stop and its child's limit while no session runs, the
    rest of the day, then the next trading day's session: its outcome."""
    leg = sweep.leg
    fall_while_down(sweep, GAP_WHILE_DOWN[leg.name])
    sweep.world.script.sleep(10)
    fake = sweep.world.fake
    (child,) = [o for o in fake.orders(fake.mode) if o.status == "open"]
    assert (child.action, child.price_type, child.quantity, child.filled) == (
        "SELL",
        "LIMIT",
        leg.units,
        0,
    )
    return continue_next_day(sweep, before_start=before_start)


def stop_gtts(sweep):
    """(units, trigger) of each active SELL GTT of the leg at the fake."""
    fake, leg = sweep.world.fake, sweep.leg
    return [
        (g.quantity, g.trigger)
        for g in fake.gtts(fake.mode)
        if g.active and g.symbol == leg.symbol and g.action == "SELL"
    ]


@MODES
@BOOKS
@LEGS
@VARIANTS
def test_a_gtt_that_fired_on_an_earlier_day_with_its_child_unfilled_exits_a_crossed_stop(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg, variant
):
    sweep, patch = variant(make_fake_openalgo, tmp_path, leg, analyzer, history)
    try:
        caplog.clear()
        outcome = next_day_after_fire(sweep)
        assert not isinstance(outcome, Exception), outcome
        name = sweep.strategy.__name__
        sold = [
            (round(f.units), f.flags)
            for f in outcome.fills
            if f.strategy == name and f.action == "SELL"
        ]
        assert sold == [(leg.units, ("stop_crossed",))]
        assert units_held(sweep.world.fake._venue, sweep.leg) == 0
        assert stop_gtts(sweep) == []
        assert not {lock.reason for lock in outcome.locks if lock.strategy == name} & CANNOT_TELL
        assert not alerts(caplog, "error")
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


@MODES
@BOOKS
@LEGS
def test_a_gtt_that_fired_on_an_earlier_day_is_placed_again_below_the_price(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    sweep, patch = kept_by_ctrl_c(make_fake_openalgo, tmp_path, leg, analyzer, history)
    above = TRAILED[leg.name] + ABOVE_STOP

    def priced_above(each):
        if leg is CNC:
            each.world.script.price = lambda now_ns: above
        else:
            each.world.future_price = lambda now_ns: above

    try:
        caplog.clear()
        outcome = next_day_after_fire(sweep, before_start=priced_above)
        assert not isinstance(outcome, Exception), outcome
        name = sweep.strategy.__name__
        assert not [f for f in outcome.fills if f.strategy == name and f.action == "SELL"]
        assert units_held(sweep.world.fake._venue, sweep.leg) == leg.units
        assert stop_gtts(sweep) == [(leg.units, TRAILED[leg.name])]
        assert not {lock.reason for lock in outcome.locks if lock.strategy == name} & CANNOT_TELL
        assert not alerts(caplog, "error")
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()
