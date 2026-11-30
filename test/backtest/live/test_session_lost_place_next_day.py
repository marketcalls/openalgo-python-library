"""A stop GTT place whose answer a crash lost, its GTT fired while no session ran with its
LIMIT child unfilled, continued on the next trading day (the review of unit N5d, round 6,
finding 2; the lead's ruling 2 of 2026-11-30), on the fake OpenAlgo, in sandbox and broker
modes and on both GTT book shapes.

The crash sweep's entry scenario on its CNC leg (10 SBIN bought at 500.00, a stop GTT at
trigger 497.00 with the child's limit 492.00) or its NRML leg (65 units of a NIFTY future
bought at 120.00, trigger 117.00, limit 115.80) ends at the stop GTT's place: the place
reached the broker and its answer was lost. The price then gaps below the child's limit
(SBIN to 491.00, the future to 115.00): the GTT fires and its child rests unfilled until
the day's close ends it. The next trading day's start finds the place under way in the
journal and, on a book with history rows, that GTT triggered on the earlier day, with no
child of it in today's order book and the leg unchanged: the place fired before today, its
child ended, so the leg gets one stop GTT for its units again with no lock (a book of active
GTTs only, which lists no triggered row, already did so). With the price past the stop at
that start, the leg on the book with history rows is exited at market instead, flagged
stop_crossed (the leg is protected again as for any stop GTT that ended outside the
session). A leg the start
cannot tell (the account holds more than the strategy) is never counted covered by the
session's stops supervisor while no read showed its stop GTT resting (its place never
reached the broker, and the next day's books cannot show it unfired).

Expected values come from the scenarios and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from crash_sweep import (
    CNC,
    GAP_WHILE_DOWN,
    NRML,
    alerted,
    check,
    continue_next_day,
    crashed_at,
    fall_while_down,
    units_held,
)
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES

from openalgo.backtest._live._types import LOGGER_NAME

LEGS = pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
#: The locks that say the session could not tell something.
CANNOT_TELL = {"gtt_unresolved", "reconciliation"}
#: The next day's price past each leg's stop (trigger 497.00 and 117.00), rupees.
PAST_THE_STOP = {"Cnc": 495.0, "Nrml": 116.0}


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def lost_place_gapped(make_fake_openalgo, tmp_path, leg, analyzer, history):
    """The entry scenario on `leg` crashed after the stop GTT's place reached the broker,
    then the gap below the child's limit while no session runs: (sweep, patch)."""
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "after placegttorder"
    )
    fall_while_down(sweep, GAP_WHILE_DOWN[leg.name])
    return sweep, patch


def active_stop_gtts(sweep):
    """The units of each GTT of the strategy resting at the fake."""
    fake, name = sweep.world.fake, sweep.strategy.__name__
    return [g.quantity for g in fake.gtts(fake.mode) if g.active and g.strategy == name]


def locks(sweep, outcome):
    name = sweep.strategy.__name__
    return {lock.reason for lock in outcome.locks if lock.strategy == name}


@MODES
@BOOKS
@LEGS
def test_a_lost_place_fired_on_an_earlier_day_gets_one_stop_gtt_the_next_day(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    sweep, patch = lost_place_gapped(make_fake_openalgo, tmp_path, leg, analyzer, history)
    try:
        caplog.clear()
        since = len(caplog.records)
        outcome = continue_next_day(sweep)
        assert not isinstance(outcome, Exception), outcome
        assert units_held(sweep.world.fake._venue, leg) == leg.units
        assert active_stop_gtts(sweep) == [leg.units]
        assert not locks(sweep, outcome) & CANNOT_TELL
        name = sweep.strategy.__name__
        (position,) = [p for p in outcome.open_positions if p.strategy == name]
        assert (round(position.units), position.stop_confirmed) == (leg.units, True)
        assert check(sweep, outcome, alerted(caplog), alerted(caplog, since)) == []
    finally:
        patch.undo()


@MODES
@LEGS
def test_a_lost_place_fired_on_an_earlier_day_is_exited_when_the_price_is_past_the_stop(
    make_fake_openalgo, tmp_path, caplog, analyzer, leg
):
    sweep, patch = lost_place_gapped(make_fake_openalgo, tmp_path, leg, analyzer, True)

    def below_the_stop(sweep):
        price = PAST_THE_STOP[leg.name]
        if leg is CNC:
            sweep.world.script.price = lambda now_ns: price
        else:
            sweep.world.future_price = lambda now_ns: price

    try:
        caplog.clear()
        outcome = continue_next_day(sweep, before_start=below_the_stop)
        assert not isinstance(outcome, Exception), outcome
        assert units_held(sweep.world.fake._venue, leg) == 0
        assert active_stop_gtts(sweep) == []
        name = sweep.strategy.__name__
        sold = [f for f in outcome.fills if f.strategy == name and f.action == "SELL"]
        assert [(round(f.units), f.flags) for f in sold] == [(leg.units, ("stop_crossed",))]
        assert not locks(sweep, outcome) & CANNOT_TELL
    finally:
        patch.undo()


def bought_by_hand(sweep):
    """At the next day's start another client buys the leg's units again: the start's
    read shows the leg holding more than the session's units, so it cannot tell."""
    leg = sweep.leg
    sweep.world.fake.client().placeorder(
        strategy="manual",
        symbol=leg.symbol,
        action="BUY",
        exchange=leg.exchange,
        price_type="MARKET",
        product=leg.product,
        quantity=leg.units,
    )


@MODES
@BOOKS
@LEGS
def test_a_stop_gtt_no_read_showed_resting_is_not_counted_covered(
    make_fake_openalgo, tmp_path, analyzer, history, leg
):
    # The place never reached the broker, and the next day's books cannot show it unfired:
    # it is not placed again, and its kernel GTT rests untold.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "before placegttorder"
    )
    name = sweep.strategy.__name__
    sweep.world.trace.left_unprotected_by_decision(
        name, "20-positional-live 3.1: a place under way that cannot be told is never placed"
    )
    try:
        outcome = continue_next_day(sweep, before_start=bought_by_hand)
        assert not isinstance(outcome, Exception), outcome
        (position,) = [p for p in outcome.open_positions if p.strategy == name]
        assert position.stop_confirmed is False
        assert active_stop_gtts(sweep) == []
        closing = sweep.world.trace.runs[-1].closing[name]
        assert closing.stop_covers == 0
    finally:
        patch.undo()
