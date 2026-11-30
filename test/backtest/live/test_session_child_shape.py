"""A fired stop GTT's child told apart from other orders by its very shape, a LIMIT for the
GTT's units at the GTT's limit price (the review of unit N5d, round 6, lows 4 and 5; the
lead's rulings 4 and 5 of 2026-11-30), on the fake OpenAlgo, in sandbox and broker modes
and on both GTT book shapes, CNC (10 SBIN, trigger 497.00, limit 492.00) and NRML (65 units
of a NIFTY future, trigger 117.00, limit 115.80).

- **A lost place, then a gap through the limit (low 4).** The crash sweep's entry scenario
  ends after the stop GTT's place reached the broker, its answer lost; the price gaps below
  the child's limit while no session runs, so the GTT fires and its LIMIT child rests
  unfilled. The same day's restart binds that child (the one working order of its shape)
  and follows it: unfilled after a base bar, the kernel cancels it and exits what it left
  at market (flagged gtt_child_unfilled), after a read of the books. The leg ends flat with
  no lock.
- **The child left working after a sale by hand while no session ran (low 5).** The leg is
  kept by a Ctrl+C, or its stop GTT's place lost at a crash; the GTT fires on the
  gap, its child rests, and the trader sells the leg by hand at market without cancelling
  it. The restart binds the child (the sale has another price type), and since the account
  holds fewer units than it would sell, it is cancelled as a safe correction, named in an
  alert (with the adoption of the sale's trades that leaves the leg flat); the price back
  above the child's limit later fills nothing. Entries stay locked as a mismatch, and the
  account never ends short.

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
    continue_same_day,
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
#: The locks that say the session could not tell something.
CANNOT_TELL = {"gtt_unresolved", "reconciliation"}
#: A price back above each child's limit (492.00 and 115.80), rupees.
ABOVE_THE_LIMIT = {"Cnc": 495.0, "Nrml": 116.5}


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def strategy_orders(fake, name):
    """(action, price type, units, status, filled) of each order of strategy `name`."""
    return [
        (o.action, o.price_type, o.quantity, o.status, o.filled)
        for o in fake.orders(fake.mode)
        if o.strategy == name
    ]


def locks(sweep, outcome):
    name = sweep.strategy.__name__
    return {lock.reason for lock in outcome.locks if lock.strategy == name}


@MODES
@BOOKS
@LEGS
def test_a_lost_place_that_fired_on_a_gap_has_its_working_child_followed_and_exited(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "after placegttorder"
    )
    try:
        fall_while_down(sweep, GAP_WHILE_DOWN[leg.name])
        caplog.clear()
        since = len(caplog.records)
        outcome = continue_same_day(sweep)
        assert not isinstance(outcome, Exception), outcome
        fake, name = sweep.world.fake, sweep.strategy.__name__
        assert units_held(fake._venue, leg) == 0
        sold = [f for f in outcome.fills if f.strategy == name and f.action == "SELL"]
        assert [(round(f.units), f.flags) for f in sold] == [(leg.units, ("gtt_child_unfilled",))]
        assert not locks(sweep, outcome) & CANNOT_TELL
        assert check(sweep, outcome, alerted(caplog), alerted(caplog, since)) == []
    finally:
        patch.undo()


def kept_by_ctrl_c(make_fake_openalgo, tmp_path, leg, analyzer, history):
    """The entry scenario on `leg` run to its own Ctrl+C, which keeps the leg with its stop
    GTT resting: (sweep, patch)."""
    patch = pytest.MonkeyPatch()
    scenario = next(s for s in SCENARIOS if s.name == "entry")
    shape = {"analyzer": analyzer, "history": history}
    sweep = build(make_fake_openalgo, patch, tmp_path / "c", scenario, leg, **shape, target=None)
    assert run_first(sweep) is not None
    return sweep, patch


def lost_place(make_fake_openalgo, tmp_path, leg, analyzer, history):
    """The entry scenario on `leg` ended after the stop GTT's place reached the broker."""
    return crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "after placegttorder"
    )


def sold_with_the_child_working(sweep, leg):
    """The gap fires the GTT and its child rests; the trader sells the leg by hand at
    market without cancelling the child; the price comes back above the child's limit
    two and a half minutes later."""
    fall_while_down(sweep, GAP_WHILE_DOWN[leg.name])
    world, fake = sweep.world, sweep.world.fake
    world.script.sleep(10)
    fake.client().placeorder(
        strategy="manual",
        symbol=leg.symbol,
        action="SELL",
        exchange=leg.exchange,
        price_type="MARKET",
        product=leg.product,
        quantity=units_held(fake._venue, leg),
    )
    back_at, price = fake.clock.now() + 150 * 10**9, ABOVE_THE_LIMIT[leg.name]
    if leg is CNC:
        prior = world.script.price
        world.script.price = lambda now_ns: price if now_ns >= back_at else prior(now_ns)
    else:
        moved = world.future_price
        world.future_price = lambda now_ns: price if now_ns >= back_at else moved(now_ns)


def check_child_cancelled(sweep, outcome, caplog, leg):
    fake, name = sweep.world.fake, sweep.strategy.__name__
    assert not isinstance(outcome, Exception), outcome
    assert units_held(fake._venue, leg) == 0
    assert strategy_orders(fake, name) == [
        ("BUY", "MARKET", leg.units, "complete", leg.units),
        ("SELL", "LIMIT", leg.units, "cancelled", 0),
    ]
    (child,) = [o for o in fake.orders(fake.mode) if o.strategy == name and o.action == "SELL"]
    named = [*alerts(caplog, "error"), *alerts(caplog, "reconcile_mismatch")]
    assert any(child.order_id in text and "cancel" in text for text in named), named
    assert "reconciliation" in locks(sweep, outcome)


@MODES
@BOOKS
@LEGS
def test_a_child_left_working_after_a_sale_by_hand_is_cancelled_at_the_restart(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    sweep, patch = kept_by_ctrl_c(make_fake_openalgo, tmp_path, leg, analyzer, history)
    try:
        sold_with_the_child_working(sweep, leg)
        caplog.clear()
        outcome = continue_same_day(sweep)
        check_child_cancelled(sweep, outcome, caplog, leg)
    finally:
        patch.undo()


@MODES
@BOOKS
@LEGS
def test_a_lost_places_child_left_working_after_a_sale_by_hand_is_cancelled_at_the_restart(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    sweep, patch = lost_place(make_fake_openalgo, tmp_path, leg, analyzer, history)
    try:
        sold_with_the_child_working(sweep, leg)
        caplog.clear()
        outcome = continue_same_day(sweep)
        check_child_cancelled(sweep, outcome, caplog, leg)
    finally:
        patch.undo()
