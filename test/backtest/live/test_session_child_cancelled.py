"""A fired stop GTT whose child was cancelled with nothing filled, and the leg sold by hand
(the review of unit N5d, round 5, finding 1), on the fake OpenAlgo, in sandbox and broker
modes and on both GTT book shapes.

- **While no session ran.** The stop GTT rests for a CNC leg (10 SBIN, trigger 497.00,
  limit 492.00) or an NRML leg (65 units of a NIFTY future, trigger 117.00): kept by a
  Ctrl+C, or left at the broker by a crash after its place reached the broker with the
  answer lost. The price gaps through the trigger and the child's limit, so the GTT fires
  and its LIMIT child rests unfilled; the trader cancels the child and sells the leg's
  units by hand (one order, or two of half the units each, so no sale has the child's
  units), the sales in the trade book. The same day's restart finds the cancelled child:
  it filled nothing, so it explains no fall of the leg. The fall is the trader's sale: the
  strategy's entries are locked as a mismatch with an alert, nothing is exited, and no
  order of the strategy goes after the child. The broker ends flat, never short.
- **During a session.** The GTT fires and its child rests unfilled; within the base bar
  the trader sells the leg by hand, then cancels the child. The exit the kernel makes of
  what the child left waits for a read of the books, which shows the sale, so it is never
  sent. The same child cancelled with no sale: the exit goes after the read (its
  `exit_awaits_read` event before the exit's place), as after the kernel's own cancel of
  the child after a base bar (`test_session_child_unfilled_guard`).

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
    build,
    continue_same_day,
    crashed_at,
    fall_while_down,
    run_first,
    units_held,
)
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES, STOP_AT, CncHold, gtt_world, sells
from session_samples import alerts, ist
from stops_samples import at_price, events

from openalgo.backtest._live._types import LOGGER_NAME

SALES = pytest.mark.parametrize("sales", [1, 2], ids=["one sale", "two sales"])
#: When the price gaps through the stop in the session, below the child's limit (492.00).
GAP_AT, GAPPED_TO = ist(14, 43, 30), 490.0
#: When the trader sells by hand and cancels the child in the session: within the base bar
#: after the trigger, before the kernel cancels the child itself.
SOLD_AT, CANCELLED_AT = ist(14, 43, 50), ist(14, 43, 55)


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def cancel_child_and_sell(fake, leg, sales):
    """Cancel each order working at the fake (the fired GTT's child) and sell what the
    account holds of the leg by hand in `sales` MARKET orders of no strategy of the
    session; the sales' trades are in the trade book."""
    client = fake.client()
    for order in fake.orders(fake.mode):
        if order.status == "open":
            client.cancelorder(order_id=order.order_id, strategy=order.strategy)
    units = units_held(fake._venue, leg)
    for _ in range(sales):
        client.placeorder(
            strategy="manual",
            symbol=leg.symbol,
            action="SELL",
            exchange=leg.exchange,
            price_type="MARKET",
            product=leg.product,
            quantity=units // sales,
        )


def kept_by_ctrl_c(make_fake_openalgo, tmp_path, leg, analyzer, history):
    """The entry scenario on `leg` run to its own Ctrl+C, which keeps the leg with its stop
    GTT resting: the sweep and its patch, which the caller undoes."""
    patch = pytest.MonkeyPatch()
    scenario = next(s for s in SCENARIOS if s.name == "entry")
    shape = {"analyzer": analyzer, "history": history}
    sweep = build(make_fake_openalgo, patch, tmp_path / "c", scenario, leg, **shape, target=None)
    assert run_first(sweep) is not None
    return sweep, patch


def lost_place(make_fake_openalgo, tmp_path, leg, analyzer, history):
    """The entry scenario on `leg` ended by a crash after the stop GTT's place reached the
    broker, its answer lost."""
    return crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "after placegttorder"
    )


VARIANTS = pytest.mark.parametrize(
    "variant", [kept_by_ctrl_c, lost_place], ids=["after a Ctrl+C", "after a lost place"]
)


def strategy_orders(fake, name):
    """(action, price type, units, status) of each order of strategy `name` at the fake."""
    return [
        (o.action, o.price_type, o.quantity, o.status)
        for o in fake.orders(fake.mode)
        if o.strategy == name
    ]


def restart_after_cancel_and_sale(
    make_fake_openalgo, tmp_path, variant, leg, analyzer, history, sales
):
    """The leg kept or crashed (`variant`), the gap, the child cancelled and the leg sold by
    hand while no session runs, then the same day's restart: (sweep, outcome)."""
    sweep, patch = variant(make_fake_openalgo, tmp_path, leg, analyzer, history)
    try:
        fall_while_down(sweep, GAP_WHILE_DOWN[leg.name])
        world = sweep.world
        world.script.sleep(10)
        (child,) = [o for o in world.fake.orders(world.fake.mode) if o.status == "open"]
        assert (child.action, child.price_type, child.filled) == ("SELL", "LIMIT", 0)
        cancel_child_and_sell(world.fake, leg, sales)
        assert units_held(world.fake._venue, leg) == 0
        return sweep, continue_same_day(sweep)
    finally:
        patch.undo()


@MODES
@BOOKS
@SALES
@VARIANTS
def test_a_cancelled_child_explains_no_fall_and_nothing_is_sold_after_a_sale_by_hand(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, variant, sales
):
    sweep, outcome = restart_after_cancel_and_sale(
        make_fake_openalgo, tmp_path, variant, CNC, analyzer, history, sales
    )
    fake, name = sweep.world.fake, sweep.strategy.__name__
    assert not isinstance(outcome, Exception), outcome
    assert units_held(fake._venue, CNC) == 0
    # The entry and the cancelled child, nothing after them.
    assert strategy_orders(fake, name) == [
        ("BUY", "MARKET", 10, "complete"),
        ("SELL", "LIMIT", 10, "cancelled"),
    ]
    assert not [p for p in outcome.open_positions if p.strategy == name]
    assert "reconciliation" in {lock.reason for lock in outcome.locks if lock.strategy == name}
    assert any(name in text for text in alerts(caplog, "reconcile_mismatch"))


@MODES
@BOOKS
@VARIANTS
def test_a_cancelled_child_of_an_nrml_leg_sold_by_hand_sends_nothing(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, variant
):
    sweep, outcome = restart_after_cancel_and_sale(
        make_fake_openalgo, tmp_path, variant, NRML, analyzer, history, 1
    )
    fake, name = sweep.world.fake, sweep.strategy.__name__
    assert not isinstance(outcome, Exception), outcome
    assert units_held(fake._venue, NRML) == 0
    assert strategy_orders(fake, name) == [
        ("BUY", "MARKET", NRML.units, "complete"),
        ("SELL", "LIMIT", NRML.units, "cancelled"),
    ]
    assert "reconciliation" in {lock.reason for lock in outcome.locks if lock.strategy == name}


def manual_sale(world):
    """Sell the 10 SBIN the account holds by hand (a MARKET order of no session strategy)."""
    world.fake.client().placeorder(
        strategy="manual",
        symbol="SBIN",
        action="SELL",
        exchange="NSE",
        price_type="MARKET",
        product="CNC",
        quantity=10,
    )


def cancel_child(world):
    """Cancel the fired GTT's child, the LIMIT SELL working at the fake."""
    fake = world.fake
    (child,) = [o for o in fake.orders(fake.mode) if o.status == "open" and o.action == "SELL"]
    fake.client().cancelorder(order_id=child.order_id, strategy=child.strategy)


@MODES
@BOOKS
def test_a_child_cancelled_outside_the_session_after_a_sale_by_hand_sends_no_exit(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer, history
):
    world = gtt_world(make_fake_openalgo, monkeypatch, tmp_path, history=history, analyzer=analyzer)
    at_price(world, GAP_AT, GAPPED_TO)
    world.script.at(SOLD_AT, lambda: manual_sale(world))
    world.script.at(CANCELLED_AT, lambda: cancel_child(world))
    world.stop_at(STOP_AT)

    outcome = world.run(CncHold)

    # The child, cancelled, and no market exit of the strategy after it.
    assert sells(world) == [("LIMIT", 10, "cancelled"), ("MARKET", 10, "complete")]
    (sale,) = [
        o
        for o in world.fake.orders(world.fake.mode)
        if o.price_type == "MARKET" and o.action == "SELL"
    ]
    assert sale.strategy == "manual"
    assert units_held(world.fake._venue, CNC) == 0
    assert not outcome.open_positions


@MODES
@BOOKS
def test_a_child_cancelled_outside_the_session_with_the_leg_held_is_exited_after_a_read(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer, history
):
    world = gtt_world(make_fake_openalgo, monkeypatch, tmp_path, history=history, analyzer=analyzer)
    at_price(world, GAP_AT, GAPPED_TO)
    world.script.at(CANCELLED_AT, lambda: cancel_child(world))
    world.stop_at(STOP_AT)

    outcome = world.run(CncHold)

    assert sells(world) == [("LIMIT", 10, "cancelled"), ("MARKET", 10, "complete")]
    (exit_order,) = [
        o
        for o in world.fake.orders(world.fake.mode)
        if o.price_type == "MARKET" and o.action == "SELL"
    ]
    assert exit_order.strategy == "CncHold"
    assert units_held(world.fake._venue, CNC) == 0
    sold = [f for f in outcome.fills if f.action == "SELL"]
    assert [(round(f.units), f.flags) for f in sold] == [(10, ("gtt_child_unfilled",))]
    # The exit waited for a read asked for when the child's cancel was heard.
    (awaited,) = events(outcome, "exit_awaits_read")
    (exit_place,) = [
        event
        for event in events(outcome, "request")
        if event.get("type") == "PlaceRequest" and event.get("purpose") == "risk_exit"
    ]
    assert awaited["ts_ns"] <= exit_place["ts_ns"]
