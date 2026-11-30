"""A fired stop GTT's child that rests unfilled during a session while the trader sells the
leg by hand without cancelling it (the review of unit N5d, round 6, finding 1; the lead's
ruling 1 of 2026-11-30), on the fake OpenAlgo, in sandbox and broker modes and on both GTT
book shapes.

The CNC leg is `positional_samples`': 10 SBIN bought at 500.00 at 14:42:01 with a stop GTT
(trigger 497.00, the child's limit 492.00). At 14:43:30 SBIN gaps to 490.00, below the
child's limit: the GTT fires and its LIMIT child rests unfilled. The NRML leg is the crash
sweep's: 65 units of a NIFTY future bought at 120.00 with a stop GTT (trigger 117.00, the
child's limit 115.80), the future gapped to 115.00 at 14:43:30.

- **A sale by hand before the kernel's cancel, or after it before its exit.** The kernel
  cancels the child after a base bar (its request at 14:44:35) and makes a market exit of
  what it left (`gtt_child_unfilled`). That exit waits for a read of the books, whoever
  cancelled the child, and passes the exit guard against the broker's units: the books show
  the sale, so nothing is sent for the units the account no longer holds; the strategy's
  entries are locked as a mismatch with an alert. The broker ends flat, never short.
- **The child still working when a read shows the sale.** The session's read after the
  sale (another client's fill on the instrument) shows the account holding fewer units than
  the child would sell: the session cancels the child as a safe correction, named in an
  ERROR alert, before the price comes back above its limit and fills it.
- **The leg held, no sale.** The exit the kernel makes of the cancelled child goes after a
  read of the books (the `exit_awaits_read` event before its place), and the leg ends flat.

Expected values come from the scenarios and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from carry_samples import DAY1, on
from crash_sweep import CNC, NRML, SCENARIOS, build, units_held
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES, STOP_AT, CncHold, gtt_world
from session_samples import alerts, ist
from stops_samples import at_price, events

from openalgo.backtest._live._types import LOGGER_NAME

#: When the price gaps through the stop's trigger and below the child's limit.
GAP_AT = (14, 43, 30)
#: SBIN's and the future's price after the gap, rupees: below each child's limit.
CNC_GAPPED, NRML_GAPPED = 490.0, 115.0
#: When the trader sells by hand: within the base bar after the trigger (before the
#: kernel's cancel, sent at 14:44:35), and after that cancel, before its exit could go.
BEFORE_CANCEL = [(14, 43, 50), (14, 44, 20)]
AFTER_CANCEL = [(14, 44, 36)]
SOLD = pytest.mark.parametrize(
    "sold", BEFORE_CANCEL + AFTER_CANCEL, ids=lambda t: "sold at {:02d}:{:02d}:{:02d}".format(*t)
)


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def sell_by_hand(world, leg, units):
    """Sell `units` of `leg` by hand: a MARKET order of no strategy of the session."""
    world.fake.client().placeorder(
        strategy="manual",
        symbol=leg.symbol,
        action="SELL",
        exchange=leg.exchange,
        price_type="MARKET",
        product=leg.product,
        quantity=units,
    )


def strategy_orders(fake, name):
    """(action, price type, units, status) of each order of strategy `name` at the fake."""
    return [
        (o.action, o.price_type, o.quantity, o.status)
        for o in fake.orders(fake.mode)
        if o.strategy == name
    ]


def kinds_in_order(outcome, *kinds):
    """The event stream's kinds among `kinds`, oldest first, with a place request of the
    exit named "exit_place"."""
    seen = []
    for kind in kinds:
        for event in events(outcome, kind):
            seen.append((event["ts_ns"], kind))
    for event in events(outcome, "request"):
        if event.get("type") == "PlaceRequest" and event.get("purpose") == "risk_exit":
            seen.append((event["ts_ns"], "exit_place"))
    return [kind for _, kind in sorted(seen)]


def cnc_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history):
    """The CNC leg's world with the gap at `GAP_AT` and the session's Ctrl+C at 14:46."""
    world = gtt_world(make_fake_openalgo, monkeypatch, tmp_path, history=history, analyzer=analyzer)
    at_price(world, ist(*GAP_AT), CNC_GAPPED)
    world.stop_at(STOP_AT)
    return world


@MODES
@BOOKS
@SOLD
def test_a_cnc_leg_sold_by_hand_while_its_child_works_gets_no_exit_for_the_sold_units(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history, sold
):
    world = cnc_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    world.script.at(ist(*sold), lambda: sell_by_hand(world, CNC, CNC.units))

    outcome = world.run(CncHold)

    fake = world.fake
    assert units_held(fake._venue, CNC) == 0
    # The entry and the child, cancelled; no market exit of the strategy after it.
    assert strategy_orders(fake, "CncHold") == [
        ("BUY", "MARKET", 10, "complete"),
        ("SELL", "LIMIT", 10, "cancelled"),
    ]
    assert "reconciliation" in {lock.reason for lock in outcome.locks}
    assert any("CncHold" in text for text in alerts(caplog, "reconcile_mismatch"))


@MODES
@BOOKS
def test_a_child_still_working_after_a_sale_by_hand_is_cancelled_before_it_can_fill(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    world = cnc_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    world.script.at(ist(14, 43, 50), lambda: sell_by_hand(world, CNC, CNC.units))
    # Back above the child's limit (492.00) within the base bar: the child would fill.
    at_price(world, ist(14, 44, 10), 495.0)

    outcome = world.run(CncHold)

    fake = world.fake
    assert units_held(fake._venue, CNC) == 0
    (child,) = [
        o for o in fake.orders(fake.mode) if o.strategy == "CncHold" and o.price_type == "LIMIT"
    ]
    assert (child.status, child.filled) == ("cancelled", 0)
    cancelled = alerts(caplog, "error")
    assert any(child.order_id in text and "cancel" in text for text in cancelled), cancelled
    assert not [
        o
        for o in fake.orders(fake.mode)
        if o.strategy == "CncHold" and o.price_type == "MARKET" and o.action == "SELL"
    ]
    assert "reconciliation" in {lock.reason for lock in outcome.locks}


@MODES
@BOOKS
def test_the_exit_of_a_child_the_kernel_cancelled_waits_for_a_read(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer, history
):
    world = cnc_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)

    outcome = world.run(CncHold)

    fake = world.fake
    assert strategy_orders(fake, "CncHold") == [
        ("BUY", "MARKET", 10, "complete"),
        ("SELL", "LIMIT", 10, "cancelled"),
        ("SELL", "MARKET", 10, "complete"),
    ]
    assert units_held(fake._venue, CNC) == 0
    order = kinds_in_order(outcome, "exit_awaits_read")
    assert order.index("exit_awaits_read") < order.index("exit_place"), order
    sold = [f for f in outcome.fills if f.action == "SELL"]
    assert [(round(f.units), f.flags) for f in sold] == [(10, ("gtt_child_unfilled",))]


@MODES
@BOOKS
@SOLD
def test_an_nrml_leg_sold_by_hand_while_its_child_works_gets_no_exit_for_the_sold_units(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, sold
):
    scenario = next(s for s in SCENARIOS if s.name == "entry")
    with pytest.MonkeyPatch.context() as patch:
        shape = {"analyzer": analyzer, "history": history}
        sweep = build(make_fake_openalgo, patch, tmp_path, scenario, NRML, **shape, target=None)
        world = sweep.world
        sweep.points.active = False
        gap_at = on(DAY1, *GAP_AT)
        world.future_price = lambda now_ns: NRML_GAPPED if now_ns >= gap_at else NRML.base
        world.script.at(on(DAY1, *sold), lambda: sell_by_hand(world, NRML, NRML.units))
        world.stop_at(on(DAY1, 14, 47, 0))

        outcome = world.run(sweep.strategy)

        fake, name = world.fake, sweep.strategy.__name__
        assert units_held(fake._venue, NRML) == 0
        assert strategy_orders(fake, name) == [
            ("BUY", "MARKET", NRML.units, "complete"),
            ("SELL", "LIMIT", NRML.units, "cancelled"),
        ]
        assert "reconciliation" in {lock.reason for lock in outcome.locks}
        assert any(name in text for text in alerts(caplog, "reconcile_mismatch"))
