"""How the next day's start line names a carried leg's stop GTT (the lead's ruling 12 of
2026-11-30; the sandbox run of 2026-11-30, item 4), on the fake OpenAlgo, in sandbox and
broker modes, on both GTT book shapes.

The crash sweep's entry scenario runs to its Ctrl+C, which keeps its leg (10 SBIN CNC bought
at 500.00, or 65 units of a NIFTY future at 120.00) with its stop GTT confirmed (trigger
497.00, child limit 492.00; or 117.00 and 115.80). Then, before the next day's start:

- **the stop GTT fires with its child working**: 25 s before the start the price gaps
  below the child's limit, so the GTT fires and its LIMIT child rests unfilled; the start
  finds the child and follows it, and its line names the fire and the child, never "no
  stop at the broker";
- **the trader modifies the stop GTT by hand** to another trigger: the start's read finds
  its terms other than the session's, and its line never calls it confirmed at the broker.

Expected values come from the scenarios and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from crash_sweep import CNC, GAP_WHILE_DOWN, NRML, SCENARIOS, build, continue_next_day, run_first
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES

from openalgo.backtest._live._types import LOGGER_NAME

LEGS = pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
#: How long before the next day's start the price gaps through the child's limit, seconds.
GAP_BEFORE_START_S = 25
#: The trigger the trader moves each leg's stop GTT to by hand, rupees.
MOVED_TRIGGER = {"Cnc": 490.0, "Nrml": 110.0}


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def kept_overnight(make_fake_openalgo, monkeypatch, tmp_path, leg, analyzer, history):
    """The entry scenario on `leg` run to its Ctrl+C, its leg kept with its stop GTT."""
    scenario = next(s for s in SCENARIOS if s.name == "entry")
    sweep = build(
        make_fake_openalgo,
        monkeypatch,
        tmp_path,
        scenario,
        leg,
        analyzer=analyzer,
        history=history,
        target=None,
    )
    assert run_first(sweep) is not None
    return sweep


def start_line(sweep):
    """The next day's start line of the strategy's continued leg."""
    name = sweep.strategy.__name__
    lines = sweep.world.lines[sweep.lines_from :]
    (line,) = [text for text in lines if text.startswith(f"{name}: continued from")]
    return line


def gap_before_start(sweep):
    """The price gaps below the stop's child limit `GAP_BEFORE_START_S` before the start."""
    world, leg = sweep.world, sweep.leg
    now, price = world.fake.clock.now(), leg.base - GAP_WHILE_DOWN[leg.name]
    if leg is CNC:
        before = world.script.price
        world.script.price = lambda now_ns: price if now_ns >= now else before(now_ns)
    else:
        moved = world.future_price
        world.future_price = lambda now_ns: price if now_ns >= now else moved(now_ns)
    world.script.sleep(GAP_BEFORE_START_S)


@MODES
@BOOKS
@LEGS
def test_a_start_line_names_a_stop_gtt_that_fired_before_it_with_its_child_working(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer, history, leg
):
    sweep = kept_overnight(make_fake_openalgo, monkeypatch, tmp_path, leg, analyzer, history)
    fake = sweep.world.fake
    (trigger_id,) = [g.trigger_id for g in fake.gtts(fake.mode) if g.active]
    continue_next_day(sweep, before_start=gap_before_start)
    # The GTT's child is the day's first LIMIT order on the leg (the kernel may exit what
    # it leaves at market later).
    limits = [o for o in fake.orders(fake.mode) if o.symbol == leg.symbol]
    child = next(o.order_id for o in limits if o.price_type == "LIMIT")
    line = start_line(sweep)
    assert f"its stop GTT {trigger_id} fired; its child order {child} is working" in line
    assert "no stop at the broker" not in line


@MODES
@BOOKS
@LEGS
def test_a_start_line_never_calls_confirmed_a_stop_gtt_the_trader_modified_by_hand(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer, history, leg
):
    sweep = kept_overnight(make_fake_openalgo, monkeypatch, tmp_path, leg, analyzer, history)
    fake = sweep.world.fake
    (gtt,) = [g for g in fake.gtts(fake.mode) if g.active]
    name = sweep.strategy.__name__
    sweep.world.trace.left_unprotected_by_decision(
        name, "a stop GTT the trader modified by hand is never called confirmed"
    )

    def modified_by_hand(sweep):
        fake.client().modifygttorder(
            trigger_id=gtt.trigger_id,
            strategy=gtt.strategy,
            symbol=gtt.symbol,
            action=gtt.action,
            exchange=gtt.exchange,
            product=gtt.product,
            quantity=gtt.quantity,
            price=gtt.price,
            triggerprice_sl=MOVED_TRIGGER[leg.name],
        )

    continue_next_day(sweep, before_start=modified_by_hand)
    line = start_line(sweep)
    assert "confirmed at the broker" in line
    assert "not confirmed at the broker" in line
