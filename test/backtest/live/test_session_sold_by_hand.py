"""A CNC or NRML leg sold by hand while no session ran, found by the next start, on the fake
OpenAlgo (20-positional-live 7.3; the review of unit N5d, round 1), in sandbox and broker
modes and on both GTT book shapes.

Each case is a scenario of the crash sweep (`crash_sweep`) with no price move of its own: the
leg (10 SBIN in CNC, or one lot of 65 of a NIFTY future in NRML) is bought at 14:42:01 IST
with a stop GTT 3 points below, and the session is stopped by Ctrl+C, which keeps the leg and
its GTT. While no session runs (10 seconds later, or at the next trading day's start) the
account's units are sold by hand, the sale's trades left out of the trade books the session
reads, so nothing explains the fall. A minute after the next start the price rises 4 points:
the stop trails, moves to breakeven, or the targets are reached.

The start does not refuse a leg whose stop is a GTT: its entries are locked as a
reconciliation mismatch with an alert naming it, and nothing is sent for units the account
no longer holds. The stop GTT rests as it was; every move of it (a trail, a breakeven, a cut
for a partial exit), its cancel and every exit is held by the exit guard while the books
show the leg flat. A leg whose stop is a day stop order (`positional_stops="rearm_daily"`)
is refused by the same day's restart, as an MIS leg is: a trail of a working day stop
cannot be held by the units it covers.

Expected values come from the fake's books and the scenario, never from the session's code.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest
from carry_samples import DAY2, on
from crash_samples import SENDS
from crash_sweep import (
    CNC,
    NRML,
    RESTART_AFTER_S,
    SCENARIOS,
    alerted,
    build,
    check,
    continue_next_day_sold_by_hand,
    continue_sold_by_hand,
    crashed_at,
    run_first,
)
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES, calls
from session_samples import NS

from openalgo.backtest._live._types import LOGGER_NAME
from openalgo.backtest.errors import LiveError

#: The scenarios whose stop or targets move once the price rises after the sale by hand.
MOVES = ("trail", "breakeven", "partial", "target")
LEGS = pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def stopped(make_fake_openalgo, monkeypatch, tmp_path, name, leg, analyzer, history):
    """Scenario `name` of the sweep on `leg`, with no price move of its own, run to its
    Ctrl+C (which keeps the leg with its stop)."""
    scenario = next(s for s in SCENARIOS if s.name == name)
    scenario = dataclasses.replace(scenario, move=None)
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


def sent_since(sweep, since_ns):
    """(endpoint, action, quantity) of each call of the session that changed the fake's
    books from `since_ns` on (the sale by hand is not the session's)."""
    return [
        (c.what, c.detail["request"].get("action"), c.detail["request"].get("quantity"))
        for c in calls(sweep.world, *SENDS)
        if c.ts_ns >= since_ns and c.detail["request"].get("strategy") != "manual"
    ]


def resting(sweep):
    """(units, trigger) of each GTT active at the fake."""
    fake = sweep.world.fake
    return [(g.quantity, g.trigger) for g in fake.gtts(fake.mode) if g.active]


def locks(outcome, name):
    return {lock.reason for lock in outcome.locks if lock.strategy == name}


@MODES
@BOOKS
@LEGS
@pytest.mark.parametrize("name", MOVES)
def test_after_a_sale_by_hand_the_same_days_restart_sends_nothing_for_units_not_held(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history, leg, name
):
    sweep = stopped(make_fake_openalgo, monkeypatch, tmp_path, name, leg, analyzer, history)
    before = resting(sweep)
    restart_ns = sweep.world.fake.clock.now() + RESTART_AFTER_S * NS

    outcome = continue_sold_by_hand(sweep)

    assert not isinstance(outcome, Exception)
    assert sent_since(sweep, restart_ns) == []
    assert resting(sweep) == before
    assert "reconciliation" in locks(outcome, sweep.strategy.__name__)
    assert check(sweep, outcome, alerted(caplog)) == []


@MODES
@BOOKS
@LEGS
def test_after_a_sale_by_hand_the_next_days_start_sends_nothing_for_units_not_held(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history, leg
):
    sweep = stopped(make_fake_openalgo, monkeypatch, tmp_path, "trail", leg, analyzer, history)
    before = resting(sweep)

    outcome = continue_next_day_sold_by_hand(sweep)

    assert not isinstance(outcome, Exception)
    assert sent_since(sweep, on(DAY2, 0, 0)) == []
    assert resting(sweep) == before
    assert "reconciliation" in locks(outcome, sweep.strategy.__name__)
    assert check(sweep, outcome, alerted(caplog)) == []


@MODES
@LEGS
def test_a_rearm_daily_leg_sold_by_hand_still_refuses_the_same_days_restart(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer, leg
):
    # The day stop (an SL-M for the leg's units) works on at the broker after the sale: the
    # refused start sends nothing, and its words name that stop, which a trigger would
    # fill for units the account no longer holds (with NRML, a short), and tell the trader
    # to cancel it and check the books.
    sweep = stopped(make_fake_openalgo, monkeypatch, tmp_path, "rearm", leg, analyzer, True)
    sweep.world.trace.waive("exits within the position", "a refused start sends nothing")
    sweep.world.trace.waive("no orphan", "a refused start sends nothing: the day stop works on")
    restart_ns = sweep.world.fake.clock.now() + RESTART_AFTER_S * NS

    refused = continue_sold_by_hand(sweep)

    fake = sweep.world.fake
    (stop,) = [o for o in fake.orders(fake.mode) if o.status == "trigger pending"]
    assert (stop.price_type, stop.action, stop.quantity) == ("SL-M", "SELL", leg.units)
    assert isinstance(refused, LiveError)
    assert str(refused) == (
        f"the start cannot resume: the journal holds {leg.units} units of {leg.symbol} "
        f"{leg.exchange} for {sweep.strategy.__name__}, OpenAlgo's books show none and no "
        f"trade explains it; its stop order {stop.order_id} (SL-M SELL {leg.units}) still "
        "works at the broker: cancel it in OpenAlgo, since a trigger would sell "
        f"{leg.units} units the books do not show held. The restart cannot tell a position "
        "book that lags from a position closed outside the session, so it resumes none of "
        "the session's strategies: check the position, order and trade books in OpenAlgo "
        "and start again once they show the position. If it was closed outside the "
        "session, close the session's other positions too and start under another account "
        "name (account=), since today's journal keeps the position"
    )
    assert sent_since(sweep, restart_ns) == []


@MODES
@BOOKS
@LEGS
def test_a_stop_gtt_placed_at_the_crash_with_its_answer_lost_is_followed_and_not_placed_again(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    # The process ends right after the stop GTT's place reached the broker, its answer
    # lost; the leg is then sold by hand. The restart holds a new place of the stop (the
    # books show the leg flat) but binds the GTT the broker holds, so the session follows
    # it and names it, and nothing is placed.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "after placegttorder"
    )
    try:
        restart_ns = sweep.world.fake.clock.now() + RESTART_AFTER_S * NS
        caplog.clear()

        outcome = continue_sold_by_hand(sweep)

        assert not isinstance(outcome, Exception)
        assert sent_since(sweep, restart_ns) == []
        assert [units for units, _ in resting(sweep)] == [leg.units]
        assert "reconciliation" in locks(outcome, sweep.strategy.__name__)
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


@MODES
@BOOKS
def test_a_stop_gtt_whose_place_never_reached_the_broker_is_not_placed_after_a_sale_by_hand(
    make_fake_openalgo, tmp_path, caplog, analyzer, history
):
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", CNC, analyzer, history, "before placegttorder"
    )
    try:
        restart_ns = sweep.world.fake.clock.now() + RESTART_AFTER_S * NS
        caplog.clear()

        outcome = continue_sold_by_hand(sweep)

        assert not isinstance(outcome, Exception)
        assert sent_since(sweep, restart_ns) == []
        assert resting(sweep) == []
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


#: The crash points around the fire of a strategy's GTT entry (the sweep's gtt_entry
#: scenario, sweep points 10, 13 and 16 on the CNC leg): (the event the process ends at,
#: the event it first follows), by what the crash leaves.
ENTRY_FIRE_CRASHES = {
    "before the fire": ("write put_rms_state", "write set_gtt_state"),
    "before its child is bound": ("write bind_gtt_child", None),
    "after its child filled, before the save": ("write put_rms_state", "write record_update"),
}


@MODES
@BOOKS
@LEGS
@pytest.mark.parametrize("crash", list(ENTRY_FIRE_CRASHES))
def test_a_gtt_entry_filled_while_no_session_ran_and_sold_by_hand_gets_no_stop_gtt(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg, crash
):
    # The strategy's GTT entry fires and its child fills while the process is down (or
    # after the crash's last save), and the units are sold by hand before the same day's
    # restart. The account holds none of them: the restart places no stop GTT for the
    # entry's units, and the strategy's entries are locked with an alert naming it.
    event, after = ENTRY_FIRE_CRASHES[crash]
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "gtt_entry", leg, analyzer, history, event, after=after
    )
    try:
        restart_ns = sweep.world.fake.clock.now() + RESTART_AFTER_S * NS
        caplog.clear()

        outcome = continue_sold_by_hand(sweep)

        assert not isinstance(outcome, Exception)
        assert sent_since(sweep, restart_ns) == []
        assert resting(sweep) == []
        assert "reconciliation" in locks(outcome, sweep.strategy.__name__)
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


@BOOKS
def test_a_sale_by_hand_is_never_taken_as_a_gone_gtts_child_in_the_sandbox(
    make_fake_openalgo, tmp_path, caplog, history
):
    # The sweep's target scenario on the CNC leg in the sandbox: the target asks for its
    # stop GTT's cancel before its exit, the process ends right after the cancel reached
    # the broker (its answer lost), and the leg is sold by hand. A book of active GTTs no
    # longer lists the GTT, so the restart looks for its child in the order book: the
    # sandbox's names each order's strategy, and the sale by hand is never taken as the
    # child (the review of unit N5d, round 2: the full sweep's finding). A broker's book
    # names none, and there the sale by hand of the GTT's units cannot be told from it.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "target", CNC, True, history, "after cancelgttorder"
    )
    try:
        caplog.clear()

        outcome = continue_sold_by_hand(sweep)

        fake = sweep.world.fake
        sales = {order.order_id for order in fake.orders(fake.mode) if order.strategy == "manual"}
        assert not isinstance(outcome, Exception)
        assert sales
        assert [fill for fill in outcome.fills if fill.order_id in sales] == []
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()
