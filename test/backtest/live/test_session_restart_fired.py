"""A stop GTT that fires while the session is down, found by a same-day restart, on the fake
OpenAlgo (20-positional-live 3.2, 3.3 and 7.3; the lead's ruling N5d-6), in sandbox and broker
modes and on both GTT book shapes: the restart explains the leg's fall by the GTT, records the
exit at the child's fill (or at the GTT's limit flagged `price_unverified` when no child and no
fill is seen) and goes on; a fall nothing explains locks that strategy's entries and exits
nothing, and the session runs.

The market is `positional_samples`': on Monday 2026-11-16 SBIN trades every 10 s at 500.00
until 15:32 IST unless a test moves it. `CncKept` buys 10 SBIN CNC at its first decision
(14:42:01, filled at 500.00) with a stop GTT 3 points below: sell 10 at 497.00 or below, the
child a LIMIT at 492.00. The session ends at 14:46 (Ctrl+C, which keeps a CNC leg with its
GTT, or the process ends), and is down until a restart the same day at 14:46:30, which is
stopped at 14:50.

Expected values come from the fake's books and the scenario, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from crash_samples import SENDS
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, GTT_LIMIT, GTT_TRIGGER, MODES, calls, gtt_world, gtts
from restart_samples import Crash, StopWhenFlat, crash_at, crashing, restart, run_to_crash
from session_samples import NS, alerts, ist
from stops_samples import STOP_POINTS, at_price
from test_session_positional_restart import CncKept

import openalgo.backtest as bt
from openalgo.backtest._live import orders as orders_module
from openalgo.backtest._live._result_build import session_result
from openalgo.backtest._live._types import LOGGER_NAME
from openalgo.backtest.errors import LiveError

#: When the first session ends, when the restart starts, and when it is stopped.
DOWN_AT, RESTART_AT, STOP_AT = ist(14, 46), ist(14, 46, 30), ist(14, 50)
#: The trade, during the downtime, that fires the stop GTT (below its 497.00 trigger, above
#: its child's 492.00 limit, so the child sells at it).
FIRE_PRICE = 496.0
#: A trade below the child's limit: the GTT fires and its child does not fill.
GAP_PRICE = 491.0
#: Where SBIN trades from 14:47:00, after a gap: the child's 492.00 limit is reached.
BACK_PRICE = 493.0
ENDINGS = pytest.mark.parametrize("ending", ["ctrl_c", "crash"])


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


class CncKeptTrail(CncKept):
    """CncKept whose stop trails 3 points below the best price since the entry."""

    rules = {"stop": bt.points(STOP_POINTS), "trail": bt.trail_points(STOP_POINTS)}


def down_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history, ending="crash"):
    """A world whose Monday session of `CncKept` ended at `DOWN_AT` (a Ctrl+C that keeps
    the leg, or a crash), the clock left there."""
    world = gtt_world(
        make_fake_openalgo,
        monkeypatch,
        tmp_path,
        analyzer=analyzer,
        history=history,
        trades_until=(15, 32),
    )
    world.trace.waive("protected", "the first session ended: its windows end with it")
    world.trace.waive("books agree", "the first session ended before the GTT fired")
    shaped(world, history)
    end_at(world, monkeypatch, CncKept, ending)
    return world


def shaped(world, history):
    """Without history, the sandbox's GTT book lists active GTTs only too, as one OpenAlgo
    server's sandbox was seen to on 2026-11-27 (positional_samples.BOOKS makes only the
    broker's book so)."""
    if not history:
        world.fake.sandbox_gtt_book_active_only()


def end_at(world, monkeypatch, strategy, ending, at_ns=DOWN_AT):
    """Run `strategy` until it ends at `at_ns`: a Ctrl+C or a crash."""
    if ending == "ctrl_c":
        world.stop_at(at_ns)
        world.run(strategy)
    else:
        crashing(monkeypatch)
        crash_at(world, at_ns)
        run_to_crash(world, strategy)


def trade_at(world, at_ns, price):
    """SBIN trades 10 units at `price` at `at_ns`, while no session runs."""
    world.script.sleep((at_ns - world.fake.clock.now()) / NS)
    world.fake.trade("SBIN", "NSE", price, volume=10.0)


def restarted(world, strategy=CncKept):
    """The same day's restart, at `RESTART_AT`, stopped at `STOP_AT`."""
    world.script.sleep((RESTART_AT - world.fake.clock.now()) / NS)
    return restart(world, strategy, stop_ns=STOP_AT)


def sent_since_restart(world):
    return [(c.what, c.detail["request"]) for c in calls(world, *SENDS) if c.ts_ns >= RESTART_AT]


def child_of_the_gtt(world):
    (child,) = [o for o in world.fake.orders() if o.price_type == "LIMIT" and o.action == "SELL"]
    return child


def sold(outcome):
    return [(f.action, f.units, f.price, f.flags) for f in outcome.fills if f.action == "SELL"]


def locks_of(outcome):
    return {lock.reason for lock in outcome.locks} - {"starting", "operator_stop"}


@MODES
@BOOKS
@ENDINGS
def test_a_stop_gtt_fired_with_its_child_filled_during_the_downtime_closes_the_leg_at_its_fill(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history, ending
):
    world = down_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history, ending)
    trade_at(world, ist(14, 46, 10), FIRE_PRICE)
    child = child_of_the_gtt(world)
    assert (child.status, world.fake.position("SBIN", "NSE")) == ("complete", 0)

    outcome = restarted(world)

    assert outcome.stopped_by == "ctrl_c"
    assert sold(outcome) == [("SELL", 10, FIRE_PRICE, ())]
    assert outcome.open_positions == ()
    assert locks_of(outcome) == set()
    assert sent_since_restart(world) == []
    (trade,) = session_result(outcome).results["CncKept"].trades.itertuples()
    assert (trade.exit_reason, trade.exit_price_rupees) == ("leg_sl", FIRE_PRICE)
    assert any(f"order {child.order_id}" in a for a in alerts(caplog, "exit"))
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_stop_gtt_fired_with_its_child_still_open_resumes_and_follows_the_child_to_its_fill(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # A gap to 491.00 fires the GTT; its child's 492.00 limit is not reached, so it works
    # when the session restarts, holding 10. SBIN trades at 493.00 from 14:47: the child
    # (a resting LIMIT, which the fake fills at its limit) sells at 492.00, and nothing
    # else is sent.
    world = down_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    at_price(world, ist(14, 46, 10), GAP_PRICE)
    at_price(world, ist(14, 47), BACK_PRICE)
    trade_at(world, ist(14, 46, 10), GAP_PRICE)
    child = child_of_the_gtt(world)
    assert (child.status, world.fake.position("SBIN", "NSE")) == ("open", 10)

    outcome = restarted(world)

    assert sold(outcome) == [("SELL", 10, GTT_LIMIT, ())]
    assert child_of_the_gtt(world).status == "complete"
    assert outcome.open_positions == ()
    assert locks_of(outcome) == set()
    assert sent_since_restart(world) == []
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_stop_gtt_fired_with_no_child_found_is_recorded_at_its_limit_from_the_saves_reference(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # The child filled at 496.00, and neither the order book nor the trade book shows it to
    # the restart: the leg fell by exactly the GTT's 10 units from the save's settled read
    # (10 units, the GTT resting then), so the exit is recorded at the child's 492.00 limit,
    # flagged price_unverified, with a WARN alert; nothing is sent. A sandbox book that
    # keeps history names the child (20-positional-live 3.2 rule 1): its fill is the exit.
    world = down_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    trade_at(world, ist(14, 46, 10), FIRE_PRICE)
    child = child_of_the_gtt(world)
    world.fake.hide_order(child.order_id, reads=500)
    world.fake.hide_trades(child.order_id, reads=500)
    named = analyzer and history

    outcome = restarted(world)

    if named:
        assert sold(outcome) == [("SELL", 10, FIRE_PRICE, ())]
    else:
        assert sold(outcome) == [("SELL", 10, GTT_LIMIT, ("price_unverified",))]
        (warned,) = alerts(caplog, "warn")
        assert (
            f"recorded sold at the child's limit, {GTT_LIMIT:.2f}, flagged price_unverified"
            in warned
        )
    assert outcome.open_positions == ()
    assert locks_of(outcome) == set()
    assert sent_since_restart(world) == []
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_fall_no_fired_gtt_explains_locks_the_strategys_entries_and_exits_nothing(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # The 10 units are sold by hand while the session is down, the sale not in the trade
    # book the restart reads; the stop GTT rests. The restart does not refuse the session:
    # the strategy's entries are locked as a reconciliation mismatch, an alert names the
    # figures, nothing is sent, and its stop GTT is left as it rests.
    world = down_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    world.trace.waive("books agree", "a sale by hand while the session was down")
    world.script.sleep((ist(14, 46, 10) - world.fake.clock.now()) / NS)
    world.fake.client().placeorder(
        strategy="manual",
        symbol="SBIN",
        action="SELL",
        exchange="NSE",
        price_type="MARKET",
        product="CNC",
        quantity=10,
    )
    world.fake.hide_trades(world.fake.orders()[-1].order_id, reads=500)
    assert world.fake.position("SBIN", "NSE") == 0

    outcome = restarted(world)

    assert outcome.stopped_by == "ctrl_c"
    assert "reconciliation" in locks_of(outcome)
    assert sent_since_restart(world) == []
    assert gtts(world) == [("active", 10, GTT_TRIGGER, "SELL")]
    assert world.fake.position("SBIN", "NSE") == 0
    assert any("CncKept" in a for a in alerts(caplog, "reconcile_mismatch"))


@MODES
def test_an_mis_leg_gone_with_nothing_to_explain_it_still_refuses_the_start_and_says_what_to_do(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    # An MIS leg is not continued so (16-session-design 5.5): its stop is an SL-M order at
    # the broker, and the restart cannot tell a position book that lags from a close
    # outside the session. The refusal stays, and says what to do, naming the stop that
    # still works for units the account no longer holds.
    world = gtt_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer=analyzer)
    world.trace.waive("protected", "the first session ended: its windows end with it")
    world.trace.waive("books agree", "a sale by hand while the session was down")
    world.trace.waive("no orphan", "a refused start sends nothing: the stop works on")
    world.trace.waive("exits within the position", "a refused start sends nothing")
    end_at(world, monkeypatch, StopWhenFlat, "crash")
    world.script.sleep((ist(14, 46, 10) - world.fake.clock.now()) / NS)
    world.fake.client().placeorder(
        strategy="manual",
        symbol="SBIN",
        action="SELL",
        exchange="NSE",
        price_type="MARKET",
        product="MIS",
        quantity=10,
    )
    world.fake.hide_trades(world.fake.orders()[-1].order_id, reads=500)
    world.script.sleep((RESTART_AT - world.fake.clock.now()) / NS)

    with pytest.raises(LiveError) as refused:
        restart(world, StopWhenFlat)

    (stop,) = [o for o in world.fake.orders() if o.status == "trigger pending"]
    assert (stop.price_type, stop.action, stop.quantity) == ("SL-M", "SELL", 10)
    assert str(refused.value) == (
        "the start cannot resume: the journal holds 10 units of SBIN NSE for StopWhenFlat, "
        f"OpenAlgo's books show none and no trade explains it; its stop order {stop.order_id} "
        "(SL-M SELL 10) still works at the broker: cancel it in OpenAlgo, since a trigger "
        "would sell 10 units the books do not show held. The restart cannot tell a "
        "position book that lags from a position closed outside the session, so it resumes "
        "none of the session's strategies: check the position, order and trade books in "
        "OpenAlgo and start again once they show the position. If it was closed outside the "
        "session, close the session's other positions too and start under another account "
        "name (account=), since today's journal keeps the position"
    )
    assert sent_since_restart(world) == []


@MODES
@BOOKS
def test_a_target_exit_sent_just_before_the_crash_that_filled_meanwhile_resumes_flat(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # FlatTarget-like: a target 2 points above (502.00). SBIN trades at 503.00 from 14:45:00:
    # the stop GTT is cancelled, then the exit is sent; the process ends right after its
    # placeorder, before the session hears its fill, which the restart finds in the books.
    world = gtt_world(
        make_fake_openalgo,
        monkeypatch,
        tmp_path,
        analyzer=analyzer,
        history=history,
        trades_until=(15, 32),
    )
    world.trace.waive("protected", "the first session ended: its windows end with it")
    world.trace.waive("books agree", "the first session ended before its exit filled")
    shaped(world, history)
    at_price(world, ist(14, 45), 503.0)
    crashing(monkeypatch)
    end_after_the_exit_is_sent(world, monkeypatch)
    run_to_crash(world, KeptTarget)
    (exit_order,) = [o for o in world.fake.orders() if o.action == "SELL"]
    assert (exit_order.price_type, exit_order.status) == ("MARKET", "complete")

    outcome = restarted(world, KeptTarget)

    assert outcome.stopped_by == "ctrl_c"
    assert outcome.open_positions == ()
    assert locks_of(outcome) == set()
    assert sent_since_restart(world) == []
    assert gtts(world) == [("cancelled", 10, GTT_TRIGGER, "SELL")]
    assert not alerts(caplog, "error")


class KeptTarget(CncKept):
    """CncKept with a target 2 points above (502.00), held by the session on ticks."""

    rules = {"stop": bt.points(STOP_POINTS), "target": bt.points(2)}


def end_after_the_exit_is_sent(world, monkeypatch):
    """The process ends right after the session's exit (a MARKET SELL) is placed."""
    send = orders_module.OrderPath.send

    def send_then_end(path, intent):
        outcome = send(path, intent)
        if intent.action == "SELL" and intent.price_type == "MARKET":
            raise Crash("the process ends after the exit's place")
        return outcome

    monkeypatch.setattr(orders_module.OrderPath, "send", send_then_end)


@MODES
@BOOKS
@ENDINGS
def test_a_trailed_stop_gtt_that_fired_during_the_downtime_closes_the_leg_at_its_childs_fill(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history, ending
):
    # The lead's sandbox case (TrailTcs): SBIN rises to 504.00 from 14:43, so the stop GTT
    # trails to 501.00 (3 below the best price), child limit 496.00. The session is down at
    # 14:46; at 14:46:10 SBIN trades at 500.00, through the trailed trigger: the GTT fires and
    # its child sells at 500.00. The restart closes the leg there and goes on.
    world = gtt_world(
        make_fake_openalgo,
        monkeypatch,
        tmp_path,
        analyzer=analyzer,
        history=history,
        trades_until=(15, 32),
    )
    world.trace.waive("protected", "the first session ended: its windows end with it")
    world.trace.waive("books agree", "the first session ended before the GTT fired")
    shaped(world, history)
    at_price(world, ist(14, 43), 504.0)
    end_at(world, monkeypatch, CncKeptTrail, ending)
    ((status, units, trigger, _),) = gtts(world)
    assert (status, units, trigger) == ("active", 10, 501.0)
    at_price(world, ist(14, 46, 10), 500.0)
    trade_at(world, ist(14, 46, 10), 500.0)
    assert world.fake.position("SBIN", "NSE") == 0

    outcome = restarted(world, CncKeptTrail)

    assert sold(outcome) == [("SELL", 10, 500.0, ())]
    assert outcome.open_positions == ()
    assert locks_of(outcome) == set()
    assert sent_since_restart(world) == []
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_later_restart_of_the_day_after_a_fire_was_settled_resumes_unlocked_and_sends_nothing(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # The lead's second sandbox case (ChurnReliance): a Ctrl+C keeps the leg, its stop GTT
    # fires during the downtime and its child sells at 496.00. The first restart settles the
    # fire once (the exit at the child's fill, the GTT ended, the child bound); a second
    # restart of the day, at 14:51, finds the strategy flat with nothing to take back: it
    # resumes unlocked, takes no fill a second time and sends nothing (never the fired GTT's
    # cancel, never a cancel of the completed child).
    world = down_world(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history, "ctrl_c")
    trade_at(world, ist(14, 46, 10), FIRE_PRICE)
    child = child_of_the_gtt(world)
    first = restarted(world)
    assert sold(first) == [("SELL", 10, FIRE_PRICE, ())]
    caplog.clear()
    world.script.sleep((ist(14, 51) - world.fake.clock.now()) / NS)

    second = restart(world, CncKept, stop_ns=ist(14, 53))

    assert second.stopped_by == "ctrl_c"
    assert sold(second) == []
    assert second.open_positions == ()
    assert locks_of(second) == set()
    assert [c for c in calls(world, *SENDS) if c.ts_ns >= ist(14, 51)] == []
    assert [
        c
        for c in calls(world, "cancelorder")
        if c.detail["request"].get("orderid") == child.order_id
    ] == []
    assert not alerts(caplog, "error") and not alerts(caplog, "reconcile_mismatch")


@BOOKS
def test_a_stop_gtt_fired_with_its_child_partly_filled_during_the_downtime_resumes_the_rest(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, history
):
    # Broker mode only: the sandbox fills whole orders. A gap to 491.00 fires the GTT and its
    # child (a SELL LIMIT at 492.00) fills 4 of its 10 units during the downtime, so the
    # restart finds 6 held: a partial fall toward the GTT's move (the lead's ruling N5d-6).
    # It resumes the leg, binds the child with its 4 units, and the child sells the other 6
    # at 492.00 once SBIN trades at 493.00 from 14:47; nothing else is sent.
    world = down_world(make_fake_openalgo, monkeypatch, tmp_path, False, history)
    world.trace.waive("isolation", "the fired GTT's child filled part with no session running")
    world.trace.waive("the sum rule", "the child's first 4 units filled while no session ran")
    at_price(world, ist(14, 46, 10), GAP_PRICE)
    at_price(world, ist(14, 47), BACK_PRICE)
    trade_at(world, ist(14, 46, 10), GAP_PRICE)
    child = child_of_the_gtt(world)
    world.fake.fill(child.order_id, 4, price=GTT_LIMIT)
    assert world.fake.position("SBIN", "NSE") == 6

    outcome = restarted(world)

    assert sorted(sold(outcome)) == [("SELL", 4, GTT_LIMIT, ()), ("SELL", 6, GTT_LIMIT, ())]
    assert child_of_the_gtt(world).status == "complete"
    assert outcome.open_positions == ()
    assert locks_of(outcome) == set()
    assert sent_since_restart(world) == []
    assert not alerts(caplog, "error")
