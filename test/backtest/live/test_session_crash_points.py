"""Crash points the sweep (`test_session_crash_sweep`, the lead's ruling N5d-5) found a
continuation to break, each with its own test on the fake OpenAlgo, in sandbox and broker
modes and on both GTT book shapes.

The market is `positional_samples`': on Monday 2026-11-16 SBIN trades every 10 s at 500.00
until 15:32 IST. `CncKept` buys 10 SBIN CNC at its first decision (14:42:01, filled at once
at 500.00), its entry kept in `self.state`, with a stop GTT 3 points below (497.00, the
child's limit 492.00). The process ends at the crash point; the restart comes 30 s later,
and a start on the next trading day (Tuesday) at 14:40:05 IST after the market ran to
Monday's end with no session. The crash between an entry's fill and its stop GTT's place
is the sandbox's of the lead's ruling N5d-9.

Expected values come from the fake's books and the scenario, never from the session's code.
"""

from __future__ import annotations

import json
import logging

import pytest
from carry_samples import DAY1, DAY2, on, to_day
from crash_sweep import CNC, NRML, alerted, check, continue_next_day, continue_same_day, crashed_at
from fake_openalgo import rest as rest_module
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, GTT_TRIGGER, MODES, calls, gtt_world, gtts, mode_of
from restart_samples import Crash, crash_at, crashing, restart, run_to_crash
from session_samples import NS, StopFlag, alerts, ist
from stops_samples import at_price
from test_session_positional_restart import CncKept

import openalgo.backtest as bt
from openalgo.backtest._live._gtt_follow_intake import FollowerIntake
from openalgo.backtest._live._locked_entries import LockedEntries
from openalgo.backtest._live._types import LOGGER_NAME
from openalgo.backtest._live.journal import Journal
from openalgo.backtest.errors import PreflightError


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


class GttEntry(bt.Strategy):
    """Rests a GTT buy of 10 SBIN CNC at 499.00 once (kept in `self.state`), with a stop 3
    points below the fill."""

    symbol, exchange, interval, product = "SBIN", "NSE", "1m", "CNC"

    def on_bar(self, bar):
        if not self.state.get("rested"):
            self.state["rested"] = True
            self.buy(qty=10, price=499.0, validity="gtt", stop=bt.points(3))


def world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history):
    world = gtt_world(
        make_fake_openalgo,
        monkeypatch,
        tmp_path,
        analyzer=analyzer,
        history=history,
        trades_until=(15, 32),
    )
    world.trace.waive("protected", "the process ends at a crash point")
    world.trace.waive("books agree", "the process ends at a crash point")
    if not history:
        world.fake.sandbox_gtt_book_active_only()
    return world


def end_before(monkeypatch, endpoint, action):
    """The process ends once, as the first `endpoint` call of `action` ("BUY", "SELL") is
    about to reach the fake: nothing of it is done."""
    answer = rest_module.RestHandler._answer
    ended = []

    def answered(handler, request):
        path = request.url.path.removeprefix(rest_module.API_PREFIX)
        if not ended and path == endpoint and json.loads(request.content).get("action") == action:
            ended.append(path)
            raise Crash(f"the process ends before {endpoint}")
        return answer(handler, request)

    monkeypatch.setattr(rest_module.RestHandler, "_answer", answered)


def end_after(monkeypatch, endpoint, action):
    """The process ends once, right after the fake acted on the first `endpoint` call of
    `action` ("BUY", "SELL"), its answer lost."""
    answer = rest_module.RestHandler._answer
    ended = []

    def answered(handler, request):
        response = answer(handler, request)
        path = request.url.path.removeprefix(rest_module.API_PREFIX)
        if not ended and path == endpoint and json.loads(request.content).get("action") == action:
            ended.append(path)
            raise Crash(f"the process ends after {endpoint}")
        return response

    monkeypatch.setattr(rest_module.RestHandler, "_answer", answered)


@MODES
@BOOKS
def test_a_crash_after_the_entrys_place_reached_the_broker_restarts_with_one_stop_gtt(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # The entry's place reached the broker and filled; its answer was lost with the
    # process. The restart binds the entry from the order book and takes its fill, and the
    # stop GTT the kernel makes for it is placed once (the restart took it for a GTT of
    # the save, and the loop sent the kernel's command too: "placed twice").
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    crashing(monkeypatch)
    end_after(monkeypatch, "placeorder", "BUY")
    run_to_crash(world, CncKept)
    assert world.fake.position("SBIN", "NSE") == 10
    assert calls(world, "placegttorder") == []
    world.script.sleep(30)

    outcome = restart(world, CncKept, stop_ns=ist(14, 46))

    assert outcome.stopped_by == "ctrl_c"
    assert len(calls(world, "placegttorder")) == 1
    assert gtts(world) == [("active", 10, GTT_TRIGGER, "SELL")]
    (position,) = outcome.open_positions
    assert (position.units, position.stop_confirmed) == (10, True)
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_crash_after_the_entrys_place_reached_the_broker_refuses_the_next_day_sending_nothing(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer, history
):
    # The same crash, with no restart on Monday: Tuesday's start finds 10 SBIN held, which
    # neither Monday's last save nor the journal's updates hold (the entry's answer was
    # lost) and which the trade book of the day cannot tie to the entry. It is refused as
    # unit N5c decided for an opening order that worked at a crash (the lead's ruling D5),
    # naming what to do and that the units have no stop at the broker; no stop GTT is
    # placed for units that may be the user's own.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    crashing(monkeypatch)
    end_after(monkeypatch, "placeorder", "BUY")
    run_to_crash(world, CncKept)
    world.script.sleep((on(DAY1, 15, 32) - world.fake.clock.now()) / NS)
    world.day, world.stop, world.feed = DAY1, StopFlag(), None
    to_day(world, DAY2)
    world.stop_at(on(DAY2, 14, 46))

    with pytest.raises(PreflightError) as refused:
        world.run(CncKept)

    (failure,) = refused.value.failures
    assert failure.startswith("CncKept: its entry order 20261116-")
    assert (
        "-1-CncKept-o1 (BUY 10 SBIN) still worked when its session of 2026-11-16 stopped "
        "without its day-close record, and the books show 10 units where its last save and "
        "the journal's updates hold 0: the start cannot tell what that order filled after the "
        "stop from units of your own; 10 SBIN NSE held with no stop at the broker: place a "
        "stop or close them: check the position and its GTTs in OpenAlgo"
    ) in failure
    assert [
        c for c in calls(world, "placeorder", "placegttorder") if c.ts_ns >= on(DAY2, 9, 0)
    ] == []
    assert gtts(world) == []
    assert world.fake.holding("SBIN", "NSE") == 10


@MODES
@BOOKS
def test_a_stop_gtt_whose_place_was_under_way_at_the_last_save_and_fired_after_the_crash(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # The last save (14:42:01, as the stop GTT's place was handed over) holds the GTT
    # requested and bound to no journal GTT; the place reached the broker and was
    # confirmed; the process ends at 14:42:30, before the next save. SBIN trades at 496.00
    # at 14:42:40: the GTT fires and its child sells there. The restart finds the GTT by
    # the journal's GTT of its kernel id, explains the fall by it, and records the exit at
    # the child's fill; the child's trade is never adopted as another order's.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    crashing(monkeypatch)
    crash_at(world, ist(14, 42, 30))
    run_to_crash(world, CncKept)
    assert gtts(world) == [("active", 10, GTT_TRIGGER, "SELL")]
    world.script.sleep((ist(14, 42, 40) - world.fake.clock.now()) / NS)
    world.fake.trade("SBIN", "NSE", 496.0, volume=10.0)
    assert world.fake.position("SBIN", "NSE") == 0
    world.script.sleep(20)

    outcome = restart(world, CncKept, stop_ns=ist(14, 46))

    sold = [(f.units, f.price, f.purpose) for f in outcome.fills if f.action == "SELL"]
    assert [(units, price) for units, price, _ in sold] == [(10, 496.0)]
    assert "external" not in {purpose for _, _, purpose in sold}
    assert outcome.open_positions == ()
    assert {lock.reason for lock in outcome.locks} <= {"starting", "operator_stop"}
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_stop_gtt_whose_child_was_bound_after_the_last_save_closes_the_leg_at_the_childs_fill(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # SBIN trades at 496.00 from 14:43: the stop GTT fires at 14:43:05 and its child sells
    # 10 there. The follower finds the child, the loop takes the fire, and the process ends
    # right after the order worker binds the child in the journal (the GTT fired there):
    # the last save (14:43:01) holds the GTT resting. The restart counts the child's sale
    # in the leg's journal position, takes the GTT back as fired and follows the child,
    # whose fill closes the leg at 496.00; its trade is never adopted as another order's.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    crashing(monkeypatch)
    bind = FollowerIntake.bind_child

    def bind_then_end(follower, *args, **kwargs):
        bind(follower, *args, **kwargs)
        raise Crash("the process ends after the child's bind")

    monkeypatch.setattr(FollowerIntake, "bind_child", bind_then_end)
    at_price(world, ist(14, 43), 496.0)
    run_to_crash(world, CncKept)
    monkeypatch.setattr(FollowerIntake, "bind_child", bind)
    assert world.fake.position("SBIN", "NSE") == 0
    world.script.sleep(30)

    outcome = restart(world, CncKept, stop_ns=ist(14, 47))

    sold = [(f.units, f.price, f.purpose) for f in outcome.fills if f.action == "SELL"]
    assert sold == [(10, 496.0, "exit")]
    assert outcome.open_positions == ()
    assert {lock.reason for lock in outcome.locks} <= {"starting", "operator_stop"}
    assert calls(world, "placegttorder")[1:] == []
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_resting_gtt_entry_is_taken_back_by_a_restart_and_fills_with_its_stop_gtt(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # GttEntry rests a GTT buy of 10 SBIN at 499.00 at 14:42:01; the process ends at
    # 14:42:30. The restart takes the resting GTT entry back (it never sent anything for
    # it as an order: the restart refused its strategy's order resting as a GTT). SBIN
    # trades at 498.50 from 14:44: the GTT fires, its child buys 10, and the stop GTT of
    # the position is placed once.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    crashing(monkeypatch)
    crash_at(world, ist(14, 42, 30))
    run_to_crash(world, GttEntry)
    assert gtts(world) == [("active", 10, 499.0, "BUY")]
    at_price(world, ist(14, 44), 498.5)
    world.script.sleep(20)

    outcome = restart(world, GttEntry, stop_ns=ist(14, 47))

    assert outcome.stopped_by == "ctrl_c"
    assert world.fake.position("SBIN", "NSE") == 10
    assert [(g[0], g[1], g[3]) for g in gtts(world)] == [
        ("triggered", 10, "BUY"),
        ("active", 10, "SELL"),
    ]
    assert len(calls(world, "placegttorder")) == 2
    (position,) = outcome.open_positions
    assert (position.units, position.stop_confirmed) == (10, True)
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_gtt_entry_whose_place_answer_was_lost_is_settled_and_its_fill_followed(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # GttEntry's GTT buy reaches the broker at 14:42:01 and its answer is lost with the
    # process. The restart settles the place by the GTT book (one of its shape rests: it
    # is bound) and follows it: SBIN trades at 498.50 from 14:43, the GTT fires, its child
    # buys 10, and the engine holds them with their stop GTT placed once.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    crashing(monkeypatch)
    end_after(monkeypatch, "placegttorder", "BUY")
    run_to_crash(world, GttEntry)
    assert gtts(world) == [("active", 10, 499.0, "BUY")]
    at_price(world, ist(14, 43), 498.5)
    world.script.sleep(30)

    outcome = restart(world, GttEntry, stop_ns=ist(14, 47))

    assert world.fake.position("SBIN", "NSE") == 10
    (position,) = outcome.open_positions
    assert (position.units, position.stop_confirmed) == (10, True)
    assert [(g[0], g[3]) for g in gtts(world)] == [("triggered", "BUY"), ("active", "SELL")]
    assert not alerts(caplog, "error")


@MODES
@BOOKS
def test_a_gtt_entrys_child_bound_with_no_word_of_its_fill_at_a_crash_refuses_the_next_day(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer, history
):
    # GttEntry's GTT buy fires at 14:43:05 (SBIN at 498.50) and its child buys 10; the
    # process ends as the child's first word is journaled, after its bind. On Tuesday the
    # account holds 10 SBIN, which the trade book of the day cannot tie to the child: the
    # start is refused as for an opening order still working at the stop (unit N5c), not
    # started flat with the strategy's 10 units taken for units of the user's own and no
    # stop at the broker.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    crashing(monkeypatch)
    record = Journal.record_update

    def end_at_the_childs_word(journal, update):
        if update.action == "BUY" and update.filled_quantity:
            raise Crash("the process ends at the child's first word")
        record(journal, update)

    monkeypatch.setattr(Journal, "record_update", end_at_the_childs_word)
    at_price(world, ist(14, 43), 498.5)
    run_to_crash(world, GttEntry)
    monkeypatch.setattr(Journal, "record_update", record)
    (child,) = [o for o in world.fake.orders() if o.action == "BUY"]
    assert (child.price_type, child.status) == ("LIMIT", "complete")
    world.script.sleep((on(DAY1, 15, 32) - world.fake.clock.now()) / NS)
    world.day, world.stop, world.feed = DAY1, StopFlag(), None
    to_day(world, DAY2)

    with pytest.raises(PreflightError) as refused:
        world.run(GttEntry)

    (failure,) = refused.value.failures
    assert f"child order {child.order_id} (BUY 10 SBIN) still worked when its session of " in (
        failure
    )
    assert "the start cannot tell what that order filled after the stop" in failure
    assert world.fake.holding("SBIN", "NSE") == 10


@MODES
@BOOKS
@pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
@pytest.mark.parametrize("event", ["after placegttorder", "write bind_gtt"])
def test_a_gtt_entry_placed_at_a_crash_and_filled_after_it_refuses_the_next_day(
    make_fake_openalgo, tmp_path, analyzer, history, leg, event
):
    # The sweep's gtt_entry scenario: the strategy's GTT buy (1 point below the price)
    # reaches the broker and the process ends with its answer lost, or before the journal
    # binds it. The price falls 1.5 points at 14:43:00, the GTT fires and its child buys the
    # leg's units while no session runs. On Tuesday the account holds them, which neither
    # Monday's last save nor the journal's updates hold, and with no stop at the broker:
    # the start is refused as for an entry order that worked at a crash (the lead's ruling
    # D5), naming the GTT order, the units held and that they have no stop; nothing is
    # sent. (Before, an NRML leg's units were refused as units the journal knows nothing
    # of, and a CNC leg's taken as the user's own and left with no stop.)
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "gtt_entry", leg, analyzer, history, event
    )
    try:
        refused = continue_next_day(sweep)

        assert isinstance(refused, PreflightError)
        (failure,) = refused.failures
        assert failure.startswith(
            f"{sweep.strategy.__name__}: its GTT order g1 (BUY {leg.units} {leg.symbol}, its "
            "place not answered) still worked when its session of 2026-11-16 stopped without "
            f"its day-close record, and the books show {leg.units} units where its last save "
            "and the journal's updates hold 0: the start cannot tell what that order filled "
            f"after the stop from units of your own; {leg.units} {leg.symbol} {leg.exchange} "
            "held with no stop at the broker: place a stop or close them: check the position "
            "and its GTTs in OpenAlgo"
        )
        sent = calls(sweep.world, "placeorder", "placegttorder")
        assert [c for c in sent if c.ts_ns >= on(DAY2, 9, 0)] == []
    finally:
        patch.undo()


@MODES
@BOOKS
def test_a_stop_gtt_place_its_copy_binds_after_the_books_agree_is_not_settled_twice(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # The stop GTT's place reaches the broker at 14:42:01 and its answer is lost with the
    # process, while the position book lags the entry's fill. The restart finds the leg
    # flat in it: the leg is guarded, the place of the stop GTT held, and a copy that places
    # nothing looks for the GTT the broker holds, which the GTT book leaves out of its next
    # 40 reads. The position book catches up 20 s after the restart and the books agree,
    # so the held place goes to the order worker, where it waits behind the copy; the copy
    # then binds the GTT. The held place finds it bound and settles nothing more: no second
    # place, and no lock or alert of a GTT whose fate is unknown (the review of unit N5d,
    # round 2, finding 4). A settle of a place under way at the crash is no stop sent now,
    # so the deadline of a stop never confirmed does not run for it (the review of unit
    # N5d, round 3): the GTT it binds stays and protects the leg, which is not exited.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    world.trace.waive("books agree", "the position book lags the entry's fill")
    crashing(monkeypatch)
    world.fake.lag_positionbook()
    end_after(monkeypatch, "placegttorder", "SELL")
    run_to_crash(world, CncKept)
    (trigger_id,) = [g.trigger_id for g in world.fake.gtts(mode_of(world))]
    world.script.sleep(30)
    world.fake.hide_gtt(trigger_id, reads=40)
    world.script.at(world.fake.clock.now() + 20 * NS, world.fake.catch_up_positionbook)
    caplog.clear()

    outcome = restart(world, CncKept, stop_ns=ist(14, 47))

    assert len(calls(world, "placegttorder")) == 1
    assert gtts(world) == [("active", 10, GTT_TRIGGER, "SELL")]
    (position,) = outcome.open_positions
    assert (position.units, position.stop_confirmed) == (10, True)
    assert "gtt_unresolved" not in {lock.reason for lock in outcome.locks}
    assert not [a for a in alerts(caplog, "error") if "not a place under way" in a]
    assert not [a for a in alerts(caplog, "error") if "not confirmed working within" in a]


@MODES
@BOOKS
@pytest.mark.parametrize("reached", [False, True], ids=["never reached", "answer lost"])
def test_a_gtt_entry_under_way_at_a_restart_with_entries_locked_is_not_placed_again(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history, reached
):
    # GttEntry's GTT buy is under way at the crash: it never reached the broker, or reached
    # it with its answer lost. The restart finds the strategy's entries locked by more than
    # its start (a reconciliation lock, patched into the order worker's record here): the
    # worker settles the place all the same, as the GTT may rest at the broker, but places
    # nothing again (the review of unit N5d, round 1). Never reached: the GTT book never
    # shows it, and it is answered refused, with an alert naming the strategy. Answer
    # lost: the GTT resting at the broker is bound and followed, so the Ctrl+C's safe stop
    # cancels it as it cancels a resting GTT entry.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, history)
    crashing(monkeypatch)
    (end_after if reached else end_before)(monkeypatch, "placegttorder", "BUY")
    run_to_crash(world, GttEntry)
    world.script.sleep(30)
    reasons = LockedEntries.reasons

    def locked(record, strategy):
        found = reasons(record, strategy)
        return (*found, "reconciliation") if strategy == "GttEntry" else found

    monkeypatch.setattr(LockedEntries, "reasons", locked)
    caplog.clear()

    outcome = restart(world, GttEntry, stop_ns=ist(14, 47))

    assert outcome.stopped_by == "ctrl_c"
    assert len(calls(world, "placegttorder")) == (1 if reached else 0)
    assert len(calls(world, "cancelgttorder")) == (1 if reached else 0)
    assert gtts(world) == ([("cancelled", 10, 499.0, "BUY")] if reached else [])
    refused = [a for a in alerts(caplog, "error") + alerts(caplog, "reject") if "GttEntry" in a]
    if reached:
        assert refused == []
    else:
        assert any("not placed again while the strategy's entries are locked" in a for a in refused)


@MODES
@BOOKS
@pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
@pytest.mark.parametrize(
    ("event", "after"),
    [("after cancelgttorder", None), ("write set_gtt_state", "after cancelgttorder")],
    ids=["its answer lost", "before the journal notes it"],
)
def test_a_crash_in_a_targets_cancel_of_the_stop_gtt_restarts_with_the_exit_sent(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg, event, after
):
    # The sweep's target scenario: the price reaches the target at 14:43:00, the engine
    # asks for its stop GTT's cancel before the target's exit, and the process ends right
    # after the cancel reached the broker, its answer lost, or as the journal would note it
    # cancelled. The restart's read of the GTT book finds the GTT ended without firing (a
    # book that keeps the GTTs that ended shows it cancelled): the aim of the session's own
    # cancel is met, so the exit that waited for it goes and closes the leg. Before, the
    # restart could not take the GTT back, locked the strategy's entries and left the leg
    # with no stop and no exit (the review of unit N5d, round 2: the sweep's new check of a
    # lock while every GTT rests followed).
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "target", leg, analyzer, history, event, after=after
    )
    try:
        caplog.clear()
        outcome = continue_same_day(sweep)

        assert not isinstance(outcome, Exception)
        assert outcome.open_positions == ()
        assert "gtt_unresolved" not in {lock.reason for lock in outcome.locks}
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


@MODES
@BOOKS
@pytest.mark.parametrize("event", ["write record_intent", "before placeorder"])
def test_a_crash_before_a_partial_exit_is_sent_restarts_with_one_modify_of_the_stop_gtt(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, event
):
    # The sweep's partial scenario: the first of two targets is reached at 14:43:00, the
    # stop GTT is cut to half the units (its modify confirmed and saved), and the process
    # ends before the partial exit's order reaches the broker. The restart rejects that
    # exit (never sent), and the kernel fits its stop GTT to the whole leg again with one
    # modify, which is sent once. Before, the restart took the kernel's new modify for one
    # the save waited for and sent it as well: the second answer was refused, and the
    # strategy's entries were locked with an ERROR alert (the review of unit N5d, round 2:
    # the sweep's check of a lock while every GTT rests followed). On the CNC leg: the NRML
    # leg's one lot has no half to exit.
    leg = CNC
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "partial", leg, analyzer, history, event
    )
    try:
        restart_ns = sweep.world.fake.clock.now()
        caplog.clear()
        outcome = continue_same_day(sweep)

        assert not isinstance(outcome, Exception)
        modifies = [c for c in calls(sweep.world, "modifygttorder") if c.ts_ns >= restart_ns]
        assert len(modifies) == 1
        assert "gtt_unresolved" not in {lock.reason for lock in outcome.locks}
        (position,) = outcome.open_positions
        assert (position.units, position.stop_confirmed) == (leg.units, True)
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()
