"""A session that crashed inside the cancel that replaces a stop GTT's modification, continued
on a later trading day, on the fake OpenAlgo (the lead's ruling N5d-2): the rebuild carries the
GTT as under way rather than refusing the start, and the next start takes it back unsettled, as
a same-day restart of the same state does: the strategy's entries locked with an ERROR alert,
nothing placed while it may have fired and nothing exited. In sandbox and broker modes, on both
GTT book shapes, with the cancel reached and not reached.

The days and the strategies are `carry_samples`'. On Monday `CncKeptTrail` buys 10 SBIN CNC at
500.00 at 14:42:01 IST with its stop GTT at 497.00, trailing 3 points below the best price, and
the leg is carried. On Tuesday SBIN trades at 503.00 from 14:41: the trail moves the stop to
500.00, the GTT's modify times out (OpenAlgo may still apply it), so the session cancels it to
place it again, and the process dies inside that cancel. Wednesday's session starts at
14:40:05 IST and is stopped at 14:46.
"""

from __future__ import annotations

import logging

import pytest
from carry_samples import DAY2, DAY3, CncKeptTrail, carried_world, held, on, to_day
from crash_samples import GTT_CALLS, SENDS
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES, calls, gtts
from restart_samples import Crash, crashing, run_to_crash
from session_samples import StopFlag, alerts
from stops_samples import at_price

from openalgo.backtest._live._gtt_calls import GttCalls
from openalgo.backtest._live._types import LOGGER_NAME

DAY3_START = on(DAY3, 14, 40, 5)


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def crash_in_cancel(monkeypatch, *, reached: bool):
    """The process dies inside the next GTT cancel: after the call reached OpenAlgo
    (`reached`) or before it was sent."""
    original = GttCalls.cancel

    def cancel(calls_, strategy, trigger_id):
        if reached:
            original(calls_, strategy, trigger_id)
        raise Crash("the process dies inside a GTT cancel")

    monkeypatch.setattr(GttCalls, "cancel", cancel)


def tuesday_until_the_cancel_crashes(world, monkeypatch, *, reached):
    """Tuesday's session of `CncKeptTrail` until it dies inside the cancel of its stop
    GTT's replace (module docstring), SBIN at 503.00 from 14:41 (the trail moves the stop
    to 500.00), then Wednesday's start, stopped at 14:46."""
    world.trace.waive("protected", "a restart: the earlier start's windows are its own")
    world.trace.waive("books agree", "a restart: the earlier start's reads are its own")
    crashing(monkeypatch)
    to_day(world, DAY2)
    at_price(world, on(DAY2, 14, 41), 503.0)
    world.fake.faults.timeout("modifygttorder")
    original = GttCalls.cancel
    crash_in_cancel(monkeypatch, reached=reached)
    run_to_crash(world, CncKeptTrail)
    monkeypatch.setattr(GttCalls, "cancel", original)
    last = "cancelgttorder" if reached else "modifygttorder"
    assert [c.what for c in calls(world, *GTT_CALLS)][-1] == last
    world.day, world.stop, world.feed = DAY2, StopFlag(), None
    to_day(world, DAY3)
    world.stop_at(on(DAY3, 14, 46))


@MODES
@BOOKS
def test_a_crash_before_a_replaces_cancel_reached_the_broker_locks_entries_the_next_day(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # The GTT rests at the broker on its old terms: the rebuild carries it (no refusal of
    # the start), and the start takes it back unsettled: entries locked, nothing sent.
    world = carried_world(
        make_fake_openalgo, monkeypatch, tmp_path, CncKeptTrail, history=history, analyzer=analyzer
    )
    if not history:
        # The sandbox's GTT book lists active GTTs only too, as one OpenAlgo server's
        # sandbox was seen to on 2026-11-27.
        world.fake.sandbox_gtt_book_active_only()
    tuesday_until_the_cancel_crashes(world, monkeypatch, reached=False)

    outcome = world.run(CncKeptTrail)

    assert outcome.stopped_by == "ctrl_c"
    assert [c for c in calls(world, *SENDS) if c.ts_ns >= DAY3_START] == []
    assert any(lock.reason == "gtt_unresolved" for lock in outcome.locks)
    (locked,) = [a for a in alerts(caplog, "error") if "cannot be taken back" in a]
    assert "Its entries are locked and nothing is exited" in locked
    assert gtts(world) == [("active", 10, 497.0, "SELL")]
    assert held(world) == 10


@MODES
@BOOKS
def test_a_crash_after_a_replaces_cancel_reached_the_broker_protects_the_leg_once_it_is_told(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer, history
):
    # The cancel reached the broker. Where the GTT book shows it cancelled (history rows),
    # it ended without firing: the start's follower ends it and the
    # engine protects the leg again (3.4); the day's candles stand at 500.00, on the trailed
    # stop, so it exits at market flagged stop_crossed rather than place a GTT the broker
    # would fire at once. A book of active GTTs only (the broker's, or the sandbox's as seen
    # on 2026-11-27) shows it gone: the save's
    # settled read, which the journal shows it resting at (the lead's ruling N5d-1), finds
    # the leg's 10 units unchanged once no child is found (60 s), so it ended without
    # firing, and the leg gets one stop GTT at its trailed 500.00, SBIN trading at 503.00 by
    # then. Nothing is placed before its end is told, and nothing is exited without it.
    world = carried_world(
        make_fake_openalgo, monkeypatch, tmp_path, CncKeptTrail, history=history, analyzer=analyzer
    )
    if not history:
        # The sandbox's GTT book lists active GTTs only too, as one OpenAlgo server's
        # sandbox was seen to on 2026-11-27.
        world.fake.sandbox_gtt_book_active_only()
    tuesday_until_the_cancel_crashes(world, monkeypatch, reached=True)

    outcome = world.run(CncKeptTrail)

    assert outcome.stopped_by == "ctrl_c"
    later = [c for c in calls(world, *SENDS) if c.ts_ns >= DAY3_START]
    if history:
        assert [(c.what, c.detail["request"]["action"]) for c in later] == [("placeorder", "SELL")]
        (sold,) = [f for f in outcome.fills if f.action == "SELL"]
        assert (sold.units, "stop_crossed" in sold.flags) == (10, True)
        assert (outcome.open_positions, held(world)) == ((), 0)
        assert [g for g in gtts(world) if g[0] == "active"] == []
    else:
        assert [c.what for c in later] == ["placegttorder"]
        assert later[0].ts_ns >= DAY3_START + 60 * 10**9
        assert [g for g in gtts(world) if g[0] == "active"] == [("active", 10, 500.0, "SELL")]
        assert held(world) == 10
