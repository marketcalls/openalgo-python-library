"""Crash windows that left a held leg without a stop at the broker, or with one the session
called confirmed while the broker held none (the review of unit N5d, round 3, findings 1
to 3), on the crash sweep's scenarios (`crash_sweep`), in sandbox and broker modes, on both
GTT book shapes, on the CNC leg (10 SBIN at 500.00) and the NRML leg (65 units of a NIFTY
future at 120.00), each continued by a restart the same day and by a start on the next
trading day.

- **A kill after the entry's fill and before its stop GTT's place reached the broker** (the
  lead's ruling N5d-9): the restart places exactly one stop GTT for the units held, the
  start's read of the leg showing exactly the session's units (`_restart_held`); and a
  next day whose start cannot tell (the account holds units beyond the strategy's) never
  calls a stop GTT confirmed that no read showed resting, nor names a day-close record
  the crashed session never wrote.
- **A strategy's `validity="gtt"` entry that fired while the process was down** (design 20
  3.3, review M4; 7.2): the rise is the strategy's, never the user's own, and the entry is
  protected at once by a stop GTT for its units.
- **A partial exit's cut of the stop GTT that the crash caught** (before or after it reached
  the broker): settled by the GTT book (resting on the cut's terms, confirmed; on the old
  ones, sent again), so the same day's restart ends holding the 5 units left with one stop
  GTT for them; the next day, whose exit never went, holds 10 with one stop GTT for 10.
- **A target exit's cancel of the stop GTT that reached the broker, its answer lost**: the
  next day's start protects the leg again with one stop GTT, never calling the cancelled
  one confirmed.

Expected values come from the scenarios and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from carry_samples import DAY1
from crash_sweep import (
    CNC,
    NEXT_DAY_RUN_S,
    NRML,
    alerted,
    check,
    continue_next_day,
    continue_same_day,
    crashed_at,
)
from crash_sweep_protect import CONFIRMED, unprotected_counted
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES
from session_samples import alerts

from openalgo.backtest._live._types import LOGGER_NAME

LEGS = pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
DAYS = pytest.mark.parametrize("day", ["same", "next"])
#: The locks that say the session could not tell something (`crash_sweep.CANNOT_TELL`).
CANNOT_TELL = {"gtt_unresolved", "reconciliation"}
#: The unprotected reason of a leg whose only stop is a GTT the restart could not tell, and
#: the seconds a next day's start may take before its leg is restored (the countdown and
#: the start's reads): the rest of the run is unprotected.
UNTOLD_REASON = "stop GTT the restart could not tell"
START_S = 30


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def stop_gtts(sweep):
    """The units of each SELL GTT of the strategy resting at the fake."""
    fake, name = sweep.world.fake, sweep.strategy.__name__
    return [g.quantity for g in fake.gtts(fake.mode) if g.active and g.strategy == name]


def go_on(sweep, day):
    return (continue_same_day if day == "same" else continue_next_day)(sweep)


def held(sweep):
    """The leg's units at the fake: its holdings and position for CNC."""
    venue, leg = sweep.world.fake._venue, sweep.leg
    units = venue.book.positions.net(leg.symbol, leg.exchange)
    holding = venue.book.holdings.get((leg.symbol, leg.exchange))
    return units + (0 if holding is None or leg.product != "CNC" else holding[0])


def engine_units(sweep, outcome):
    name = sweep.strategy.__name__
    return sum(round(p.units) for p in outcome.open_positions if p.strategy == name)


def reasons(sweep, outcome):
    name = sweep.strategy.__name__
    return {lock.reason for lock in outcome.locks if lock.strategy == name}


@MODES
@BOOKS
@LEGS
@DAYS
def test_a_kill_before_the_stop_gtts_place_reached_the_broker_restarts_with_one_stop_gtt(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg, day
):
    # The journal recorded the stop GTT's place, and the process ended before the call
    # reached OpenAlgo: nothing rests at the broker. The start's read shows the leg holding
    # exactly the entry's units, so the GTT has not fired: it is placed once, never exited.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "before placegttorder"
    )
    try:
        caplog.clear()
        outcome = go_on(sweep, day)
        assert stop_gtts(sweep) == [leg.units]
        assert held(sweep) == engine_units(sweep, outcome) == leg.units
        (position,) = outcome.open_positions
        assert position.stop_confirmed is True
        assert not reasons(sweep, outcome) & CANNOT_TELL
        assert not [a for a in alerts(caplog, "error") if "not confirmed working within" in a]
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


@MODES
@BOOKS
@LEGS
@DAYS
def test_a_start_that_settles_a_stop_gtt_place_under_way_alerts_the_units_it_leaves_unprotected(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg, day
):
    # The same kill: the restart waits for the window in which the lost call could still
    # land before it places the stop GTT, and the leg's units have no stop meanwhile. The
    # start says so at once in an ERROR alert naming them, as it does for an MIS stop lost
    # at a crash (the lead's ruling 14 of 2026-11-30), and the wait counts as unprotected.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "before placegttorder"
    )
    try:
        caplog.clear()
        outcome = go_on(sweep, day)
        name = sweep.strategy.__name__
        said = [
            a
            for a in alerts(caplog, "error")
            if f"{name}: {leg.units} units of {leg.symbol} {leg.exchange}" in a
            and "no confirmed stop at the broker" in a
            and "being settled" in a
        ]
        assert len(said) == 1
        windows = [w for w in outcome.unprotected if w.strategy == name]
        assert windows
        assert {w.units for w in windows} == {leg.units}
    finally:
        patch.undo()


def bought_by_hand(units):
    """At the next day's start, another client of the account buys `units` more of the
    leg: the start's read then shows the leg holding more than the session's units."""

    def buy(sweep):
        leg = sweep.leg
        sweep.world.fake.client().placeorder(
            strategy="manual",
            symbol=leg.symbol,
            action="BUY",
            exchange=leg.exchange,
            price_type="MARKET",
            product=leg.product,
            quantity=units,
        )

    return buy


@MODES
@BOOKS
@LEGS
def test_a_next_day_that_cannot_tell_never_calls_a_stop_gtt_confirmed(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    # The same crash; the next day the account holds a lot more than the strategy, so the
    # start's read cannot show the GTT unfired and its place is not placed again. No line
    # and no position calls a stop GTT confirmed while none rests at the broker.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "before placegttorder"
    )
    name = sweep.strategy.__name__
    sweep.world.trace.left_unprotected_by_decision(
        name, "20-positional-live 3.1: a place under way that cannot be told is never placed"
    )
    try:
        caplog.clear()
        outcome = continue_next_day(sweep, before_start=bought_by_hand(leg.units))
        assert stop_gtts(sweep) == []
        (position,) = [p for p in outcome.open_positions if p.strategy == name]
        assert position.stop_confirmed is False
        lines = sweep.world.lines[sweep.lines_from :]
        assert not [line for line in lines if CONFIRMED.search(line)]
        assert [line for line in lines if "stop GTT not confirmed at the broker" in line]
        # The Ctrl+C's alert of the legs it keeps carried says the same.
        carried = [a for a in alerts(caplog, "session") if "Carried overnight:" in a]
        assert carried
        assert not [a for a in carried if CONFIRMED.search(a)]
        # Its record was rebuilt from the last save: no day-close record is named for it.
        assert [line for line in lines if f"continued from its session of {DAY1}" in line]
        assert not [line for line in lines if "continued from its day-close record" in line]
        # No stop rested at the broker all session: the result and the summary count it
        # (the review of unit N5d, round 4, finding 2), with the reason the GTT stands in.
        windows = [w for w in outcome.unprotected if w.strategy == name]
        end_ns = sweep.world.fake.clock.now()
        seconds = sum(w.seconds(end_ns) for w in windows)
        assert seconds >= NEXT_DAY_RUN_S - START_S
        assert UNTOLD_REASON in {w.reason for w in windows}
        figures = [part for line in lines for part in line.split("\n") if "Unprotected" in part]
        (figure,) = [part for part in figures if part.startswith("Unprotected")]
        assert int(figure.split(":")[1].split()[0]) >= NEXT_DAY_RUN_S - START_S
        assert unprotected_counted(sweep, outcome, held(sweep)) == []
    finally:
        patch.undo()


@MODES
@BOOKS
@LEGS
def test_an_untold_stop_gtts_window_holds_the_legs_units_once(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    # The same next day that cannot tell: the leg's only stop is a GTT the restart could
    # not tell, which covers none of its units, so its window holds the leg's units, never
    # twice them (the review of unit N5d, round 7, finding 4).
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "before placegttorder"
    )
    name = sweep.strategy.__name__
    sweep.world.trace.left_unprotected_by_decision(
        name, "20-positional-live 3.1: a place under way that cannot be told is never placed"
    )
    try:
        outcome = continue_next_day(sweep, before_start=bought_by_hand(leg.units))
        untold = [
            w.units for w in outcome.unprotected if w.strategy == name and w.reason == UNTOLD_REASON
        ]
        assert untold
        assert set(untold) == {leg.units}
    finally:
        patch.undo()


#: Crash points of the gtt_entry scenario (the GTT buy rests 1 point below the base and
#: fires at 14:43:05 when the price falls): (crash event, the event it first follows).
ENTRY_FIRED = {
    "resting, fired after the crash": ("write put_rms_state", "write set_gtt_state"),
    "child bound, fired not written": ("write set_gtt_state", "write bind_gtt_child"),
}


@MODES
@BOOKS
@LEGS
@DAYS
@pytest.mark.parametrize("crash", list(ENTRY_FIRED))
def test_a_gtt_entry_fired_while_down_is_the_strategys_and_gets_its_stop_gtt(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg, day, crash
):
    # The GTT buy fired and its child filled while no session ran (or the follower had bound
    # its child and the process ended before the GTT was noted fired). The leg's rise by
    # exactly its units is the strategy's: its units are bought, a stop GTT is placed for
    # them, and they are never named the user's own. A next day prices the child at its
    # limit, flagged price_unverified (no trade book of the fire's day): a stop 3 points
    # below that price may be past the market and fire at once, which leaves the leg flat.
    event, after = ENTRY_FIRED[crash]
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "gtt_entry", leg, analyzer, history, event, after=after
    )
    try:
        caplog.clear()
        outcome = go_on(sweep, day)
        name = sweep.strategy.__name__
        bought = [f for f in outcome.fills if f.strategy == name and f.action == "BUY"]
        assert [round(f.units) for f in bought] == [leg.units]
        fake = sweep.world.fake
        stops = [g for g in fake.gtts(fake.mode) if g.strategy == name and g.action == "SELL"]
        assert [g.quantity for g in stops] == [leg.units]
        assert held(sweep) == engine_units(sweep, outcome)
        assert not reasons(sweep, outcome) & CANNOT_TELL
        assert not [a for a in alerts(caplog, "session") if "they are your own" in a]
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


#: Crash points of the partial scenario's cut of the stop GTT to 5 units, before the exit of
#: the first target's 5 units: its modify not sent, sent with its answer lost, and its
#: confirmation not yet noted in the journal.
CUT = ["before modifygttorder", "after modifygttorder", "write set_gtt_terms"]


@MODES
@BOOKS
@DAYS
@pytest.mark.parametrize("event", CUT)
def test_a_cut_of_the_stop_gtt_the_crash_caught_is_settled_by_the_gtt_book(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, day, event
):
    # The same day the cut is settled and the exit it made room for goes: 5 units left
    # with a stop GTT for 5. The next day that exit never went: 10 units with one for 10.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "partial", CNC, analyzer, history, event
    )
    try:
        caplog.clear()
        outcome = go_on(sweep, day)
        units = 5 if day == "same" else 10
        assert held(sweep) == engine_units(sweep, outcome) == units
        assert stop_gtts(sweep) == [units]
        assert not reasons(sweep, outcome) & CANNOT_TELL
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


@MODES
@BOOKS
@pytest.mark.parametrize("event", ["after cancelgttorder", "write set_gtt_state"])
def test_a_target_exits_cancel_that_reached_the_broker_protects_the_leg_again_next_day(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, event
):
    # The target's exit waits for the stop GTT's cancel; the cancel reached the broker and
    # the process ended before the exit was sent. The next day the leg holds its 10 units
    # with no stop at the broker: it is protected again, once, and the cancelled GTT is
    # never called confirmed.
    sweep, patch = crashed_at(
        make_fake_openalgo,
        tmp_path,
        "target",
        CNC,
        analyzer,
        history,
        event,
        after="write set_gtt_state",
    )
    try:
        caplog.clear()
        outcome = continue_next_day(sweep)
        assert held(sweep) == engine_units(sweep, outcome) == CNC.units
        assert stop_gtts(sweep) == [CNC.units]
        assert not reasons(sweep, outcome) & CANNOT_TELL
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()
