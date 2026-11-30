"""Stop GTTs that fired while no session ran after the crash caught a call on them (the review
of unit N5d, round 4, findings 1, 3 and 4), on the crash sweep's scenarios (`crash_sweep`), in
sandbox and broker modes, on both GTT book shapes. The price falls through the stop during
the downtime (`crash_sweep.fall_while_down`), so the GTT the call left at the broker fires
and its child, a LIMIT order, fills.

- **A stop GTT place whose answer the crash lost** (the crash after placegttorder), on the
  CNC leg (10 SBIN) and the NRML leg (65 units of a NIFTY future): the same day's restart
  settles the fire once. The child is bound as the leg's exit and its fill recorded with its
  order ID, the GTT ends fired in the journal, the leg is flat and nothing is locked; a
  second restart that day resumes unlocked too. The same for a `validity="gtt"` entry whose
  place the crash caught: its child's units are the strategy's, never the user's own.
- **A partial exit's cut of the stop GTT that never reached the broker**, the GTT then fired
  on its 10 units: the next day records them at its limit, flagged, by the leg's fall from
  the last save's read, which the exit waiting for the cut cannot have moved.
- **A trail's modify of the stop GTT that the crash caught** (before or after it reached the
  broker): the same day's restart records the exit at the child's fill and locks nothing;
  the settle of the modify, answered for a GTT the engine holds fired, changes nothing.
- **The same trail's fire continued on the next day**, the modify having reached the broker
  and the price fallen between the old trigger and the new: no book of that day holds the
  child, so its units are recorded at a limit, flagged price_unverified. With history rows
  it is the limit of the terms the GTT book shows fired (the modify's); on a book of active
  GTTs only, the WARN names the limit of either set of terms as possible.

Expected values come from the scenarios and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from carry_samples import DAY1, journal_of
from crash_sweep import (
    CNC,
    NRML,
    alerted,
    check,
    continue_next_day,
    continue_same_day,
    crashed_at,
    fall_while_down,
)
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES
from session_samples import alerts

from openalgo.backtest._live._journal_gtt_rows import GttState
from openalgo.backtest._live._types import LOGGER_NAME, Purpose

LEGS = pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
#: The locks that say the session could not tell something (`crash_sweep.CANNOT_TELL`).
CANNOT_TELL = {"gtt_unresolved", "reconciliation"}


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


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


def children(sweep):
    """The strategy's SELL orders at the fake: the fired stop GTT's child alone."""
    fake, name = sweep.world.fake, sweep.strategy.__name__
    return [o for o in fake.orders(fake.mode) if o.strategy == name and o.action == "SELL"]


def sales(sweep, outcome):
    """(order ID, units, price) of each SELL fill the engine took for the strategy."""
    name = sweep.strategy.__name__
    return [
        (fill.order_id, round(fill.units), fill.price)
        for fill in outcome.fills
        if fill.strategy == name and fill.action == "SELL"
    ]


@MODES
@BOOKS
@LEGS
def test_a_lost_place_that_fired_while_down_is_settled_once_by_the_same_days_restart(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    # The stop GTT's place reached the broker and the crash lost its answer; the price fell
    # through the trigger during the downtime, so the GTT fired and its child filled. The
    # restart binds that child as the leg's exit: its fill, with its order ID, closes the
    # leg, and the GTT ends fired with that child in the journal.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "entry", leg, analyzer, history, "after placegttorder"
    )
    try:
        fall_while_down(sweep)
        caplog.clear()
        outcome = continue_same_day(sweep)
        (child,) = children(sweep)
        assert child.filled == leg.units
        assert sales(sweep, outcome) == [(child.order_id, leg.units, child.average_price)]
        assert held(sweep) == engine_units(sweep, outcome) == 0
        assert not reasons(sweep, outcome) & CANNOT_TELL
        assert not alerts(caplog, "error")
        assert check(sweep, outcome, alerted(caplog)) == []
        name = sweep.strategy.__name__
        with journal_of(sweep.world) as journal:
            (stop,) = [g for g in journal.day_gtts(name, day=DAY1) if g.purpose is Purpose.STOP]
            assert stop.state is GttState.FIRED
            assert journal.gtt_child(stop.seq).order_id == child.order_id
        # A later restart of the day finds the GTT settled: nothing to lock, nothing sent.
        since = len(caplog.records)
        again = continue_same_day(sweep)
        assert not isinstance(again, Exception), again
        assert not reasons(sweep, again) & CANNOT_TELL
        assert not [a for a in alerted(caplog, since) if a.startswith("alert error")]
        assert check(sweep, again, alerted(caplog), alerted(caplog, since)) == []
        assert children(sweep) == [child]
    finally:
        patch.undo()


@MODES
@BOOKS
@LEGS
def test_a_lost_place_of_a_gtt_entry_that_fired_while_down_is_the_strategys(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    # The validity="gtt" buy's place reached the broker and the crash lost its answer; the
    # price fell through its trigger (1 point below the base) during the downtime, so it
    # fired and its child bought the units. The restart takes that child as the entry's
    # fill, never as units of the user's own, and the engine's units are the broker's.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "gtt_entry", leg, analyzer, history, "after placegttorder"
    )
    try:
        fall_while_down(sweep)
        caplog.clear()
        outcome = continue_same_day(sweep)
        fake, name = sweep.world.fake, sweep.strategy.__name__
        (child,) = [o for o in fake.orders(fake.mode) if o.strategy == name and o.action == "BUY"]
        bought = [
            (f.order_id, round(f.units))
            for f in outcome.fills
            if f.strategy == name and f.action == "BUY"
        ]
        assert bought == [(child.order_id, leg.units)]
        assert held(sweep) == engine_units(sweep, outcome)
        assert not reasons(sweep, outcome) & CANNOT_TELL
        assert not [a for a in alerts(caplog, "session") if "they are your own" in a]
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


#: The trail's crash points and falls of the price (points below the base, 500.00) that fire
#: its stop GTT while down: the modify not sent (the old trigger, 497.00, fires on a fall of
#: 4), and the modify at the broker with its answer lost (the new trigger, 501.00, fires on a
#: fall of 0.5, between the two, and of 4, below both).
TRAIL_FIRED = {
    "not sent, fell below the old trigger": ("before modifygttorder", 4.0),
    "sent, fell between the triggers": ("after modifygttorder", 0.5),
    "sent, fell below both triggers": ("after modifygttorder", 4.0),
}


@MODES
@BOOKS
@pytest.mark.parametrize("case", list(TRAIL_FIRED))
def test_a_trails_modify_the_crash_caught_then_fired_locks_nothing_the_same_day(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, case
):
    # The restart settles the modify by the GTT book, while the GTT has fired: the exit is
    # recorded at the child's fill, and the modify's answer for a GTT the engine holds fired
    # is no refusal of the engine's to lock entries for.
    event, fall = TRAIL_FIRED[case]
    sweep, patch = crashed_at(make_fake_openalgo, tmp_path, "trail", CNC, analyzer, history, event)
    try:
        fall_while_down(sweep, fall)
        caplog.clear()
        outcome = continue_same_day(sweep)
        (child,) = children(sweep)
        assert sales(sweep, outcome) == [(child.order_id, CNC.units, child.average_price)]
        assert held(sweep) == engine_units(sweep, outcome) == 0
        assert not reasons(sweep, outcome) & CANNOT_TELL
        assert not [a for a in alerts(caplog, "error") if "refused a result" in a]
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()


@MODES
@BOOKS
def test_a_cut_that_never_went_then_a_fire_while_down_is_recorded_the_next_day(
    make_fake_openalgo, tmp_path, caplog, analyzer, history
):
    # The partial exit's cut of the stop GTT to 5 units never reached the broker (the crash
    # before its modify), and the exit of the first target waited for it, never sent. The
    # price then fell through the stop while no session ran: the GTT fired on its 10 units
    # and its child sold them. The next day holds no trade of that child: the leg's fall by
    # exactly the GTT's units from the last save's read (which the unsent exit cannot have
    # moved) records the 10 units at the GTT's limit, flagged, and the leg is flat.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "partial", CNC, analyzer, history, "before modifygttorder"
    )
    try:
        fall_while_down(sweep)
        caplog.clear()
        outcome = continue_next_day(sweep)
        name = sweep.strategy.__name__
        sold = [f for f in outcome.fills if f.strategy == name and f.action == "SELL"]
        assert [(round(f.units), "price_unverified" in f.flags) for f in sold] == [
            (CNC.units, True)
        ]
        assert held(sweep) == engine_units(sweep, outcome) == 0
        assert not reasons(sweep, outcome) & CANNOT_TELL
        assert check(sweep, outcome, alerted(caplog)) == []
        # The start names the cut it carried for the leg's units, on the terms that fired.
        lines = sweep.world.lines[sweep.lines_from :]
        assert [line for line in lines if CUT_CARRIED in line]
    finally:
        patch.undo()


#: The start's words of a cut of the stop GTT the crash caught under way, carried for the
#: leg's 10 units (`_carry_rebuild_words.cut_words`).
CUT_CARRIED = (
    "its cut to 5 units, for an exit that waited for it, was under way when the session "
    "stopped: the exit never went, so it is carried for the leg's 10 units"
)


@MODES
@BOOKS
def test_a_trails_fire_the_next_day_records_the_limit_of_the_terms_that_fired(
    make_fake_openalgo, tmp_path, caplog, analyzer, history
):
    # The modify reached the broker (trigger 501.00) and the crash lost its answer; the price
    # fell to 499.50, so the modified GTT fired. The next day holds no trade of its child:
    # its units are recorded at a limit, flagged. The GTT book's triggered row shows the
    # terms that fired; a book of active GTTs only shows nothing, and the WARN says the limit
    # of either set of terms may apply.
    sweep, patch = crashed_at(
        make_fake_openalgo, tmp_path, "trail", CNC, analyzer, history, "after modifygttorder"
    )
    try:
        old_limit, new_limit = sweep.gtt_calls.limits
        fall_while_down(sweep, 0.5)
        caplog.clear()
        outcome = continue_next_day(sweep)
        name = sweep.strategy.__name__
        sold = [f for f in outcome.fills if f.strategy == name and f.action == "SELL"]
        (fill,) = sold
        assert round(fill.units) == CNC.units
        assert "price_unverified" in fill.flags
        warned = [a for a in alerts(caplog, "warn") if "fired" in a and name in a]
        assert warned
        if history:
            assert fill.price == pytest.approx(new_limit)
            assert not [a for a in warned if "either limit" in a]
        else:
            assert fill.price in (pytest.approx(old_limit), pytest.approx(new_limit))
            assert [a for a in warned if f"{fill.price:.2f}" in a and "either limit" in a]
        assert held(sweep) == engine_units(sweep, outcome) == 0
        assert check(sweep, outcome, alerted(caplog)) == []
    finally:
        patch.undo()
