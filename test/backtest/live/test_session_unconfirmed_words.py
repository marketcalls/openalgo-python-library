"""The words a session gives about a CNC or NRML leg whose stop GTT is not confirmed follow the
units the account held at the last read (the lead's ruling 10 of 2026-11-30; the sandbox run
of 2026-11-30, item 2), on the fake OpenAlgo, in sandbox and broker modes, on both GTT book
shapes; and such a leg is not counted unprotected beyond the units the account holds (the
lead's ruling 11 of 2026-11-30).

The crash sweep's entry scenario ends after the stop GTT's place reached the broker, before
the journal bound it. While no session runs the trader cancels that GTT and sells the leg by
hand, all of it or half of it (5 of the CNC leg's 10 SBIN); the same day's restart cannot
tell what happened and keeps the leg locked with its stop not confirmed. Its safe stop's
lines, the close's alerts and the result's position notes never ask for a stop GTT for more
units than the account holds: for all of it sold they say the leg is flat at the broker and
that no stop is needed (a stop GTT for an NRML leg the account holds none of would open a
position if it fired); for half of it, the next day's start, which cannot tell its stop GTT
either and asks for one by hand, asks for one for the 5 units left.

Expected values come from the scenarios and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from crash_sweep import (
    CNC,
    NRML,
    SOLD_AFTER_S,
    alerted,
    cancel_stop_gtts,
    continue_closed_by_hand_same_day,
    continue_next_day,
    continue_same_day,
    crashed_at,
)
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES

from openalgo.backtest._live._types import LOGGER_NAME

LEGS = pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
#: How a text asks the operator for a stop GTT placed by hand.
ASKS_FOR_A_STOP = "stop GTT in OpenAlgo by hand"
#: The words of a leg the account holds none of.
FLAT = "flat at the broker, so no stop is needed"


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def lost_place(make_fake_openalgo, tmp_path, leg, analyzer, history):
    """The entry scenario on `leg` ended after its stop GTT's place reached the broker, its
    answer lost: (sweep, patch)."""
    return crashed_at(
        make_fake_openalgo,
        tmp_path,
        "entry",
        leg,
        analyzer,
        history,
        "write bind_gtt",
        after="after placegttorder",
    )


def said(sweep, outcome, caplog):
    """Every line, alert and position note of the continuation that names the strategy."""
    name = sweep.strategy.__name__
    lines = sweep.world.lines[sweep.lines_from :]
    notes = [p.note or "" for p in outcome.open_positions if p.strategy == name]
    return [text for text in (*lines, *alerted(caplog), *notes) if name in text or text in notes]


def held_in_engine(sweep, outcome):
    name = sweep.strategy.__name__
    return sum(round(p.units) for p in outcome.open_positions if p.strategy == name)


@MODES
@BOOKS
@LEGS
def test_a_leg_the_account_holds_none_of_is_named_flat_with_no_stop_asked_for(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    sweep, patch = lost_place(make_fake_openalgo, tmp_path, leg, analyzer, history)
    try:
        caplog.clear()
        outcome = continue_closed_by_hand_same_day(sweep)
        texts = said(sweep, outcome, caplog)
        assert [text for text in texts if ASKS_FOR_A_STOP in text] == []
        if held_in_engine(sweep, outcome):
            # Locked with its stop not confirmed: its note says it is flat at the broker. (A
            # broker's book of active GTTs only reads the sale as the lost place's child,
            # departure (a), and the restart closes the leg instead.)
            (note,) = [p.note for p in outcome.open_positions]
            assert FLAT in note
            assert "closing it by hand" not in note
        else:
            sweep.world.trace.waive("isolation", "the sale by hand bound as the lost place's child")
    finally:
        patch.undo()


@MODES
@BOOKS
@LEGS
def test_a_leg_the_account_holds_none_of_is_not_counted_unprotected(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    # The lead's ruling 11 of 2026-11-30: once a read shows the account holding none of the
    # leg, no window counts its units as unprotected; none is open at the end.
    sweep, patch = lost_place(make_fake_openalgo, tmp_path, leg, analyzer, history)
    try:
        outcome = continue_closed_by_hand_same_day(sweep)
        if not held_in_engine(sweep, outcome):
            sweep.world.trace.waive("isolation", "the sale by hand bound as the lost place's child")
        name = sweep.strategy.__name__
        assert [w for w in outcome.unprotected if w.strategy == name and w.to_ns is None] == []
    finally:
        patch.undo()


def sell_half_by_hand(sweep):
    """The trader cancels the stop GTT and sells half the leg by hand while no session
    runs, its trades left out of every trade book the session reads."""
    world, leg = sweep.world, sweep.leg
    world.script.sleep(SOLD_AFTER_S)
    cancel_stop_gtts(sweep)
    answer = world.fake.client().placeorder(
        strategy="manual",
        symbol=leg.symbol,
        action="SELL",
        exchange=leg.exchange,
        price_type="MARKET",
        product=leg.product,
        quantity=leg.units // 2,
    )
    world.fake.hide_trades(str(answer["orderid"]), reads=10_000)
    sweep.sold_by_hand = True


@MODES
@BOOKS
def test_a_leg_the_account_holds_part_of_asks_for_a_stop_for_the_units_held_only(
    make_fake_openalgo, tmp_path, caplog, analyzer, history
):
    sweep, patch = lost_place(make_fake_openalgo, tmp_path, CNC, analyzer, history)
    why = "the account holds fewer units than the leg: no stop GTT is placed for the leg's"
    sweep.world.trace.left_unprotected_by_decision(sweep.strategy.__name__, why)
    try:
        sell_half_by_hand(sweep)
        continue_same_day(sweep)
        caplog.clear()
        outcome = continue_next_day(sweep)
        asked = [text for text in said(sweep, outcome, caplog) if ASKS_FOR_A_STOP in text]
        assert asked
        assert all(f"for the {CNC.units // 2} units the account holds" in text for text in asked)
    finally:
        patch.undo()
