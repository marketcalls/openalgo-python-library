"""A CNC or NRML leg the account holds none of on a later trading day, its stop GTT no longer
resting and no order of the leg in today's order book (the lead's ruling 9 of 2026-11-30;
the sandbox run of 2026-11-30, item 1), on the fake OpenAlgo, in sandbox and broker modes,
on both GTT book shapes, on the crash sweep's CNC leg (10 SBIN bought at 500.00, a stop GTT
at trigger 497.00 with its child's limit at 492.00) and NRML leg (65 units of a NIFTY future
bought at 120.00, trigger 117.00, limit 115.80).

- **A place whose answer the crash lost**: the entry scenario ends after the stop GTT's
  place reached the broker, before the journal bound it, so no settled read of the leg was
  made before it could fire. While no session runs the trader cancels the GTT and sells
  the leg by hand. The same day's restart cannot tell what happened and locks the leg, as
  today's rule says; the next trading day's start finds the account holding none of it.
- **A stop GTT the close confirmed**: the session runs to its Ctrl+C, which keeps the leg
  with its stop GTT confirmed; then the trader cancels the GTT and sells the leg by hand
  while no session runs (a book with history rows shows it cancelled).

Either way the leg is flat at the broker whatever happened on the earlier day: the next
day closes it in the record as a fired stop with no child found, its units at the GTT's
limit flagged price_unverified (not missed_day: no trading day lies between), with one WARN
alert naming the contract note and no lock. On a broker's book of active GTTs only the
same day's restart already reads the sale by hand as the lost place's child (the lead's
departure (a) of ruling 6, 2026-11-30): the next day then finds the leg flat with nothing
to do.

Expected values come from the scenarios and the fake's books, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from crash_sweep import (
    CNC,
    NRML,
    SCENARIOS,
    alerted,
    build,
    cancel_stop_gtts,
    check,
    continue_closed_by_hand_same_day,
    continue_next_day,
    crashed_at,
    run_first,
    units_held,
)
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES
from session_samples import alerts

from openalgo.backtest._live._types import LOGGER_NAME

LEGS = pytest.mark.parametrize("leg", [CNC, NRML], ids=["cnc", "nrml"])
#: The locks that say the session could not tell something.
CANNOT_TELL = {"gtt_unresolved", "reconciliation"}
#: Each leg's stop GTT's child limit, rupees (1 percent beyond the trigger, on the tick).
LIMIT = {"Cnc": 492.0, "Nrml": 115.8}


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def locks(sweep, outcome):
    name = sweep.strategy.__name__
    return {lock.reason for lock in outcome.locks if lock.strategy == name}


def assert_closed_as_a_fired_stop(sweep, outcome, caplog):
    """The next day's outcome: flat in the engine and at the broker, no lock that says the
    session could not tell, the leg's units sold at the GTT's limit flagged
    price_unverified, one WARN naming the contract note, and every invariant of the sweep
    kept."""
    leg, name = sweep.leg, sweep.strategy.__name__
    assert not isinstance(outcome, Exception), outcome
    assert units_held(sweep.world.fake._venue, leg) == 0
    assert [p for p in outcome.open_positions if p.strategy == name] == []
    assert not locks(sweep, outcome) & CANNOT_TELL
    fills = [(f.action, round(f.units), f.price, f.flags) for f in outcome.fills]
    assert fills == [("SELL", leg.units, LIMIT[leg.name], ("price_unverified",))]
    warned = [a for a in alerts(caplog, "warn") if "contract note" in a and name in a]
    assert len(warned) == 1
    told = [a for a in alerted(caplog) if a.startswith(("alert error", "alert reconcile"))]
    assert [a for a in told if name in a] == []
    assert check(sweep, outcome, alerted(caplog)) == []


def assert_flat_with_nothing_to_do(sweep, outcome, caplog):
    """The next day's outcome after a same day that closed the leg: flat, no fill, no
    lock, and every invariant of the sweep kept."""
    name = sweep.strategy.__name__
    assert units_held(sweep.world.fake._venue, sweep.leg) == 0
    assert [p for p in outcome.open_positions if p.strategy == name] == []
    assert (list(outcome.fills), locks(sweep, outcome) & CANNOT_TELL) == ([], set())
    assert check(sweep, outcome, alerted(caplog)) == []


@MODES
@BOOKS
@LEGS
def test_a_lost_place_sold_by_hand_locks_the_same_day_and_closes_as_fired_the_next(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg
):
    sweep, patch = crashed_at(
        make_fake_openalgo,
        tmp_path,
        "entry",
        leg,
        analyzer,
        history,
        "write bind_gtt",
        after="after placegttorder",
    )
    try:
        same = continue_closed_by_hand_same_day(sweep)
        # Today's rule: the leg stays locked, unless the sale by hand reads as the GTT's
        # child on a broker's book of active GTTs only (departure (a)), which closes it.
        held = sum(round(p.units) for p in same.open_positions)
        assert locks(sweep, same) & CANNOT_TELL or held == 0
        caplog.clear()
        outcome = continue_next_day(sweep)
        if held:
            assert_closed_as_a_fired_stop(sweep, outcome, caplog)
        else:
            assert_flat_with_nothing_to_do(sweep, outcome, caplog)
    finally:
        patch.undo()


@MODES
@BOOKS
@LEGS
def test_a_confirmed_stop_gtt_cancelled_and_sold_by_hand_closes_as_fired_the_next_day(
    make_fake_openalgo, tmp_path, caplog, analyzer, history, leg, monkeypatch
):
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
    first = run_first(sweep)
    assert [p.stop_confirmed for p in first.open_positions] == [True]
    cancel_stop_gtts(sweep)
    fake = sweep.world.fake
    fake.client().placeorder(
        strategy="manual",
        symbol=leg.symbol,
        action="SELL",
        exchange=leg.exchange,
        price_type="MARKET",
        product=leg.product,
        quantity=leg.units,
    )
    sweep.sold_by_hand = True
    caplog.clear()
    outcome = continue_next_day(sweep)
    assert_closed_as_a_fired_stop(sweep, outcome, caplog)
