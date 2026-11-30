"""A start's read that shows a CNC or NRML leg holding exactly the session's units, given to
the GTT follower as the reference of the leg's GTTs that have none (`_live/_restart_held.py`;
the lead's ruling N5d-9, the review of unit N5d, round 3).

The leg is 10 SBIN NSE CNC of `Swing`, its start read begun at 1 000 s; expected values are
worked by hand from each row.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from openalgo.backtest._live._group_rules import GroupFigure
from openalgo.backtest._live._gtt_types import LegHeld
from openalgo.backtest._live._reconcile_rules import Kind, LegBooks, RestartKind
from openalgo.backtest._live._restart_books import LegStart
from openalgo.backtest._live._restart_held import leg_held

READ_NS = 1_000 * 10**9


def trader(product="CNC"):
    return SimpleNamespace(name="Swing", symbol="SBIN", exchange="NSE", product=product)


def start(broker=10, journal=10, restart=RestartKind.RESUME, kind=Kind.AGREE, group=None):
    """`Swing`'s start: the broker's raw `broker` units, its journal's `journal` units."""
    books = LegBooks(broker, (), ())
    return LegStart(None, journal, broker, books, restart, kind, group)


def test_a_leg_holding_exactly_the_sessions_units_gives_the_reads_units():
    assert leg_held(trader(), start(), READ_NS) == LegHeld(("SBIN", "NSE", "CNC"), 10, READ_NS)


@pytest.mark.parametrize(
    ("each", "leg"),
    [
        # 15 SBIN at the broker: 5 of the user's own beside the strategy's 10 (one-sided
        # agreement for CNC), so a GTT that fired could hide behind them.
        (trader(), start(broker=15)),
        (trader(), start(broker=4, restart=RestartKind.DIFFERS, kind=Kind.UNEXPLAINED)),
        (trader(), start(broker=None)),
        (trader(), start(group=GroupFigure(("Swing", "Other"), 10))),
        (trader("MIS"), start()),
    ],
    ids=["units beyond the strategy's", "a difference", "unread", "shared", "MIS"],
)
def test_any_other_leg_gives_none(each, leg):
    assert leg_held(each, leg, READ_NS) is None
