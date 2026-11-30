"""The reconciler's check of a fired stop GTT's child against a read of the books
(`_reconcile_children`; the lead's ruling 1 of 2026-11-30 and the review of unit N5d, round
7, finding 5): a child still working that would sell more units than the read shows held is
cancelled with an ERROR alert, unless the read cannot be trusted for it: its trade book
shows a fill of an order of the leg that the kernel has not applied yet (a stop GTT that
fired at once and whose child filled before the session heard of it), or an own fill on the
leg came within the position book's lag before the read.

The leg is 10 SBIN CNC held by the engine; its stop GTT fired and its LIMIT child, kernel
order 7, bound to broker order B-7, works with nothing filled in the kernel. The session,
trader and kernel are stand-ins with what the check uses.

Expected values come from the scenarios, never from the session's code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from openalgo.backtest._live._own_fills import POSITION_BOOK_LAG_S
from openalgo.backtest._live._reconcile_children import ChildCheck
from openalgo.backtest._live._types import AlertKind, Purpose
from openalgo.backtest._live.inbox import Books

NS = 10**9
#: When the read began (UTC ns on the stand-in's clock).
READ_NS = 1_000 * NS
CHILD, CHILD_ID, UNITS = 7, "B-7", 10
NO_ORDERS = {"status": "success", "data": {"orders": []}}
NO_FUNDS = {"status": "error", "message": "not read here"}
FLAT = {"status": "success", "data": []}
NO_HOLDINGS = {"status": "success", "data": {"holdings": []}}


def trades(*rows: tuple[str, int, float]) -> dict[str, Any]:
    """A trade book answer of SELL trades of SBIN NSE CNC: (order ID, units, price)."""
    data = [
        {
            "orderid": order_id,
            "symbol": "SBIN",
            "exchange": "NSE",
            "product": "CNC",
            "action": "SELL",
            "quantity": units,
            "average_price": price,
        }
        for order_id, units, price in rows
    ]
    return {"status": "success", "data": data}


@dataclass
class Session:
    """What the check uses of a session: the groups, its fills, events and alerts."""

    fills: list[Any] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    alerts: list[tuple[AlertKind, str]] = field(default_factory=list)
    groups: Any = field(default_factory=lambda: SimpleNamespace(shared=lambda trader: False))

    def event(self, name: str, **fields: Any) -> None:
        self.events.append(name)

    def alert(self, kind: AlertKind, text: str) -> None:
        self.alerts.append((kind, text))


def leg() -> Any:
    """The trader stand-in: the engine holds 10, its stop GTT's child works unfilled."""
    cancelled: list[int] = []
    stop = SimpleNamespace(purpose=Purpose.STOP)
    venue = SimpleNamespace(
        bound=lambda: {CHILD_ID: CHILD},
        changing=lambda kernel_order: False,
        filled=lambda kernel_order: 0,
    )
    engine = SimpleNamespace(
        order=lambda kernel_order: {"quantity_units": float(UNITS), "filled_units": 0.0}
    )
    return SimpleNamespace(
        name="CncHold",
        symbol="SBIN",
        exchange="NSE",
        product="CNC",
        finished=False,
        gtts=SimpleNamespace(gtt_of_child=lambda kernel_order: stop),
        venue=venue,
        engine=engine,
        open_units=lambda: float(UNITS),
        working=lambda: [CHILD],
        cancel=cancelled.append,
        cancelled=cancelled,
    )


def checked(tradebook: dict[str, Any], fills: list[Any] | None = None) -> tuple[Session, Any]:
    """The check of a read that shows the account holding none of SBIN, with `tradebook`."""
    session, trader = Session(fills=fills or []), leg()
    books = Books(1, FLAT, NO_ORDERS, tradebook, NO_FUNDS, READ_NS, READ_NS, holdings=NO_HOLDINGS)
    ChildCheck(session).books(trader, books)
    return session, trader


def test_a_working_child_beyond_the_units_held_is_cancelled_with_an_error_alert():
    session, trader = checked(trades())
    assert trader.cancelled == [CHILD]
    assert [kind for kind, _ in session.alerts] == [AlertKind.ERROR]


def test_a_child_whose_fill_the_trade_book_shows_unapplied_is_left_to_its_fill():
    session, trader = checked(trades((CHILD_ID, UNITS, 495.0)))
    assert (trader.cancelled, session.alerts) == ([], [])


def test_a_read_within_the_lag_after_an_own_fill_on_the_leg_judges_no_child():
    fill = SimpleNamespace(strategy="CncHold", at_ns=READ_NS - round(POSITION_BOOK_LAG_S * NS) + NS)
    session, trader = checked(trades(), fills=[fill])
    assert (trader.cancelled, session.alerts) == ([], [])
