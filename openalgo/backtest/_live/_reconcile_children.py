"""A fired stop GTT's child that would sell units the account no longer holds, cancelled by
the session as a safe correction (16-session-design 5.3; 20-positional-live 3.2; the review
of unit N5d, round 6, finding 1, and the lead's ruling 1 of 2026-11-30). Part of the
reconciler (`reconcile`).

While a child works, its leg is in flight and no comparison judges it, so a sale by hand made
meanwhile is not seen until the kernel cancels the child after a base bar; a price back above
the child's limit within that bar would fill it for units the account no longer holds, and
take it short. Every read of the books therefore looks at each working child of a leg's stop
GTT that the session follows (bound to its broker order, so its order ID is known), of a
strategy alone on its instrument: when the read's position book (and holdings) show the
account holding fewer units on the leg's side than the child has left to sell, the session
cancels the child (`Trader.cancel`). Cancelling never opens exposure, and the market exit the
kernel then makes of what the child left waits for a read and passes the exit guard
(`_session_fills`), so nothing is sent for units the account does not hold; the comparisons
that follow lock the strategy's entries as a mismatch, as for any sale by hand. One ERROR
alert names the child, its units, the broker's and what to check. A read whose leg cannot be
read decides nothing, and a child whose cancel is under way is left to it. A child the
kernel cancels itself because the leg is flat in the engine (the reconciler adopted a sale
by hand a restart found, before the child was followed) is named by `_session_fills`.

Quantities are whole units. Used by the loop only.
"""

from __future__ import annotations

from typing import Any

from .._engine import call
from ._broker_units import strategy_units
from ._reconcile_rules import leg_books
from ._session_trader import Trader
from ._types import AlertKind, Purpose
from .inbox import Books


def children_beyond(trader: Trader, broker_units: int) -> list[tuple[int, str, int]]:
    """(kernel order, broker order ID, units left) of each working child of `trader`'s stop
    GTTs, bound to a broker order, that would sell more than the account's `broker_units`
    (signed, the strategy's own) on the side of the engine's position (module docstring)."""
    gtts = trader.gtts
    engine = round(trader.open_units())
    if gtts is None or engine == 0:
        return []
    room = max(0, broker_units if engine > 0 else -broker_units)
    order_ids = {kernel_order: order_id for order_id, kernel_order in trader.venue.bound().items()}
    found = []
    for kernel_order in trader.working():
        known = gtts.gtt_of_child(kernel_order)
        order_id = order_ids.get(kernel_order)
        if known is None or known.purpose is not Purpose.STOP or order_id is None:
            continue
        if trader.venue.changing(kernel_order):
            continue
        order = call(trader.engine.order, kernel_order)
        left = round(float(order["quantity_units"]) - float(order["filled_units"]))
        if left > room:
            found.append((kernel_order, order_id, left))
    return found


class ChildCheck:
    """The check of one session's reads (module docstring); `session` is the
    `_session_loop.Session`."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def books(self, trader: Trader, message: Books) -> None:
        """Cancel each child of `trader`'s stop GTTs that would sell more than `message`,
        a read of the books, shows the account holding (module docstring)."""
        if trader.gtts is None or trader.finished or self._session.groups.shared(trader):
            return
        books = leg_books(
            message.positionbook,
            message.tradebook,
            message.orderbook,
            trader.symbol,
            trader.exchange,
            product=trader.product,
            holdings=message.holdings,
        )
        units = strategy_units(trader.product, round(trader.open_units()), books.units)
        if units is None:
            return
        for kernel_order, order_id, left in children_beyond(trader, units):
            self._cancel(trader, kernel_order, order_id, (left, units))

    def _cancel(
        self, trader: Trader, kernel_order: int, order_id: str, units: tuple[int, int]
    ) -> None:
        """Cancel child `kernel_order` (broker order `order_id`) of `trader`'s stop GTT, with
        its event and alert; `units` are its units left and the broker's."""
        session = self._session
        left, held = units
        session.event(
            "child_beyond_held",
            strategy=trader.name,
            kernel_order=kernel_order,
            order_id=order_id,
            units_left=left,
            broker_units=held,
        )
        trader.cancel(kernel_order)
        session.alert(
            AlertKind.ERROR,
            f"{trader.name}: order {order_id}, the child of the stop GTT of {trader.symbol} "
            f"{trader.exchange}, would sell {left} units while OpenAlgo's books show {held} "
            "held: the session cancels it, so it cannot sell units the account does not hold, "
            "and nothing is sent for them. Check the position in OpenAlgo",
        )


__all__ = ["ChildCheck", "children_beyond"]
