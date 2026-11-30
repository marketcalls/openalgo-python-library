"""The child order of a GTT that fired, and a missed child's price (20-positional-live
3.2, 3.3; the lead's ruling N3a-2). Pure: the GTT follower (`_gtt_follow`) and the order
worker's GTT confirmations (`_gtt_send`) read the books and act on what these give; what a
GTT's leg's units say of it is `_gtt_units`'.

- **The child** (`child_candidates`, 3.2 rule 2): an order of the order book on the GTT's
  symbol, exchange, product and side, for its units (or for the units of a modify that
  cannot be told, which the broker may hold instead: the lead's ruling N3b-0 (a)), of the
  GTT's strategy when the row names one (the sandbox's book does, a broker's does not: an
  order of another strategy, a sale by hand among them, is never the child; the review of
  unit N5d, round 2, as `_order_book` matches an intent), placed at or after the last read
  that showed the GTT resting (less the clock skew the preflight allows, as an unbound
  intent's order is looked for: `_order_book.CLOCK_SKEW_LIMIT_NS`), and taken by nothing
  of the session (no intent of the journal is bound to it, nor is it another GTT's child).
  A row whose units or time cannot be read is a possible child the engine cannot tell
  apart (`unsure`): with any, or with more than one sure, the engine never guesses (rule
  5), but for the one sure candidate of the child's very shape (`exact_child`): a LIMIT at
  the GTT's limit price, which every child of a SINGLE GTT is, beside orders of another
  price type or price (a sale by hand at market, say). Two of that shape stay a mismatch
  (the review of unit N5d, round 6, lows 4 and 5; the lead's rulings 4 and 5 of
  2026-11-30).
- **A missed child's price** (`missed_price`): the trade book's trades of the leg on the
  GTT's side by orders the session did not send, newest first, for the units of the terms
  it fired on, averaged; None when the trade book holds none (the limit of those terms
  stands in, flagged).

Times are UTC nanoseconds, prices rupees, quantities signed whole units.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .._layout import NANOS_PER_SECOND
from ..errors import LiveError
from ._journal_gtt_rows import GttBinding, GttTerms
from ._order_book import CLOCK_SKEW_LIMIT_NS, book_time_ns
from ._order_updates import units
from ._reconcile_rules import adoption_price, leg_books

#: Seconds between two order-book reads while a fired or gone GTT's child is looked for,
#: and how long it is looked for before the leg's units decide (3.2 rule 4).
CHILD_READ_EVERY_S = 2.0
CHILD_SEARCH_S = 60.0
#: The price type of a SINGLE GTT's child: a LIMIT at the GTT's limit price.
LIMIT = "LIMIT"
#: Half a paisa: two prices closer than it are the same price.
_PAISA = 0.005


@dataclass(frozen=True)
class Candidates:
    """The orders that may be a GTT's child: `sure` ones, and `unsure` ones whose units or
    time cannot be read."""

    sure: tuple[str, ...] = ()
    unsure: tuple[str, ...] = ()

    @property
    def child(self) -> str | None:
        """The child when exactly one order can be it, else None."""
        return self.sure[0] if len(self.sure) == 1 and not self.unsure else None

    @property
    def every(self) -> tuple[str, ...]:
        """Every order that may be the child, sure ones first."""
        return self.sure + self.unsure


def child_candidates(
    gtt: GttBinding,
    rows: Sequence[Mapping[str, Any]],
    *,
    since_ns: int | None,
    taken: Callable[[str], bool],
    also: GttTerms | None = None,
) -> Candidates:
    """The orders of `rows` (the order book's) that may be `gtt`'s child (module
    docstring), placed at or after `since_ns` (any time for None): for the units of its
    terms, or of `also` (a modify that cannot be told)."""
    quantities = {gtt.terms.quantity} | ({also.quantity} if also is not None else set())
    earliest = None
    if since_ns is not None:
        earliest = since_ns - since_ns % NANOS_PER_SECOND - CLOCK_SKEW_LIMIT_NS
    sure: list[str] = []
    unsure: list[str] = []
    for row in rows:
        order_id = str(row.get("orderid") or "")
        if not order_id or taken(order_id) or not _same_leg(gtt, row):
            continue
        try:
            quantity = units(row, "quantity", order_id)
        except LiveError:
            unsure.append(order_id)
            continue
        if quantity not in quantities:
            continue
        placed_ns = book_time_ns(row.get("timestamp"))
        if placed_ns is None:
            unsure.append(order_id)
        elif earliest is None or placed_ns >= earliest:
            sure.append(order_id)
    return Candidates(tuple(sure), tuple(unsure))


def exact_child(
    gtt: GttBinding,
    rows: Sequence[Mapping[str, Any]],
    found: Candidates,
    also: GttTerms | None = None,
) -> str | None:
    """The one sure candidate of `found` (`child_candidates` of `gtt` in `rows`, the order
    book's) of the child's very shape, a LIMIT at the limit price of `gtt`'s terms (or of
    `also`, a modify that cannot be told), when no candidate is unsure (module docstring);
    else None."""
    if found.unsure:
        return None
    limits = [gtt.terms.limit_price] + ([also.limit_price] if also is not None else [])
    by_id = {str(row.get("orderid") or ""): row for row in rows}
    exact = [
        order_id
        for order_id in found.sure
        if (row := by_id.get(order_id)) is not None and _limit_at(row, limits)
    ]
    return exact[0] if len(exact) == 1 else None


def _limit_at(row: Mapping[str, Any], limits: Sequence[float]) -> bool:
    """Whether an order-book row is a LIMIT at one of `limits` (rupees)."""
    price_type = str(row.get("pricetype") or row.get("price_type") or "").upper()
    try:
        price = float(row.get("price") or 0.0)
    except (TypeError, ValueError):
        return False
    return price_type == LIMIT and any(abs(price - limit) < _PAISA for limit in limits)


def child_units(rows: Sequence[Mapping[str, Any]], order_id: str) -> int:
    """The units of order `order_id` in `rows` (the order book's), the child of a GTT
    found there: the units of the terms the GTT fired on; 0 when no row of it can be read."""
    for row in rows:
        if str(row.get("orderid") or "") == order_id:
            try:
                return units(row, "quantity", order_id)
            except LiveError:
                return 0
    return 0


def missed_price(
    gtt: GttBinding,
    terms: GttTerms,
    tradebook: Mapping[str, Any] | None,
    taken: Callable[[str], bool],
) -> float | None:
    """The price of `gtt`'s missed child, fired on `terms`, from the trade book's answer
    (module docstring); None when it holds no such trade or could not be read."""
    if tradebook is None:
        return None
    books = leg_books({}, tradebook, {}, gtt.symbol, gtt.exchange, product=gtt.product)
    others = [trade for trade in books.trades or () if not taken(trade.order_id)]
    try:
        return adoption_price(others, terms.quantity, terms.side)
    except ValueError:
        return None


def _same_leg(gtt: GttBinding, row: Mapping[str, Any]) -> bool:
    """Whether an order-book row is on `gtt`'s strategy (when it names one), symbol,
    exchange, product and side; a row that names no product is taken as the GTT's (a book
    that leaves it out)."""
    product = str(row.get("product") or gtt.product).upper()
    strategy = row.get("strategy")
    return (
        (not strategy or strategy == gtt.strategy)
        and row.get("symbol") == gtt.symbol
        and row.get("exchange") == gtt.exchange
        and product == gtt.product
        and str(row.get("action") or "").upper() == gtt.terms.side
    )


__all__ = [
    "CHILD_READ_EVERY_S",
    "CHILD_SEARCH_S",
    "Candidates",
    "child_candidates",
    "LIMIT",
    "child_units",
    "exact_child",
    "missed_price",
]
