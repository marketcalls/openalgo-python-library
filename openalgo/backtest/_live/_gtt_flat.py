"""A stop GTT whose leg the account holds none of on a later trading day (the lead's ruling 9
of 2026-11-30; 20-positional-live 3.3, 4.3). Pure: the GTT follower (`_gtt_follow`) reads
the books and acts on these.

A CNC or NRML leg's stop GTT that last rested at the broker on an earlier trading day than
a read of the GTT book (or, a place whose answer a crash lost, that was recorded then), while
that read shows the account holding no units of its leg (positions and holdings together,
read while the session's own fills on it had settled: `flat_on_later_day`), the GTT no
longer resting, and today's order book holding no order of the leg (`orders_of_leg`), is
flat at the broker whatever happened on the earlier day: the GTT fired and its child
filled, or it was cancelled and the units were sold by hand. The follower closes it in the
record as a fired stop with no child found: its units at the GTT's limit, flagged
`price_unverified` (and `missed_day` after missed trading days), with one WARN alert
naming the contract note and no lock (`_gtt_outcomes.GttOutcomes.gone`), also when no
settled read of its leg's units was made before it went, so that no reference judges it.
The day the GTT rested keeps the rules of 3.3: its leg's units against its reference.

An order of the leg today (any strategy's, any side) leaves the rules of 3.3 standing:
the account's units may then be today's doing.

Times are UTC nanoseconds, quantities signed whole units.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .._series import ist_time
from ._gtt_reads import BookRead
from ._journal_gtt_rows import GttBinding
from ._types import Purpose

#: The journal's note, and the outcome's words, of a stop GTT closed as fired by this rule.
FLAT_NOTE = (
    "the account holds none of its leg on a later trading day, the GTT no longer rests and "
    "today's order book holds no order of the leg: it fired with no child found, or it was "
    "cancelled and the units were sold by hand"
)


def flat_on_later_day(gtt: GttBinding, rested_ns: int | None, read: BookRead) -> bool:
    """Whether `read` shows the leg of `gtt`, a leg's stop GTT that last rested at
    `rested_ns` (UTC ns; None: never seen resting, its record's time stands in), settled
    at no units on a later IST trading day than that (module docstring)."""
    if gtt.purpose is not Purpose.STOP:
        return False
    leg = (gtt.symbol, gtt.exchange, gtt.product)
    if leg not in read.settled or read.units.get(leg) != 0:
        return False
    since = gtt.recorded_ns if rested_ns is None else rested_ns
    return ist_time(since).date() < ist_time(read.read_ns).date()


def orders_of_leg(gtt: GttBinding, rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """The order IDs of `rows`, today's order book, on `gtt`'s symbol, exchange and product,
    whatever their strategy and side (a row that names no product is taken as the leg's, a
    book that leaves it out)."""
    return tuple(
        str(row.get("orderid") or "")
        for row in rows
        if row.get("symbol") == gtt.symbol
        and row.get("exchange") == gtt.exchange
        and str(row.get("product") or gtt.product).upper() == gtt.product
    )


__all__ = ["FLAT_NOTE", "flat_on_later_day", "orders_of_leg"]
