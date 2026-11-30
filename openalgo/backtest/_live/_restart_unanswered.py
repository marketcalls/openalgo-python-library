"""A GTT place a crash caught under way that fired while no session ran, judged at a same-day
restart (20-positional-live 3.1 "Unanswered calls", 3.3, 7.2 and 7.3; the review of unit
N5d, round 4, finding 1), beside `_restart_fired`, split from it so each module keeps one job.

The order worker's first read of the GTT book at the start judges each GTT of the day whose
place the journal shows under way, a leg's stop or a strategy's `validity="gtt"` entry
(`_gtt_follow_unanswered`). One a triggered row of its shape shows fired is bound to that row
and judged as any GTT that fired while no session ran (`_restart_fired`). For one no row of
its shape shows, as on a book of active GTTs only, the worker posts the one order of its
child's shape placed since its record (`PlaceFired`): that order may be its child, or an
order of the user's of that shape, a sale by hand among them. The start takes it as the
child (`fired_places`) only when the leg moved on the GTT's side by exactly the units that
order filled by the start's books (`_restart_fired.child_fills`; at most the GTT's units,
and some: a child cancelled or still working with nothing filled explains no fall, the
review of unit N5d, round 5, finding 1; the GTT's units when the books do not show the
order at all), or when it works unfilled with the very shape of the child (a LIMIT for the
GTT's units at its limit price: the GTT fired on a gap through its limit, the review of
unit N5d, round 6, lows 4 and 5; the lead's rulings 4 and 5 of 2026-11-30), which the
session then follows as the child it is: its fill the exit or, unfilled after a base bar,
the kernel's exit of what it left through the exit guard (`_session_fills`), and while the
account holds fewer units than it would sell (a sale by hand meanwhile, which stays a
mismatch that locks entries) it is cancelled as a safe correction
(`_reconcile_children`). Otherwise the move must be the child's: the broker's units as
the books show them (for CNC
with the user's own units beside the strategy's, which make the move other than the
child's) against the journal position, for a strategy alone on its instrument: the order is
then the session's own, the move resumes the
leg, and the restart settles the GTT fired with that child (`_session_restore_gtts`), whose
fills the order path follows as the leg's exit or the entry's fill; the journal binds the
child and ends the GTT fired when the kernel follows it (`Journal.fire_unanswered`), so a
later restart of the day finds it settled. Anything else is settled as an unanswered place,
as before (`_gtt_send`).

Quantities are signed whole units. Run by the main thread at the start.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ._gtt_child import LIMIT
from ._gtt_follow_unanswered import under_way
from ._gtt_types import PlaceFired
from ._reconcile_rules import LegBooks
from ._restart_fired import child_fills
from ._session_restore_gtts import journal_rows
from .inbox import Envelope

#: Half a paisa: two prices closer than it are the same price.
_PAISA = 0.005


@dataclass(frozen=True)
class FiredPlace:
    """A GTT place under way at the crash that the start found fired (module docstring): the
    journal's GTT `seq`, its child `order_id`, and the signed `move` its child's fill makes
    in the leg's units (a SELL lowers them, a BUY raises them)."""

    seq: int
    order_id: str
    move: int


def fired_places(
    saved: Any,
    journal: Any,
    day: dt.date,
    name: str,
    deferred: Iterable[Envelope],
    figures: tuple[int, int],
    books: LegBooks,
) -> tuple[FiredPlace, ...]:
    """The GTT places of strategy `name`'s save of trading `day` (`saved`, a
    `_session_saved.Saved`), read through `journal`, that the start found fired (module
    docstring): those the order worker posted among `deferred`, when the leg's `figures`
    (its journal position, the broker's units as the books show them) differ by exactly the
    move of what the posted order filled in its leg's `books`. Raises JournalError when the
    journal cannot be read."""
    posted = {
        envelope.message.seq: envelope.message.order_id
        for envelope in deferred
        if isinstance(envelope.message, PlaceFired)
    }
    if not posted:
        return ()
    journal_units, broker_units = figures
    found = []
    for row in journal_rows(journal, name, day, saved.bindings).values():
        order_id = posted.get(row.seq)
        if order_id is None or not under_way(row, day):
            continue
        known = child_fills(books, order_id)
        units = row.terms.quantity if known is None else min(row.terms.quantity, known)
        move = units if row.terms.side == "BUY" else -units
        if units and broker_units - journal_units == move:
            found.append(FiredPlace(row.seq, order_id, move))
        elif not units and _child_working(books, order_id, row):
            found.append(FiredPlace(row.seq, order_id, 0))
    return tuple(found)


def _child_working(books: LegBooks, order_id: str, gtt: Any) -> bool:
    """Whether order `order_id` works unfilled in the start's order book of its leg
    (`books`) with the very shape of the child of the journal's GTT `gtt`: a LIMIT for the
    GTT's units at the GTT's limit price (module docstring)."""
    row = books.row(order_id)
    if row is None or not row.working or row.price_type.upper() != LIMIT:
        return False
    return row.quantity == gtt.terms.quantity and abs(row.price - gtt.terms.limit_price) < _PAISA


__all__ = ["FiredPlace", "fired_places"]
