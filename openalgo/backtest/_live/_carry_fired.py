"""Whether a stop GTT of a session that stopped without its day-close record may have fired
since, by the broker's books at the next start (20-positional-live 3.3 and 4.3; the lead's
rulings N5c-2 and N5c-3 (d)): the judgement `_carry_unrecorded` makes before it takes what
the books show closed as settled by hand.

A stop GTT the save holds may have fired when the GTT book read at the start shows it gone
or triggered (a book of active GTTs only shows a GTT that fired as gone, as one cancelled
by hand) and the leg's units at the broker have moved by exactly its units on its side
from the save's reference of them (`_session_saved`: the leg's latest settled
reconciliation read before the save): the rule of 3.3 by which any carried stop GTT gone
from the book is taken as fired. Such a strategy is not taken as settled by hand: its
session is rebuilt and continued as from a record, and the GTT is followed as a record's
is (a fire on a day no session ran is recorded at the child's limit, flagged
`price_unverified` and `missed_day`). With no such reference the books cannot tell a GTT
that fired from one cancelled by hand, and N5a's rule stands: what the books show closed
was settled by hand. The rebuild applies the fire of each such GTT whose child no journal
binds (`fired_by_fall`, the lead's ruling N5d-1: `_carry_rebuild_gtts`), its fill flagged
`price_unverified`, and `missed_day` too when a trading day was missed (`fired_after_save`).
A stop GTT whose cut of its units was under way at the stop (`_carry_rebuild_gtts`) may hold
the cut's units at the broker instead of the journal's (or those before the cut, once the
journal wrote the cut's): a move by exactly either is its fire, by those units (the lead's
ruling 3 of 2026-11-30); nothing else is.

Quantities are signed whole units. Run by the main thread at the start.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from typing import Any

from ..calendar import Calendar
from ._carry_books import BookReads, books_of
from ._carry_start import REFERENCES_KEY
from ._gtt_book import Seen, gtt_rows, seen_of
from ._gtt_types import MISSED_DAY, PRICE_UNVERIFIED
from ._preflight_carry import missed_days
from ._types import Purpose
from .journal import Journal

#: What a GTT book's row says of a GTT that may have fired.
_MAY_HAVE_FIRED = frozenset({Seen.GONE, Seen.TRIGGERED})


def may_have_fired(held: Any, books: BookReads, journal: Journal) -> bool:
    """Whether a stop GTT of `held` (a `_carry_unrecorded.Unrecorded` with a save) may have
    fired by `books` (a `_carry_books.BookReads`), against the save's reference read
    through `journal` (module docstring). Raises JournalError when the journal cannot be
    read."""
    if held.save_day is None:
        return False
    return bool(fired_by_fall(held.name, held.save_day, held.gtts, books, journal))


def fired_by_fall(
    name: str,
    save_day: Any,
    gtts: Iterable[Any],
    books: BookReads | None,
    journal: Journal,
    other_units: Mapping[int, int] | None = None,
) -> dict[int, int]:
    """The journal's stop GTTs of `gtts` that may have fired by `books` (module
    docstring), by `seq`, with the units each fired by: gone or triggered in the GTT book,
    the leg moved by exactly the GTT's units on its side, or by its `other_units` (by
    `seq`: a cut under way), from strategy `name`'s save of `save_day`'s settled reference.
    None of them with no books or with any of them unread. Raises JournalError when the
    journal cannot be read."""
    if books is None:
        return {}
    read = (books.gttbook, books.positionbook, books.orderbook, books.tradebook)
    if any(book is None for book in read):
        return {}
    rows = gtt_rows(books.gttbook)
    saved = journal.rms_state(name, day=save_day) or {}
    references = saved.get(REFERENCES_KEY) or []
    if rows is None or len(references) != 1 or not references[0].get("settled"):
        return {}
    reference = references[0]
    fired = {}
    for gtt in gtts:
        if gtt.purpose is not Purpose.STOP or gtt.trigger_id is None:
            continue
        if seen_of(rows, gtt.trigger_id) not in _MAY_HAVE_FIRED:
            continue
        others = (
            () if other_units is None or gtt.seq not in other_units else (other_units[gtt.seq],)
        )
        for units in (gtt.terms.quantity, *others):
            if _moved_by(gtt, units, reference, books):
                fired[gtt.seq] = units
                break
    return fired


def _moved_by(gtt: Any, units: int, reference: Mapping[str, Any], books: BookReads) -> bool:
    """Whether the books show `gtt`'s leg moved from `reference` by exactly `units` on its
    side (a SELL lowers the units, a BUY raises them)."""
    leg = (reference["symbol"], reference["exchange"], reference["product"])
    if leg != (gtt.symbol, gtt.exchange, gtt.product):
        return False
    found = books_of(books, leg)
    if found.units is None:
        return False
    signed = units if gtt.terms.side == "BUY" else -units
    return found.units == int(reference["units"]) + signed


def fired_after_save(
    spec: Any,
    journal: Journal,
    days: tuple[dt.date, dt.date],
    rows: Mapping[int, Any],
    books: BookReads | None,
    calendar: Calendar,
    other_units: Mapping[int, int] | None = None,
) -> tuple[dict[int, int], tuple[str, ...]]:
    """For the rebuild of strategy `spec`'s session of the first of `days` at the start of
    the second (module docstring): the journal's stop GTTs of its save (`rows`) that fired
    after the save by the leg's fall in the start's `books`, with the units each fired by
    (`fired_by_fall`, given each cut under way's `other_units`), and the flags their fills
    carry: `price_unverified`, and `missed_day` when a trading day between the two was
    missed. Raises JournalError when the journal cannot be read."""
    day, today = days
    fell = fired_by_fall(spec.name, day, rows.values(), books, journal, other_units)
    missed = missed_days(spec.exchange, day, today, calendar)
    return fell, (PRICE_UNVERIFIED, MISSED_DAY) if missed else (PRICE_UNVERIFIED,)


__all__ = ["fired_after_save", "fired_by_fall", "may_have_fired"]
