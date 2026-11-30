"""A CNC or NRML leg whose GTT fired, or went from the GTT book, while no session of the day
ran, judged at a same-day restart (20-positional-live 3.3 and 7.3; the lead's ruling N5d-6),
split from `_restart_books` so each module keeps one job.

A stop GTT that fires while the process is down is a normal event: its child sells the
leg's units at the broker, and the restart finds the leg fallen by them. The start's read
of the GTT book (made by the order worker's GTT follower during the start's book reads, its
findings posted with them: `_restart_reads.StartBooks.deferred`) shows each GTT of the
saved state that fired or went from the book (an `IN_FLIGHT` finding, `fired_seqs`): a fall
of the leg toward a GTT's move, by at most its units on its side (`fired_moves`), is the
GTT firing, and the leg resumes (`fired_verdict`). A GTT whose child the read found (its
TRIGGERED finding, `found_children`) moves the leg by what that child filled by the start's
books, not by the GTT's units (`child_fills`; the review of unit N5d, round 5, finding 1):
a child the order book shows cancelled, or still working, with nothing filled explains no
fall, so a leg sold by hand meanwhile is a mismatch, and no exit follows the child for
units the account no longer holds. A child the books do not show at all (a book that lags)
moves the leg by the GTT's units, as before. The GTT follower then decides it as it
does a GTT that fires during a session: its child found in the order book (or named by the
sandbox's book) is bound as the leg's exit and its fills applied at their prices; with no
child found, a fall by exactly the GTT's units from a settled reference is applied at the
trade book's price or the GTT's limit, flagged `price_unverified`
(`_gtt_follow`, `_session_gtts`); anything else is a mismatch that locks the strategy's
entries and exits nothing. The leg is in flight for the reconciler meanwhile.

A GTT at the broker at the save that the follower resolved before the session stopped (the
journal's FIRED: its child bound, or missed) moved the leg after the save: its child's fills
(or, missed, its units) count in the leg's journal position (`saved_gtts`; the restart then
hands the loop that finding, `_session_restore_gtts`). One the save holds fired already
(Triggered, or its child filled) moved the saved position itself and counts no more. The
day's GTT children the journal binds are the session's own orders.

A strategy's GTT entry of the save that the start found fired or gone (`unseen_entry`; the
review of unit N5d, round 2) may have filled units the account no longer holds: sold by
hand before the restart, its child's fill makes the books agree with the journal, and the
leg would resume with nothing to tell. Unless the broker's units show its whole move, the
leg resumes awaiting a read (`Reconciler.entry_fired_at_start`): the GTT follower decides
the GTT first (the leg is in flight meanwhile), and the place of the stop GTT the kernel
makes for the child's fill waits for a comparison of a fresh read, which agrees with it,
or guards the leg, holding the place, when the account holds fewer units.

Any other fall of a CNC or NRML leg whose stop is a GTT is a reconciliation mismatch (7.3),
never a refusal of the start: the strategy's entries are locked from the start, an alert
names the figures, nothing is exited (`Reconciler.differs_at_start`), and the exit guard
holds every move of its stop GTT for units the books do not show
(`_reconcile_guard_gtt`). A leg whose stop is a day stop order
(`positional_stops="rearm_daily"`) that the books show flat refuses the start as an MIS leg
does (`fired_verdict`). The trade book's trades of the child, an order the journal does not
know yet, are never adopted as another order's: the fired GTT explains the fall first.

Quantities are signed whole units. Run by the main thread at the start.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._gtt_types import GttEvent, GttNews, GttOutcome
from ._journal_gtt_rows import GttState
from ._reconcile_rules import Kind, LegBooks, RestartKind
from ._session_restore_gtts import AT_VENUE_STATES as AT_VENUE
from ._session_restore_gtts import journal_rows
from ._types import OrderStatus
from .inbox import Envelope


def fired_seqs(deferred: Iterable[Envelope]) -> frozenset[int]:
    """The journal's GTTs (their `seq`) the start's read of the GTT book found fired or
    gone, among what the order worker posted during the start's reads (`deferred`)."""
    return frozenset(
        envelope.message.news.seq
        for envelope in deferred
        if isinstance(envelope.message, GttNews)
        and isinstance(envelope.message.news, GttOutcome)
        and envelope.message.news.event is GttEvent.IN_FLIGHT
    )


#: The role of a strategy's GTT order among the kernel's saved GTTs ("stop" a leg's stop).
ENTRY_ROLE = "order"


def found_children(deferred: Iterable[Envelope]) -> dict[int, str]:
    """The broker order ID of the child the start's read found for each of the journal's
    GTTs (by `seq`), from the order worker's TRIGGERED findings among what it posted during
    the start's reads (`deferred`)."""
    return {
        envelope.message.news.seq: envelope.message.news.order_id
        for envelope in deferred
        if isinstance(envelope.message, GttNews)
        and isinstance(envelope.message.news, GttOutcome)
        and envelope.message.news.event is GttEvent.TRIGGERED
        and envelope.message.news.order_id
    }


def child_fills(books: LegBooks, order_id: str) -> int | None:
    """The units the child order `order_id` of a fired GTT filled by the start's `books` of
    its leg (module docstring): its trades in the trade book, or all its units when the
    order book shows it complete; None when neither book shows it (what it filled is not
    known)."""
    filled = books.fills(order_id)[0]
    row = books.row(order_id)
    if row is None:
        return filled or None
    if row.status is OrderStatus.COMPLETE:
        filled = max(filled, row.quantity)
    return filled


def fired_moves(
    gtts: Sequence[Mapping[str, Any]],
    seqs: Mapping[int, int],
    fired: frozenset[int],
    filled: Mapping[int, int],
) -> frozenset[int]:
    """The signed moves the GTTs of a saved or carried state (`gtts`, the kernel's state
    rows) make in their leg's units by firing, of those bound (`seqs`: kernel id to the
    journal's GTT) to a GTT the start found fired or gone (`fired`): a SELL lowers the
    units, a BUY raises them. A GTT whose child was found moves them by the units the
    books show that child filled (`filled`, by the journal's `seq`; at most the GTT's),
    none when it filled none (module docstring)."""
    return frozenset(_each_move(gtts, seqs, fired, filled))


def _each_move(
    gtts: Sequence[Mapping[str, Any]],
    seqs: Mapping[int, int],
    fired: frozenset[int],
    filled: Mapping[int, int],
) -> Iterator[int]:
    """The signed move of each GTT of `gtts` that `fired_moves` counts, one per GTT that
    moves its leg."""
    for gtt in gtts:
        seq = seqs.get(int(gtt["gtt"]))
        if seq not in fired:
            continue
        units = round(float(gtt["terms"]["units"]))
        units = min(units, filled[seq]) if seq in filled else units
        if units:
            yield units if gtt["terms"]["side"] == "BUY" else -units


@dataclass(frozen=True)
class SavedGtts:
    """What a CNC or NRML strategy's GTTs tell a same-day restart (module docstring):
    `moves`, the signed moves of the save's GTTs the start's read found fired or gone;
    `fallen`, the signed units the save's GTTs the journal shows fired since the save moved
    the leg (each bound child's fills, by the journal's last word of it or the trade book,
    whichever says more; a child missed, the GTT's units); `children`, the broker order IDs
    of the day's GTT children the journal binds: the session's own orders, whose trades are
    never another order's; `entries`, the move of each of the strategy's GTT entries among
    them."""

    moves: frozenset[int]
    fallen: int
    children: frozenset[str]
    entries: tuple[int, ...] = ()


def saved_gtts(
    saved: Any, journal: Any, day: dt.date, name: str, books: LegBooks, deferred: Iterable[Envelope]
) -> SavedGtts:
    """`SavedGtts` of strategy `name`'s save of trading `day` (`saved`, a
    `_session_saved.Saved`), read through `journal`, against its instrument's `books` and
    what the order worker posted during the start's reads (`deferred`). Raises JournalError
    when the journal cannot be read."""
    rows = journal_rows(journal, name, day, saved.bindings)
    seqs = {gtt_id: row.seq for gtt_id, row in rows.items()}
    moves = saved_moves(saved, seqs, deferred, books)
    gtts = saved.live_state.get("gtts") or []
    entry_gtts = [gtt for gtt in gtts if gtt.get("role") == ENTRY_ROLE]
    entries = tuple(_each_move(entry_gtts, seqs, fired_seqs(deferred), {}))
    children = set()
    for row in journal.day_gtts(name, day=day):
        child = journal.gtt_child(row.seq)
        if child is not None:
            children.add(child.order_id)
    fallen = 0
    for gtt in gtts:
        row = rows.get(int(gtt["gtt"]))
        # Only a GTT at the broker at the save fired after it: one the save holds fired
        # (Triggered, or its child filled) moved the saved position already.
        if row is None or row.state is not GttState.FIRED or gtt.get("status") not in AT_VENUE:
            continue
        units = _fired_units(journal, row, books)
        fallen += units if row.terms.side == "BUY" else -units
    return SavedGtts(moves, fallen, frozenset(children), entries)


def _fired_units(journal: Any, row: Any, books: LegBooks) -> int:
    """The units GTT `row` (the journal's, FIRED) moved its leg by: its bound child's fills
    by the journal's last word or the trade book, whichever says more, or its units when
    its child was missed (the follower applied the leg's fall by them)."""
    child = journal.gtt_child(row.seq)
    if child is None:
        return row.terms.quantity
    last = journal.last_update(child.order_id, day=child.day)
    return max(0 if last is None else last.filled_quantity, books.fills(child.order_id)[0])


def saved_moves(
    saved: Any, seqs: Mapping[int, int], deferred: Iterable[Envelope], books: LegBooks
) -> frozenset[int]:
    """The moves of `saved`'s GTTs (a `_session_saved.Saved` of today) by firing, of those
    the start found fired or gone (module docstring), each whose child the start found by
    what that child filled in its leg's `books`. `seqs` binds each kernel GTT to the
    journal's GTT: the save's bindings, and for a GTT whose place was under way at the save
    (none bound yet) the journal's GTT of the day with its kernel id
    (`_session_restore_gtts.journal_rows`), which the place recorded before it was sent."""
    gtts = saved.live_state.get("gtts") or []
    filled = {}
    for seq, order_id in found_children(deferred).items():
        units = child_fills(books, order_id)
        if units is not None:
            filled[seq] = units
    return fired_moves(gtts, seqs, fired_seqs(deferred), filled)


def fired_verdict(
    journal_units: int,
    broker_units: int,
    judged: tuple[RestartKind, Kind],
    moves: frozenset[int],
    *,
    stop_gtt: bool,
) -> tuple[RestartKind, Kind]:
    """How a CNC or NRML leg of a same-day restart resumes (module docstring): `judged` is
    what the restart rules found of its `journal_units` against the `broker_units`,
    `moves` its GTTs' moves by firing that the start found fired or gone (`saved_moves`).
    A difference toward a move, by at most its units, resumes the leg; an unexplained fall
    of a leg whose stop is a GTT (`stop_gtt`) is a mismatch (`RestartKind.DIFFERS`), never
    a refusal. A leg whose stop is a day stop order (`positional_stops="rearm_daily"`)
    keeps the refusal of one the books show flat (`RestartKind.UNEXPLAINED_FLAT`), as an
    MIS leg does (16-session-design 5.5): its stop works at the broker, and the exit guard
    lets a trail of a working stop order go for its units."""
    verdict, kind = judged
    if verdict is RestartKind.RESUME:
        return judged
    difference = broker_units - journal_units
    if any(_toward(difference, move) for move in moves):
        return RestartKind.RESUME, Kind.AGREE
    if verdict is RestartKind.UNEXPLAINED_FLAT and stop_gtt:
        return RestartKind.DIFFERS, kind
    return judged


def unseen_entry(journal_units: int, broker_units: int, entries: Iterable[int]) -> bool:
    """Whether a CNC or NRML leg a same-day restart resumes awaits a read (module
    docstring): `entries`, the signed moves of its GTT entries the start found fired or
    gone, are not all in the `broker_units` against its `journal_units` (for an
    instrument several strategies share, the members' moves, their sum and the broker's
    net)."""
    moves = list(entries)
    return bool(moves) and broker_units - journal_units != sum(moves)


def _toward(difference: int, move: int) -> bool:
    """Whether a leg's `difference` is part or all of a GTT's `move`, on its side."""
    return difference * move > 0 and abs(difference) <= abs(move)


__all__ = [
    "ENTRY_ROLE",
    "SavedGtts",
    "child_fills",
    "fired_moves",
    "fired_seqs",
    "fired_verdict",
    "found_children",
    "saved_gtts",
    "saved_moves",
    "unseen_entry",
]
