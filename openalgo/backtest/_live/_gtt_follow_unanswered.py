"""A GTT place a crash caught under way, judged by a same-day restart's first read of the GTT
book (20-positional-live 3.1 "Unanswered calls", 3.3; the review of unit N5d, round 4,
finding 1), a part of the GTT follower (`_gtt_follow`) split from it so each module keeps
one job.

The journal records a place before its call (REQUESTED) and binds it to the broker's trigger
ID with the answer, so a crash after the call reached the broker and before its answer
leaves a GTT at the broker that the journal knows by no trigger ID, and a GTT so placed (a
leg's stop, or a strategy's `validity="gtt"` entry) may fire while no session runs. The
order worker settles such a place once the restart hands it (`_gtt_send`), but a GTT that
fired is only one that may be it there (UNRESOLVED: the strategy's entries locked, and the
child's fill taken as another order's trade). The start's first read of the GTT book, made
before the restart judges the leg, tells it first, for each GTT of the session's day whose
place the journal shows under way (`settle_unanswered`):

- **A triggered row of its shape** (its symbol, exchange, product, side, trigger and units;
  held by no GTT of the journal; of its strategy when the row names one, as the sandbox's
  does), the only row of its shape, with no row on its instrument that cannot be read: the
  place reached the broker and fired. It is bound to that trigger ID and followed from its
  record, so this read judges it as any GTT that fired while no session ran
  (`_restart_fired`, the lead's ruling N5d-6): its child, named by the sandbox's row or
  looked for in the order book, is the leg's exit, or the entry's fill.
- **No row of its shape at all, on a book that lists active GTTs only** as far as the read
  shows (no row of any GTT that ended, fired or not: a book that keeps them would list this
  one triggered had it fired, so there its absence says the place never landed, and the
  settle decides as before), with no row on its instrument that cannot be read: the order
  book's orders of its child's shape
  placed since its record are looked for (`_gtt_child.child_candidates`), and exactly one, or
  the one of several of the child's very shape (`_gtt_child.exact_child`), is posted for the
  start's judgement (`PlaceFired`), which takes it as the child only when the leg moved by
  exactly the GTT's units on its side, or when it works unfilled with that very shape
  (`_restart_unanswered`); an order of the user's of that shape is no child of it otherwise.
- **Anything else** (a resting row of its shape, several rows, one that cannot be read, an
  order book not read, or no single order of the child's shape): nothing here; the settle
  decides as before.

A leg's stop GTT place under way of an earlier day that a day-close record carries
(`carried_place`; the place a same-day restart could not tell, kept in its close's record)
is judged by that first read too, by the rule of `_gtt_flat` (the lead's ruling 9 of
2026-11-30): with no resting row of its shape and no row on its instrument that cannot be
read, while the read shows the account holding none of its leg, it is taken as gone
(`_take_gone`: noted TRIGGERED in the journal with no trigger ID,
`Journal.take_unanswered_gone`, IN_FLIGHT posted, so the start resumes the leg in flight)
and followed as a GTT gone from the book: its child looked for in today's
order book, then closed as fired with no child found when no order of the leg is there.
Otherwise the restart hands its settle as before (`_carry_restore.settle_place`).

Only the first read that succeeds judges these places: the restart hands their settles
after it. Times are UTC nanoseconds. Used by the worker's thread only.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass

from ._gtt_book import GttRow, Seen
from ._gtt_child import child_candidates, exact_child
from ._gtt_flat import flat_on_later_day
from ._gtt_followed import Followed
from ._gtt_outcomes import GttOutcomes
from ._gtt_reads import BookRead, GttReader
from ._gtt_types import GttEvent, PlaceFired
from ._journal_gtt_rows import GttBinding, GttState
from ._types import LOGGER_NAME, Purpose
from .inbox import Message
from .journal import Journal

logger = logging.getLogger(LOGGER_NAME)

#: The journal's note of a carried place of an earlier day taken as gone (module docstring).
TAKEN_GONE_NOTE = (
    "its place was under way when an earlier day's session stopped, and the first read "
    "today shows no GTT of its shape resting and none of its leg held: judged as gone"
)


def under_way(gtt: GttBinding, day: dt.date | None) -> bool:
    """Whether `gtt` is a GTT of trading `day` whose place the journal shows under way:
    REQUESTED and bound to no trigger ID (module docstring), a leg's stop or a strategy's
    GTT entry."""
    return (
        day is not None
        and gtt.day == day
        and gtt.state is GttState.REQUESTED
        and gtt.trigger_id is None
    )


def carried_place(gtt: GttBinding, day: dt.date | None, carried_seqs: Collection[int]) -> bool:
    """Whether `gtt` is a leg's stop GTT of a day before `day` whose place the journal
    shows under way (REQUESTED, bound to no trigger ID) and that a day-close record carries
    (`carried_seqs`; module docstring)."""
    return (
        day is not None
        and gtt.day < day
        and gtt.seq in carried_seqs
        and gtt.purpose is Purpose.STOP
        and gtt.state is GttState.REQUESTED
        and gtt.trigger_id is None
    )


@dataclass(frozen=True)
class ShapeSeen:
    """What a read of the GTT book shows of a place under way (module docstring): the
    trigger ID of the one triggered row of its shape (`fired`, "" for none), and whether no
    row of its shape is in it while it lists active GTTs only (`absent`); neither when the
    read cannot tell."""

    fired: str = ""
    absent: bool = False


def shape_seen(
    gtt: GttBinding,
    rows: Mapping[str, GttRow],
    bound: Callable[[str], bool],
    *,
    resting: bool = False,
) -> ShapeSeen:
    """What `rows`, a read of the GTT book that succeeded, show of `gtt`'s place under way
    (module docstring); `bound(trigger_id)` is True for a GTT the journal holds. With
    `resting`, only a resting row of its shape counts, on either book shape (a carried place
    of an earlier day: what rows of it ended says nothing of the leg held today), so
    `absent` says no GTT of its shape rests."""
    shaped, unread = [], False
    # A row of a GTT that ended (any GTT's): this book keeps ended GTTs.
    history = not resting and any(
        not row.seen.rests and row.seen is not Seen.UNREADABLE for row in rows.values()
    )
    for row in rows.values():
        if bound(row.trigger_id):
            continue
        if row.seen is Seen.UNREADABLE:
            unread = unread or (
                row.symbol in ("", gtt.symbol) and row.exchange in ("", gtt.exchange)
            )
        elif (
            row.has_shape(gtt.symbol, gtt.exchange, gtt.product, gtt.terms)
            and row.strategy in ("", gtt.strategy)
            and (row.seen.rests or not resting)
        ):
            shaped.append(row)
    if unread:
        return ShapeSeen()
    if not shaped:
        return ShapeSeen(absent=not history)
    if len(shaped) == 1 and shaped[0].seen is Seen.TRIGGERED:
        return ShapeSeen(fired=shaped[0].trigger_id)
    return ShapeSeen()


class UnansweredPlaces:
    """The follower's judgement of the GTT places under way at a restart (module
    docstring), mixed into `_gtt_follow.GttFollower`, which holds the reader, the journal,
    the GTTs followed, the places under way its restore found (`_unanswered`, and the
    carried ones of earlier days, `_earlier`), the outcomes it posts (`_outcomes`), and
    `post`, which puts a message on the loop's inbox, and `taken`."""

    _reader: GttReader
    _journal: Journal
    _post: Callable[[Message], None]
    _followed: dict[int, Followed]
    _outcomes: GttOutcomes
    _unanswered: list[GttBinding]
    _earlier: list[GttBinding]

    def taken(self, order_id: str) -> bool:
        """Whether an order is the session's own or another GTT's child."""
        raise NotImplementedError

    def settle_unanswered(self, read: BookRead) -> None:
        """Judge each place under way by `read`, the first read of the GTT book that
        succeeded (module docstring): bind and follow one that fired, post the one child
        of one absent, and take as gone a carried place of an earlier day whose leg the
        read shows flat. Raises JournalError when the journal cannot be read or written."""
        rows = read.rows
        if rows is None:
            return
        earlier, self._earlier = self._earlier, []
        for place in earlier:
            seen = shape_seen(place, rows, self._bound_trigger, resting=True)
            if seen.absent and flat_on_later_day(place, None, read):
                self._take_gone(place, read.read_ns)
        places, self._unanswered = self._unanswered, []
        for place in places:
            gtt = self._journal.gtt(place.seq)
            if gtt is None or not under_way(gtt, gtt.day):
                continue
            seen = shape_seen(gtt, rows, self._bound_trigger)
            if seen.fired:
                self._bind_fired(gtt, seen.fired)
            elif seen.absent:
                self._child_of_absent(gtt)

    def _take_gone(self, gtt: GttBinding, read_ns: int) -> None:
        """Take carried place `gtt` as gone from the book at `read_ns` (module docstring):
        noted TRIGGERED, IN_FLIGHT posted, its child looked for from its record on."""
        self._journal.take_unanswered_gone(gtt.seq, note=TAKEN_GONE_NOTE)
        taken = dataclasses.replace(gtt, state=GttState.TRIGGERED)
        followed = Followed(taken, active_ns=gtt.recorded_ns, since_ns=read_ns, next_ns=read_ns)
        self._followed[gtt.seq] = followed
        logger.info("GTT %d of %s: %s", gtt.seq, gtt.strategy, TAKEN_GONE_NOTE)
        self._outcomes.post(followed, GttEvent.IN_FLIGHT, message=TAKEN_GONE_NOTE)

    def _bind_fired(self, gtt: GttBinding, trigger_id: str) -> None:
        """Bind `gtt` to the triggered row of its shape and follow it from its record: the
        read that found it judges it fired (module docstring)."""
        self._journal.bind_gtt(gtt.seq, trigger_id)
        bound = self._journal.gtt(gtt.seq)
        if bound is None:
            return
        self._followed[gtt.seq] = Followed(bound, active_ns=bound.recorded_ns)
        logger.info(
            "GTT %d of %s: its place was under way at the crash and GTT %s of its shape "
            "fired: bound to it",
            gtt.seq,
            gtt.strategy,
            trigger_id,
        )

    def _child_of_absent(self, gtt: GttBinding) -> None:
        """Post the one order of `gtt`'s child's shape placed since its record, when the
        order book holds exactly one (module docstring)."""
        rows = self._reader.order_rows()
        if rows is None:
            return
        found = child_candidates(gtt, rows, since_ns=gtt.recorded_ns, taken=self.taken)
        child = found.child or exact_child(gtt, rows, found)
        if child is None:
            return
        logger.info(
            "GTT %d of %s: its place was under way at the crash, the GTT book shows none of "
            "its shape and order %s has its child's shape: posted for the start's judgement",
            gtt.seq,
            gtt.strategy,
            child,
        )
        self._post(PlaceFired(gtt.seq, child))

    def _bound_trigger(self, trigger_id: str) -> bool:
        return self._journal.gtt_by_trigger(trigger_id) is not None


__all__ = [
    "TAKEN_GONE_NOTE",
    "ShapeSeen",
    "UnansweredPlaces",
    "carried_place",
    "shape_seen",
    "under_way",
]
