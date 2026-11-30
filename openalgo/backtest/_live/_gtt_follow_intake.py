"""What the GTT follower (`_gtt_follow`) takes in from the GTT calls, the order worker and
the session, split from it so each module keeps one job (the lead's ruling N3b-0 (b)): the
journal's GTTs taken back at a start, the session's reads of a leg's units taken as
references, each GTT handed over by its call's confirmation, the GTTs a call holds, the
terms of a modify the broker may hold instead of the journal's, and a fired GTT's child
bound. `FollowerIntake` is a part of `_gtt_follow.GttFollower`, whose
state it changes; its module docstring says what each of these means for a GTT.

Times are UTC nanoseconds, quantities signed whole units. Used by the worker's thread only.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Sequence

from ._carry_start import CarriedReference
from ._gtt_follow_unanswered import carried_place, under_way
from ._gtt_followed import Followed
from ._gtt_outcomes import GttOutcomes
from ._gtt_reads import BookRead, GttReader, LegKey
from ._gtt_units import Reference, References
from ._journal_gtt_rows import GttBinding, GttState, GttTerms
from ._types import Now
from .inbox import Message
from .journal import Journal

#: The journal's note of a fired GTT whose child was bound before the session stopped and
#: whose FIRED a restart writes (`FollowerIntake.restore`).
CHILD_BOUND_NOTE = (
    "its child is order {order_id}, bound before the session stopped: its FIRED written at "
    "the restart"
)


#: The journal's note of a stop GTT place the crash caught under way that the start found
#: fired with its child (`FollowerIntake.bind_child`, `_restart_unanswered`).
UNANSWERED_FIRED_NOTE = (
    "its place reached the broker before the crash, its answer lost, and it fired while no "
    "session ran: its child is order {order_id}, its trigger ID not known"
)


class FollowerIntake:
    """The follower's intake (module docstring), mixed into `_gtt_follow.GttFollower`,
    which holds the reader, the journal, the GTTs followed, their references, the GTTs a
    call holds, whether a read was asked for, when the next read on the clock is due, and
    `observe`, which judges a read."""

    _reader: GttReader
    _journal: Journal
    _followed: dict[int, Followed]
    _outcomes: GttOutcomes
    _references: References
    _held: set[int]
    _unanswered: list[GttBinding]
    _earlier: list[GttBinding]
    _now: Now
    _asked: bool
    _next_read_ns: int
    _book_every_ns: int

    def observe(self, read: BookRead) -> None:
        """Judge `read` (`_gtt_follow.GttFollower.observe`)."""
        raise NotImplementedError

    def restore(
        self,
        carried: Sequence[CarriedReference] = (),
        day: dt.date | None = None,
        carried_seqs: Collection[int] = (),
    ) -> None:
        """Follow every GTT of the journal the broker holds that has not ended, and read
        the book at the first step when there is any (20-positional-live 4.2 step 5). Its
        child is looked for from its last change in the journal (it was placed or modified
        then). One the journal shows triggered with its child bound on trading `day` (the
        session's) fired and was resolved: the process ended between the two writes of
        `bind_child`, so the second is made now (FIRED, `CHILD_BOUND_NOTE`) and it is not
        followed; the restart hands its child to the loop as it does a FIRED one
        (`_session_restore_gtts`), and its child's fills count in the leg's journal
        position (`_restart_fired`). A child bound on an earlier day is no order of
        today's books, so such a GTT is followed and judged by its leg's units, as any GTT
        gone from the book. A GTT has no reference until a settled read shows it resting
        (`_gtt_units`), but a GTT carried from an earlier day by a day-close record
        (`carried`, `_carry_start.carried_references`; the lead's ruling N5a-1 (3)): its
        leg's units read at that close are the leg's reference, with nothing of the
        session's own filled on it then (the order path follows today's orders only), and
        the GTT's own when the close's read confirmed it resting, which is then its last
        resting read too; it is also the reference from before the place of a GTT of the
        leg recorded after it (a place a restart finds under way, `_gtt_send`). One the
        close did not confirm is judged by the first read of the GTT book: resting, it
        takes the leg's reference then; gone, it has none (a MISMATCH), unless the start's
        read of its leg showed exactly the session's units (`held_at_start`). A same-day
        restart gives the references of the day's saves the same way
        (`_restart_references`), each with the session's own units on the leg then
        (`CarriedReference.own`). A carried reference that names other terms the broker may
        hold for its GTT (`CarriedReference.also`: a cut under way when a session stopped
        without its close's record) has its GTT followed by both. A stop GTT of `day` whose
        place the journal shows under way (bound to no trigger ID) is judged by the first
        read of the GTT book too, which is then read at once (`_gtt_follow_unanswered`), and
        so is a stop GTT's place under way of an earlier day that a day-close record carries
        (`carried_seqs`, the journal's GTTs those records bind: `carried_place`); one such a
        read took as gone (TRIGGERED with no trigger ID) is followed as gone from now."""
        gtts = [gtt for gtt in self._journal.open_gtts() if not self._resolved(gtt, day)]
        for gtt in gtts:
            if gtt.trigger_id is not None:
                self._followed[gtt.seq] = Followed(gtt, active_ns=self._last_change(gtt))
            elif gtt.state is GttState.TRIGGERED:
                # A place under way a start took as gone (`_gtt_follow_unanswered`): gone
                # still, its child looked for again from its record on.
                now = self._now()
                self._followed[gtt.seq] = Followed(
                    gtt, active_ns=gtt.recorded_ns, since_ns=now, next_ns=now
                )
        self._unanswered = [gtt for gtt in gtts if under_way(gtt, day)]
        self._earlier = [gtt for gtt in gtts if carried_place(gtt, day, carried_seqs)]
        for reference in carried:
            leg, read_ns = reference.leg, reference.read_ns
            self._references.take(leg, reference.units, reference.own, read_ns)
            followed = self._followed.get(reference.seq)
            if followed is not None and reference.also is not None:
                followed.also = reference.also
            if followed is not None and reference.confirmed:
                self._references.pin(reference.seq, leg)
                followed.active_ns = max(followed.active_ns or 0, read_ns)
            for later in gtts:
                if _leg_of(later) == leg and later.recorded_ns > read_ns:
                    self._references.pin(later.seq, leg)
        self._asked = bool(self._followed or self._unanswered or self._earlier)

    def _resolved(self, gtt: GttBinding, day: dt.date | None) -> bool:
        """Whether `gtt`, triggered in the journal with its child bound on `day`, is
        resolved: its FIRED is written now (`restore`). Raises JournalError when the journal
        cannot be read or written."""
        if day is None or gtt.state is not GttState.TRIGGERED:
            return False
        child = self._journal.gtt_child(gtt.seq)
        if child is None or child.day != day:
            return False
        self._journal.set_gtt_state(
            gtt.seq, GttState.FIRED, note=CHILD_BOUND_NOTE.format(order_id=child.order_id)
        )
        return True

    def _last_change(self, gtt: GttBinding) -> int:
        """When the journal last noted `gtt` placed, resting or being changed (UTC ns),
        before any note that it fired or went from the book: its child came after."""
        changes = [
            at
            for state, _, at in self._journal.gtt_states(gtt.seq)
            if state is not GttState.TRIGGERED
        ]
        return max(changes, default=gtt.recorded_ns)

    def reference(self, leg: LegKey, units: int, read_ns: int) -> bool:
        """Take the session's read of `leg` made at `read_ns` (UTC ns), `units` at the
        broker, as the leg's reference when the leg is settled for it
        (`_own_fills.OwnFills.settled` at `read_ns`: no own order on the leg works now, and
        no own fill on it was heard from `POSITION_BOOK_LAG_S` before the read until now);
        the session's own units on the leg then are the order path's count now
        (`OwnFills.units`). It is the leg's latest reference unless one read later is held
        (`_gtt_follow` module docstring). True when it was taken; a read that is not
        settled is ignored (False): it never becomes a reference. Raises JournalError when
        the unbound intents cannot be read.

        The session gives its start read of the position book and holdings
        (`_broker_units`), made after `OrderPath.restore` at every start (a same-day
        restart included: the day's own fills the order path took back are counted), for
        each leg it may hold a GTT on, and every later settled position-book read of the
        reconciler; it gives each at once after the read, on the worker's thread (through
        the worker's queue, as `ReadGtts` reaches `read_now`), before an order of its own
        on the leg is sent. Without a reference from before its place, a GTT has none
        until a settled read shows it resting (the GTT parts' reads: after its calls, and
        every `GTT_BOOK_EVERY_S` while the market is open): until then its cancel once
        gone from the book is CANCEL_REFUSED and the GTT gone a MISMATCH, and an
        unanswered place with none from before it is UNRESOLVED."""
        own = self._reader.own
        if not own.settled(leg, read_ns):
            return False
        self._references.take(leg, units, own.units(leg), read_ns)
        return True

    def held_at_start(self, leg: LegKey, units: int, read_ns: int) -> None:
        """The start's read of the books, begun at `read_ns` (UTC ns), showed `leg` holding
        `units`, exactly the units the session holds on it (`_gtt_types.LegHeld`,
        `_restart_held`): no GTT of the leg had moved them, by a fill of its child, when
        the read was made. Each GTT of the leg the journal holds open with no reference
        takes that read as its own (`_gtt_units.References.give`): one that went from the
        book, or whose place was under way at the crash, is then judged by its leg's units
        from it, as a GTT with a reference from before its place is (`_gtt_confirm`,
        `_gtt_follow`). Nothing is taken while the session's own fills on the leg may have
        moved since the read (`_own_fills.OwnFills.quiet_since`). Raises JournalError when
        the journal cannot be read."""
        own = self._reader.own
        if not own.quiet_since(leg, read_ns):
            return
        mine = own.units(leg)
        self._references.take(leg, units, mine, read_ns)
        for gtt in self._journal.open_gtts():
            if _leg_of(gtt) == leg and self._references.of(gtt.seq) is None:
                self._references.give(gtt.seq, Reference(units, mine))

    def placing(self, seq: int, leg: LegKey) -> None:
        """GTT `seq`'s place on `leg` is about to be sent: the leg's latest reference is
        the GTT's."""
        self._references.pin(seq, leg)

    def follow(self, gtt: GttBinding, read: BookRead) -> None:
        """Follow `gtt`, which `read` showed resting (a place or modify confirmed): its
        leg's latest reference is its."""
        followed = Followed(gtt, active_ns=read.read_ns)
        self._followed[gtt.seq] = followed
        self._held.discard(gtt.seq)
        self._references.pin(gtt.seq, followed.leg)
        self._next_read_ns = max(self._next_read_ns, read.read_ns + self._book_every_ns)

    def take_over(self, gtt: GttBinding, read: BookRead, also: GttTerms | None = None) -> None:
        """Judge `gtt` by `read` from now: a call's confirmation found it no longer
        resting (fired, gone or ended). Its child, if any, came after it was recorded.
        `also` are the terms of a modify the broker may hold instead of the journal's (the
        replace of a modify that cannot be told): its child is looked for, and its leg's
        units judged, by both."""
        followed = self._followed.setdefault(gtt.seq, Followed(gtt, active_ns=gtt.recorded_ns))
        followed.gtt, followed.also = gtt, also
        self._held.discard(gtt.seq)
        self.observe(read)

    def may_hold(self, seq: int, terms: GttTerms) -> None:
        """The broker may hold `terms` for GTT `seq` instead of the journal's (a modify that
        cannot be told whose cancel to place it again was refused): its child is looked
        for, and its leg's units judged, by both (`take_over`'s `also`)."""
        followed = self._followed.get(seq)
        if followed is not None:
            followed.also = terms

    def answer_when_resolved(self, seq: int, answer: Message) -> bool:
        """Post `answer`, the answer to a modify of GTT `seq` that may have reached the
        broker before the GTT fired or went (`_gtt_send`), right after the follower posts
        what it found of the GTT: the loop takes the finding first, so the kernel follows
        the child on the terms it fired on, the modify's or the old (the review of unit
        N5d, round 5, finding 3). False when the follower does not follow the GTT as fired
        or gone: the caller posts the answer now."""
        followed = self._followed.get(seq)
        if followed is None or followed.since_ns is None:
            return False
        self._outcomes.after(seq, answer)
        return True

    def forget(self, seq: int) -> None:
        """Stop following GTT `seq` (its cancel was confirmed, or its place was not
        made), its reference with it."""
        self._followed.pop(seq, None)
        self._held.discard(seq)
        self._references.drop(seq)

    def hold(self, seq: int) -> None:
        """A call of GTT `seq` is pending: its confirmation judges it, not the follower."""
        self._held.add(seq)

    def release(self, seq: int) -> None:
        """GTT `seq`'s call was answered: the follower judges it again."""
        self._held.discard(seq)

    def last_active(self, seq: int) -> int | None:
        """When the last read that showed GTT `seq` resting began (UTC ns), or None."""
        followed = self._followed.get(seq)
        return None if followed is None else followed.active_ns

    def bind_child(self, seq: int, order_id: str, kernel_order: int) -> None:
        """Bind the child the follower found for GTT `seq` as the kernel's order
        `kernel_order`, and note the GTT fired (`inbox`'s `BindGttChild`). A GTT the journal
        shows fired with this child bound already (a same-day restart's, bound before the
        session stopped: `_session_restore_gtts`) is left as it is. One bound to no trigger
        ID is a place the crash caught under way that the start found fired with this child
        (`_restart_unanswered`): its child is bound and it is noted fired in one write
        (`Journal.fire_unanswered`). Raises JournalError as `Journal.bind_gtt_child` does."""
        gtt = self._journal.gtt(seq)
        if gtt is not None and gtt.trigger_id is None:
            note = UNANSWERED_FIRED_NOTE.format(order_id=order_id)
            self._journal.fire_unanswered(seq, order_id, kernel_order, note=note)
            return
        self._journal.bind_gtt_child(seq, order_id, kernel_order)
        gtt = self._journal.gtt(seq)
        if gtt is not None and gtt.state is GttState.FIRED:
            return
        self._journal.set_gtt_state(seq, GttState.FIRED, note=f"its child is order {order_id}")


def _leg_of(gtt: GttBinding) -> LegKey:
    return gtt.symbol, gtt.exchange, gtt.product


__all__ = ["CHILD_BOUND_NOTE", "UNANSWERED_FIRED_NOTE", "FollowerIntake"]
