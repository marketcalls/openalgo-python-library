"""How the GTT follower (`_gtt_follow`) posts what it found of a GTT, split from it so each
module keeps one job (20-positional-live 3.2, 3.3; the lead's ruling N3a-2): each finding
a typed outcome (`_gtt_types.GttOutcome`, as `inbox.GttNews`), the journal noted first.
Triggered (its child found), its child missed (the position's move applied at the trade
book's price, or at the limit of the terms it fired on flagged `price_unverified`, and
`missed_day` when it fired on a trading day no session ran, 20-positional-live 4.3; the
limit the GTT book's triggered row shows, or, with no row read, that of the journal's
terms, named beside the other limit the broker may have held: `either_limit`), ended
outside the session,
expired or rejected, and a mismatch the engine never guesses through stop the following
of the GTT; the follower posts the others (in flight, resting again, other terms) and
follows on. The orders already taken (the session's own, or another GTT's child) are never
a GTT's child (3.2 rule 2: `taken`).

**A GTT gone with no child found** (`gone`, 3.3; the lead's ruling M4 on N3a's review
round 5) is decided by what its leg's units say against its reference (`_gtt_units`):
fallen (or, for a strategy's GTT entry, risen) by its units, it fired with its child
missed; unchanged, it ended outside the session, unless the book's row says it triggered
and a read showed it resting today (the lead's ruling N3b-0 (a): a child of it may work
unlisted, so it is a MISMATCH). A triggered GTT that last rested on an earlier day (one
carried overnight, or rebuilt from an earlier day's save) with today's order book holding
no child of it ended as well (the review of unit N5d, round 5, finding 2): a child of a
fire on an earlier day was a DAY order that day's close ended, and a fire of today would
have placed its child in today's order book, which the follower read for
`_gtt_child.CHILD_SEARCH_S`; the leg is protected again (3.4), as a book of active GTTs
only, which lists no triggered row, already has it. Moved by anything else, or with no
reference, a MISMATCH. But a leg's stop GTT that last rested on an earlier day, whose
leg the read shows the account holding none of while today's order book holds no order of
the leg, fired with its child missed whatever its units say against its reference, and
with none (`_gtt_flat`, the lead's ruling 9 of 2026-11-30): its units at its limit, flagged
`price_unverified`, the outcome's message saying why. A read made while the session's own
fills on the leg had not settled, or whose units could not be read, decides nothing until
the wait for a settled read is over (`_gtt_reads.BookRead.waited_out`): then it is a
MISMATCH too.

Prices are rupees, quantities whole units. Used by the worker's thread only.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Mapping
from typing import Any

from .._series import ist_time
from ..calendar import default_calendar
from ._gtt_book import GttRow
from ._gtt_child import missed_price
from ._gtt_flat import FLAT_NOTE
from ._gtt_followed import Followed, outcome_of, went_modifying
from ._gtt_types import MISSED_DAY, PRICE_UNVERIFIED, GttEvent
from ._gtt_units import UNTOLD, LegUnits, References, UnitsSign, went
from ._journal_gtt_rows import GttState, GttTerms
from ._preflight_carry import missed_days
from ._types import LOGGER_NAME, Now
from .inbox import GttNews, Message
from .journal import Journal

logger = logging.getLogger(LOGGER_NAME)

#: Half a paisa: two limits closer than it are the same price.
_PAISA = 0.005


class GttOutcomes:
    """The outcomes (module docstring) of the follower's GTTs, `followed` by journal
    number with their `references` (an outcome that ends the following removes its GTT and
    its reference); `journal` is handle W and `post` puts a message on the loop's inbox."""

    def __init__(
        self,
        journal: Journal,
        post: Callable[[Message], None],
        followed: dict[int, Followed],
        references: References,
        now: Now,
    ) -> None:
        self._journal = journal
        self._post = post
        self._followed = followed
        self._references = references
        self._now = now
        self._children: set[str] = set()
        # By journal GTT: a message to post right after its next outcome that resolves it.
        self._after: dict[int, Message] = {}

    def post(self, followed: Followed, event: GttEvent, **fields: Any) -> None:
        """Post the outcome `event` of `followed`'s GTT (`_gtt_followed.outcome_of`), then
        the message held for it (`after`) when the outcome resolves the GTT."""
        gtt = followed.gtt
        logger.info("GTT %s of %s: %s", gtt.trigger_id, gtt.strategy, event.value)
        self._post(GttNews(outcome_of(followed, event, **fields)))
        held = self._after.pop(gtt.seq, None) if event.resolves else None
        if held is not None:
            self._post(held)

    def after(self, seq: int, message: Message) -> None:
        """Post `message` right after the next outcome of GTT `seq` that resolves it (any
        but IN_FLIGHT), so the loop takes that finding first."""
        self._after[seq] = message

    def triggered(self, followed: Followed, child: str, units: int) -> None:
        """`followed`'s GTT fired and placed order `child` for `units` (the units of the
        terms it fired on, as the books show the child or its row; 0 when they cannot be
        read), which the session binds."""
        self._children.add(child)
        self._stop(followed.gtt.seq)
        self.post(followed, GttEvent.TRIGGERED, order_id=child, units=units)

    def missed(
        self,
        followed: Followed,
        terms: GttTerms,
        tradebook: Mapping[str, Any] | None,
        fired: GttRow | None = None,
        why: str = "",
    ) -> None:
        """`followed`'s GTT fired on `terms` with its child missed: their units at the
        price of `tradebook`'s trades (the trade book's answer, None when not read), or at
        a limit flagged `price_unverified`, and `missed_day` too when a trading day of its
        exchange lies between its last resting read's day and today: it fired on a day no
        session ran, whose trades today's trade book does not hold (20-positional-live
        4.3); the journal notes it fired. The limit is the one the book's triggered row
        `fired` shows (None: no row read; the review of unit N5d, round 4), else that of
        `terms`, and then the outcome's message names the limit of other terms the broker
        may have held when they differ (`_either_limit`); `why`, when given, says first in
        the message and the journal's note why it is taken as fired (`_gtt_flat`)."""
        gtt = followed.gtt
        price = missed_price(gtt, terms, tradebook, self.taken)
        flags: tuple[str, ...] = () if price is not None else (PRICE_UNVERIFIED,)
        if price is None and self._missed_days(followed):
            flags += (MISSED_DAY,)
        message = ""
        if price is None and fired is not None and fired.limit > 0:
            price = fired.limit
        elif price is None:
            price, message = terms.limit_price, self._either_limit(followed, terms)
        message = "; ".join(words for words in (why, message) if words)
        note = f"fired, its child missed: {terms.quantity} units at {price:.2f}"
        note = f"{note}; {why}" if why else note
        self._journal.set_gtt_state(gtt.seq, GttState.FIRED, note=note)
        self._stop(gtt.seq)
        units = terms.quantity
        self.post(
            followed, GttEvent.CHILD_MISSED, units=units, price=price, flags=flags, message=message
        )

    def unresolved(self, followed: Followed, words: str, candidates: tuple[str, ...] = ()) -> None:
        """A GTT whose fate the engine cannot tell: a MISMATCH posted, never a guess; the
        journal keeps it TRIGGERED for the user to settle."""
        self._stop(followed.gtt.seq)
        self.post(followed, GttEvent.MISMATCH, candidates=candidates, message=words)

    def end(self, followed: Followed, event: GttEvent, note: str, held: int | None = None) -> None:
        """`followed`'s GTT ended without firing (`event`): ENDED in the journal; `held`
        is its leg's units at the broker in the read that judged it, when one did."""
        self._journal.set_gtt_state(followed.gtt.seq, GttState.ENDED, note=note)
        self._stop(followed.gtt.seq)
        self.post(followed, event, message=note, held=held)

    def gone(
        self,
        followed: Followed,
        found: LegUnits,
        *,
        waited_out: bool,
        trades: Callable[[], Mapping[str, Any] | None],
        fired: GttRow | None = None,
        flat: bool = False,
    ) -> None:
        """`followed`'s GTT is gone with no child found: `found` is what its leg's units
        say against its reference, `waited_out` whether the wait for the leg to settle is
        over, `trades()` reads the trade book, `fired` is the book's row of it when the
        row says it fired (None for none), and `flat` whether the read shows its leg flat
        on a later day with no order of the leg today (`_gtt_flat`; module docstring)."""
        if found.sign is UnitsSign.FIRED:
            self.missed(followed, found.terms or followed.gtt.terms, trades(), fired)
        elif flat:
            self.missed(followed, followed.gtt.terms, None, fired, why=FLAT_NOTE)
        elif found.sign is UnitsSign.UNCHANGED and fired is not None:
            if followed.rested_on_day_of(self._now()):
                words = (
                    "the GTT book shows it triggered, yet no child of it was found and the "
                    "position is unchanged: its child may work unlisted, so it is not taken "
                    "as ended outside the session"
                )
                self.unresolved(followed, words)
                return
            note = (
                "the GTT book shows it triggered and it last rested on an earlier day, with "
                "no child of it in today's order book and the position unchanged: the "
                "child of a fire before today was a DAY order its day's close ended, so it "
                "ended outside the session"
            )
            self.end(followed, GttEvent.ENDED_OUTSIDE, note, held=found.units)
        elif found.sign is UnitsSign.UNCHANGED:
            note = "gone with no child found and the position unchanged: ended outside the session"
            self.end(followed, GttEvent.ENDED_OUTSIDE, note, held=found.units)
        elif found.sign is UnitsSign.OTHER:
            self.unresolved(followed, went(found))
        elif found.sign is UnitsSign.NO_REFERENCE or waited_out:
            self.unresolved(followed, f"{UNTOLD[found.sign]}: whether it fired cannot be told")

    def _either_limit(self, followed: Followed, terms: GttTerms) -> str:
        """The words of a missed child priced at the limit of `terms` while the broker may
        have held other terms for `followed`'s GTT (module docstring): their limit when the
        follower holds them (`Followed.also`: a modify that could not be told, or one a
        restart handed for it), else that a modify was under way when it went, by the
        journal (`went_modifying`); "" when the broker may hold no other terms. Raises
        JournalError when the journal cannot be read."""
        known = either_limit(followed, terms)
        if known or followed.also is not None:
            return known
        states = [state for state, _, _ in self._journal.gtt_states(followed.gtt.seq)]
        if not went_modifying(states):
            return ""
        return (
            "a modify of it was under way when it fired, so the broker may have held the "
            "modify's terms: either limit may be the price"
        )

    def _missed_days(self, followed: Followed) -> tuple[dt.date, ...]:
        """The trading days of `followed`'s GTT's exchange after its last resting read's
        IST day and before today's (none when it has none)."""
        if followed.active_ns is None:
            return ()
        rested, today = ist_time(followed.active_ns).date(), ist_time(self._now()).date()
        return missed_days(followed.gtt.exchange, rested, today, default_calendar())

    def _stop(self, seq: int) -> None:
        self._followed.pop(seq, None)
        self._references.drop(seq)

    def taken(self, order_id: str) -> bool:
        """Whether an order is the session's own or another GTT's child (3.2 rule 2)."""
        if order_id in self._children or self._journal.intent_of(order_id) is not None:
            return True
        return self._journal.gtt_of_child(order_id) is not None


def either_limit(followed: Followed, terms: GttTerms) -> str:
    """The words of a missed child priced at the limit of `terms` while the broker may have
    held other terms for `followed`'s GTT whose limit differs (`Followed.also`: a modify
    under way when it fired, or one that could not be told), or "" when it may hold none."""
    others = [t for t in (followed.gtt.terms, followed.also) if t is not None and t != terms]
    limits = [t.limit_price for t in others if abs(t.limit_price - terms.limit_price) >= _PAISA]
    if not limits:
        return ""
    return (
        f"the broker may have held its other terms when it fired, whose limit is "
        f"{limits[0]:.2f}: either limit may be the price"
    )


__all__ = ["GttOutcomes", "either_limit"]
