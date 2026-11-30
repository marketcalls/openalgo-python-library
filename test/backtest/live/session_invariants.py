"""The invariants of a live session on the fake OpenAlgo (16-session-design 7.1, unit 14),
checked after every session test: `rig` (session_samples) records each fake's order changes
and session runs (`session_trace`, `session_hooks`) and has the fixture run
`assert_session_invariants` when the test ends. A test that cannot keep one check waives
that check alone, with its reason (`SessionTrace.waive`); every other check still runs.

At every change of an order at the fake, as it happened (`session_invariants_changes`):

1. **One stop.** At most one stop of the session's works per leg.
2. **Exits within the position.** The session's working exits never hold more units than
   the position; the exits a sale by hand overtook, by no more than the units sold, until
   they fit the position again. A reversal (an entry against the position) holds as an
   exit only the position it closes.
3. **Never the other side.** No fill of the session's orders takes the position to the
   other side of the leg, but a reversal's, which moves the leg there.

When the last run ends (its close returned, or the test ended after a crash), of that run
(`session_invariants_end`):

4. **No orphan.** Every order of the session's working at the fake is a working kernel
   order of the run, and no stop works for a flat position.
5. **Protected.** Each position the fake holds has a confirmed working stop covering it,
   unless its leg has no stop rule or the test leaves it unprotected by a row 7.1 lists
   (F35, F36, F60, the F77 variant, F80) or a decided end, which the run then names.
6. **Books agree.** The engine's units and the fake's are equal, or the run's
   reconciliations or the close's named legs hold the difference.

Over each run's event stream and the fake's log (`session_invariants_stream`):

7. **Every Modify and Cancel answered.**
8. **Nothing after a guard lock.**
9. **Priced fills.**

Over each run, of instrument groups (`session_invariants_groups`; 18-multi-strategy 5.1):

10. **I4, the sum rule**, at every change while a run is open (a run whose members'
    books could be read at none of its changes fails it, and I6).
11. **I5, isolation**: a kernel takes only its own orders' words, an order is bound to
    one member only and to the one the fake records it for, and the session makes no
    member act while another's order word is applied.
12. **I6, one side**: no two members of a group on opposite sides at any change.
13. **I3 per member** (`session_invariants_members`; unit M8): a member's working closing
    orders never hold more than its own kernel position at any change; checked with 2,
    and waived on its own (`MEMBERS_WITHIN`), so a test whose sale by hand breaks 2 keeps
    it. 4 and 5 are restated per member too (I1 and I7: a stop of a member whose own leg
    is flat; each member's units covered by its own stops).

18-multi-strategy 5.1 numbers them I1 to I10: I1 is 4, I2 is 1, I3 is 2 with 13, I4 is
10, I5 is 11, I6 is 12, I7 is 5 with 6, and I8 to I10 are 7 to 9.

A sale by hand is the one thing a session learns of only by its comparisons, so what one
leaves at the fake beyond 1 to 6 stands only by a decided end the test names
(`SessionTrace.kept_stop_by_decision`, `SessionTrace.oversold_by_decision`), each such
test listed in FAULT_ROWS.md for the lead. A decided end the test names that no check
took is found too, as a leg left unprotected that the fake holds flat is: a declaration a
test no longer needs never stays silently.

Quantities are signed units, prices rupees, times UTC nanoseconds.
"""

from __future__ import annotations

from fake_openalgo import FakeOpenAlgo
from session_invariants_changes import one_stop_per_leg, sides_of, within_the_position
from session_invariants_end import (
    at_the_end,
    books_agree,
    closing_now,
    gtt_stops,
    missed_children,
    no_orphan,
    working_at_the_end,
)
from session_invariants_groups import isolation, one_side, sampled, sum_rule
from session_invariants_members import members_within
from session_invariants_stream import (
    modifies_and_cancels_answered,
    nothing_after_a_guard_lock,
    priced_fills,
)
from session_trace import (
    ANSWERED,
    BOOKS_AGREE,
    GUARD_LOCK,
    ISOLATION,
    MEMBERS_WITHIN,
    NO_ORPHAN,
    ONE_SIDE,
    ONE_STOP,
    OTHER_SIDE,
    PRICED,
    SUM_RULE,
    WITHIN,
    OrderChange,
    SessionTrace,
)


class InvariantBroken(AssertionError):
    """An invariant of 16-session-design 7.1 does not hold; the message names it."""


def assert_session_invariants(session: SessionTrace, fake: FakeOpenAlgo) -> None:
    """Check every invariant of the module docstring over `session`, the trace of the
    sessions run on `fake`, but those the test waived. Raises InvariantBroken naming the
    first one broken."""
    if not session.runs:
        return
    try:
        _check(session, fake)
    except InvariantBroken:
        raise
    except AssertionError as error:
        raise InvariantBroken(str(error)) from None


def _check(session: SessionTrace, fake: FakeOpenAlgo) -> None:
    waived = session.waived
    mine = session.session_clients()
    last = session.runs[-1]
    # The changes up to the last run's end: what a test does after it (an operator's
    # orders once the session has ended) is not the session's.
    changes = session.changes[: last.ended_at]
    own = [c for c in changes if c.client in mine]
    entries = session.entry_orders()
    if ONE_STOP not in waived:
        one_stop_per_leg(changes, mine)
    oversold_used: set[str] = set()
    rooms = within_the_position(
        changes,
        mine,
        sides_of(own),
        session.oversold,
        within=WITHIN not in waived,
        side=OTHER_SIDE not in waived,
        used=oversold_used,
        entries=entries,
    )
    if MEMBERS_WITHIN not in waived:
        members_within(changes, mine, entries)
    # The legs' sides at the end, a reversal's new side among them.
    sides = sides_of(own, entries)
    closing = last.closing or closing_now(last)
    working = working_at_the_end(own)
    held = {c.instrument: c.position for c in changes}
    kept_named: set[str] = set()
    if NO_ORPHAN not in waived:
        kept_named = no_orphan(last, closing, working, held, rooms, session.kept_stops)
    at_the_end(
        session,
        last,
        closing,
        working,
        held,
        sides,
        rooms,
        kept_named=kept_named,
        oversold_used=oversold_used,
        gtt_stops=gtt_stops(fake, last.mode),
    )
    if BOOKS_AGREE not in waived and last.outcome is not None:
        books_agree(last, closing, held)
    if SUM_RULE not in waived:
        sum_rule(changes, mine, missed_children(fake, last.mode))
    if ONE_SIDE not in waived:
        one_side(changes)
    _each_run(session, fake, changes, mine)


def _each_run(
    session: SessionTrace, fake: FakeOpenAlgo, changes: list[OrderChange], mine: frozenset[str]
) -> None:
    """7 to 9, I5 and the sample check of I4 and I6 (module docstring), over each run."""
    waived = session.waived
    for at, run in enumerate(session.runs):
        if ANSWERED not in waived:
            modifies_and_cancels_answered(run)
        if GUARD_LOCK not in waived:
            end = run.log_to
            if end is None and at + 1 < len(session.runs):
                end = session.runs[at + 1].log_from
            nothing_after_a_guard_lock(run, fake, end)
        if PRICED not in waived:
            priced_fills(run, fake)
        if ISOLATION not in waived:
            isolation(run, changes, mine)
        if SUM_RULE not in waived or ONE_SIDE not in waived:
            sampled(run)


__all__ = ["InvariantBroken", "assert_session_invariants"]
