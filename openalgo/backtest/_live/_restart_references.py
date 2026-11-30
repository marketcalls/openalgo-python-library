"""The references a same-day restart gives the GTT follower from the strategies' saves of
the day (20-positional-live 3.3; the lead's rulings N5d-1 and N5d-6), so a stop GTT that
fired while no session ran, its child not found in the order book, is judged by its leg's
fall from a settled read made when it rested.

Each CNC or NRML strategy's save keeps its leg's latest reconciliation read of the broker's
units (`_session_saved`, under `_carry_start.REFERENCES_KEY`), with whether the session's
own fills on the leg had settled then. A settled one of today is a reference of the leg for
the follower (`saved_references`) when the restarted order path, which has taken back the
day's own orders, finds no own fill on the leg heard since that read and none working
(`_own_fills.OwnFills.settled` at the read's time): its own units then are the order path's
count now. A GTT's child the journal bound on the leg after the read and before the save
moved the leg too, its fill held by the save, while the restarted order path does not
follow that child again (it follows one bound after the save, which the restart hands the
loop as the GTT's finding): such a read is no reference, as its own units would leave the
child's out (the review of unit N5d, round 3: a stop GTT placed for a GTT entry's fill
was judged against a read made before the entry fired). A GTT of the strategy on the leg
that the journal shows resting at the read's
time (its state history, not its current row: ACTIVE at or before the read) counts as
confirmed by it, so the reference is the GTT's; one recorded after the read was placed
after it, and takes it too (`_gtt_follow_intake.FollowerIntake.restore`). A GTT with no
such reference is judged by the first read of the GTT book, as before.

Times are UTC nanoseconds, quantities signed whole units. Used by the order worker's thread
at its start-up.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import Any

from ._carry_start import REFERENCES_KEY, CarriedReference
from ._journal_gtt_rows import GttState
from ._own_fills import OwnFills
from .journal import Journal


def saved_references(journal: Journal, day: dt.date, own: OwnFills) -> list[CarriedReference]:
    """Each open GTT's reference from its strategy's save of trading `day` (module
    docstring), read through `journal` (handle W) with the restarted order path's `own`
    fills. Raises JournalError when the journal cannot be read."""
    states = journal.snapshot(day=day).rms_states
    gtts = journal.open_gtts()
    found = []
    for name, state in states.items():
        saved = journal.rms_saved(name, day=day)
        saved_ns = 0 if saved is None else saved.saved_ns
        for reference in _settled(state):
            leg = (str(reference["symbol"]), str(reference["exchange"]), str(reference["product"]))
            read_ns = int(reference["read_ns"])
            if not own.settled(leg, read_ns):
                continue
            if _child_between(journal, name, day, leg, (read_ns, saved_ns)):
                continue
            mine = own.units(leg)
            for gtt in gtts:
                if gtt.strategy != name or (gtt.symbol, gtt.exchange, gtt.product) != leg:
                    continue
                confirmed = _resting_at(journal, gtt.seq, read_ns)
                units = int(reference["units"])
                found.append(CarriedReference(gtt.seq, leg, units, read_ns, confirmed, mine))
    return found


def _child_between(
    journal: Journal, name: str, day: dt.date, leg: tuple[str, str, str], span: tuple[int, int]
) -> bool:
    """Whether the journal bound a child of a GTT of strategy `name` on `leg` on trading
    `day` within `span` (after its first instant, at or before its second, UTC ns): after
    a read and before the save that holds it (module docstring)."""
    after_ns, until_ns = span
    for gtt in journal.day_gtts(name, day=day):
        if (gtt.symbol, gtt.exchange, gtt.product) != leg:
            continue
        child = journal.gtt_child(gtt.seq)
        if child is not None and after_ns < child.bound_ns <= until_ns:
            return True
    return False


def _settled(state: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The settled references a save keeps (none for a save of no CNC or NRML leg)."""
    if not isinstance(state, Mapping):
        return []
    return [r for r in state.get(REFERENCES_KEY) or [] if r.get("settled")]


def _resting_at(journal: Journal, seq: int, read_ns: int) -> bool:
    """Whether the journal shows GTT `seq` resting (ACTIVE) at `read_ns` by its state
    history: its latest state at or before that instant."""
    before = [state for state, _, at in journal.gtt_states(seq) if at <= read_ns]
    return bool(before) and before[-1] is GttState.ACTIVE


__all__ = ["saved_references"]
