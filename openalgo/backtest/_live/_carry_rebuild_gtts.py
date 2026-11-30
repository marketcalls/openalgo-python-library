"""The GTTs of a session that stopped without its day-close record, rebuilt (`_carry_rebuild`;
20-positional-live 3 and 4.2 step 2; the lead's ruling N5c-2): what became of each GTT of
the last save after it, read from the journal, and given to the kernel session rebuilt for
that day through the calls a same-day restart gives them by.

The journal's GTT of each kernel GTT is `_session_restore_gtts.journal_rows`'s. Before the
kernel takes the save (`unsent`), each request the save waits for that never reached the
broker is found: a place the journal never recorded, or noted not placed; a modification
or cancellation the journal shows the GTT resting on its old terms for. The kernel drops
them (`Engine.restore_stopped_state`): a stop GTT never placed is carried without one, and
`protect` places it the next day.

Then each GTT's later fate (`apply`), by the kernel's state at the save and the journal's:

- Requested, bound to a trigger ID: `apply_gtt_placed`, then its later fate. Under way (no
  trigger ID): nothing, it is carried on the terms asked and the next start settles the
  place by the book. A strategy's GTT order under way is named an opening order still
  working when the session stopped (`GttsApplied.opening`; the review of unit N5d, round
  2): its place may have reached the broker, and it may have fired since, so the books
  judge it as they judge an entry order that worked at the stop (`_carry_unrecorded`).
- ModifyPending, modifying: nothing, carried on the terms asked, and the next start settles
  the modify by the GTT book to those terms (`_carry_restore`). A cut of its units under
  way (an exit waited for it, which the kernel sends only once the cut is answered, so
  it never went: the review of unit N5d, round 3) is `apply_gtt_modify_refused` instead,
  carried on the terms that cover the leg's units, which the next start settles the
  broker's GTT to, unless the start's books show it fired on the cut's units
  (`_carry_rebuild_fates.fired_on_cut`); the record names the terms the broker may hold
  besides the journal's
  (`GttsApplied.may_hold`, `_carry_start.MAY_HOLD_KEY`: the cut's, or those before it once
  the journal wrote the cut's), so a fire while no session ran is judged by the leg's
  fall by either set of units, nothing else (the review of unit N5d, round 6, finding 3;
  the lead's ruling 3 of 2026-11-30). Resting on the
  modification's terms: `apply_gtt_modified`, then its later fate. Its replacement's
  place under way (a modify that could not be told, cancelled and placed again: the
  journal's requested, bound to no trigger ID): nothing, carried on the terms asked, and
  the next start settles the place by the GTT book, as a same-day restart settles it
  (`_session_restore_gtts`). Its replacement's cancel under way (the journal's
  cancelling; the lead's ruling N5d-2): nothing, carried as it stood, and the next start
  takes it back unsettled, as a same-day restart does: the strategy's entries locked with
  an ERROR alert, nothing placed while it may have fired and nothing exited.
- CancelPending, cancelling: nothing, it rests until the next start's read. Cancelled:
  `apply_gtt_cancelled`.
- A GTT that rested, fired or ended after the save: its fate given as
  `_carry_rebuild_fates` says.
- Anything else is not accounted for: the start is refused.

Each one given is an update applied; each left to the next start is named with why. Times
are UTC nanoseconds, quantities whole units, prices rupees. Run by the main thread at the
start.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from typing import Any

from .._engine import call
from ._carry_rebuild_fates import (
    GttContext,
    GttsApplied,
    child_fills,
    fell,
    fired_on_cut,
    later,
)
from ._carry_rebuild_words import cut_words, gtt_name, under_way_words
from ._journal_gtt_rows import GttBinding, GttState, GttTerms
from ._session_restore_gtts import same_terms

#: The kernel's states of a GTT whose request waits for the broker's answer.
_WAITING = frozenset({"Requested", "ModifyPending", "CancelPending"})
#: The kernel's states of a GTT that rests or waits (not ended, not fired).
_AT_VENUE = frozenset({"Active", *_WAITING})
#: The journal's states of a GTT that rests at the broker.
_RESTING = frozenset({GttState.PLACED, GttState.ACTIVE})


class _Step(enum.Enum):
    """What one GTT's waiting request became (module docstring)."""

    ANSWERED = "answered"
    UNDER_WAY = "under_way"
    NEVER_SENT = "never_sent"
    UNACCOUNTED = "unaccounted"


def unsent(views: Sequence[Mapping[str, Any]], rows: Mapping[int, GttBinding]) -> list[int]:
    """The kernel GTTs of `views` (`Engine.gtts` dicts of the save) whose waiting request
    never reached the broker (module docstring), by the journal's GTT of each (`rows`)."""
    return [
        int(view["gtt_id"])
        for view in views
        if view["state"] in _WAITING
        and _waiting(view, rows.get(int(view["gtt_id"])))[0] is _Step.NEVER_SENT
    ]


def apply(
    engine: Any,
    views: Sequence[Mapping[str, Any]],
    rows: Mapping[int, GttBinding],
    context: GttContext,
) -> GttsApplied:
    """Give `engine` (the rebuilt session) what became of each GTT of `views` (`Engine.gtts`
    dicts read before the venue's results) after the save (module docstring), by the
    journal's GTT of each (`rows`). Raises JournalError when the journal cannot be read."""
    done = GttsApplied()
    for view in views:
        row = rows.get(int(view["gtt_id"]))
        if row is not None:
            done.latest_ns = max(done.latest_ns, row.changed_ns)
        if row is not None and fell(engine, view, row, context, done):
            continue
        if view["state"] == "Triggered" and row is not None:
            if row.state is GttState.TRIGGERED:
                # It fired before the save: the record leaves it out, and its writing ends it.
                done.fired.append(row.seq)
            child_fills(engine, view, row, context, done)
            continue
        if view["state"] not in _AT_VENUE:
            continue
        if row is not None and _cut_under_way(view, row):
            _cut(engine, view, row, context, done)
            continue
        step, why = _waiting(view, row)
        if step is _Step.NEVER_SENT:
            continue
        if row is None or step is _Step.UNACCOUNTED:
            done.unaccounted.append(f"{gtt_name(view, row)}: {why}")
        elif step is _Step.UNDER_WAY:
            done.left.append(f"{gtt_name(view, row)}: {why}")
            opening = under_way_words(view, row)
            if opening is not None:
                done.opening.append(opening)
        else:
            _answer(engine, view, row, done)
            later(engine, view, row, context, done)
    return done


def _waiting(view: Mapping[str, Any], row: GttBinding | None) -> tuple[_Step, str]:
    """What the request GTT `view` waits for at the save became, by its journal's GTT `row`
    (module docstring): answered (or none waits), under way, never sent, or not
    accounted for, and why for the last two."""
    state = view["state"]
    if row is None and state == "Requested":
        return _Step.NEVER_SENT, ""
    if row is None:
        return _Step.UNACCOUNTED, "the journal holds no GTT of it"
    if state not in _WAITING:
        return _Step.ANSWERED, ""
    if row.state is GttState.NOT_PLACED and state == "Requested":
        return _Step.NEVER_SENT, ""
    under_way = {
        "Requested": (GttState.REQUESTED, "its place"),
        "ModifyPending": (GttState.MODIFYING, "its modification"),
        "CancelPending": (GttState.CANCELLING, "its cancellation"),
    }
    journal_state, what = under_way[state]
    if row.state is journal_state:
        return _Step.UNDER_WAY, f"{what} was under way when the session stopped"
    if state == "ModifyPending" and row.state is GttState.REQUESTED and row.trigger_id is None:
        why = "the place that replaces it after its cancel was under way when the session stopped"
        return _Step.UNDER_WAY, why
    if state == "ModifyPending" and row.state is GttState.CANCELLING:
        # The cancel of a modify that could not be told (the lead's ruling N5d-2): carried as
        # under way, and the next start takes it back unsettled, as a same-day restart does.
        why = "the cancel that replaces its modification was under way when the session stopped"
        return _Step.UNDER_WAY, why
    if state == "ModifyPending" and row.state in _RESTING:
        modified = same_terms(view["pending"], row)
        return (_Step.ANSWERED, "") if modified else (_Step.NEVER_SENT, "")
    if state == "CancelPending" and row.state in _RESTING:
        return _Step.NEVER_SENT, ""
    return _Step.ANSWERED, ""


def _cut_under_way(view: Mapping[str, Any], row: GttBinding) -> bool:
    """Whether GTT `view` waits for a cut of its units that the journal's `row` shows under
    way (module docstring)."""
    pending = view.get("pending")
    if view["state"] != "ModifyPending" or row.state is not GttState.MODIFYING or not pending:
        return False
    return float(pending["quantity_units"]) < float(view["quantity_units"])


def _cut(
    engine: Any, view: Mapping[str, Any], row: GttBinding, context: GttContext, done: GttsApplied
) -> None:
    """Give the kernel what became of the cut of GTT `view`'s units under way at the stop
    (module docstring): fired on the cut's units by the start's books (`fired_on_cut`), or
    carried on the terms that cover the leg (`apply_gtt_modify_refused`), the terms the
    broker may hold besides the journal's named for the next start (`GttsApplied.may_hold`)."""
    cut = _cut_terms(view)
    if context.fell.get(row.seq) == cut.quantity:
        fired_on_cut(engine, view, row, cut, context, done)
        return
    call(engine.apply_gtt_modify_refused, int(view["gtt_id"]))
    done.applied += 1
    done.left.append(cut_words(view, row))
    done.may_hold[row.seq] = _before_cut(view) if row.terms.quantity == cut.quantity else cut


def cut_units(views: Sequence[Mapping[str, Any]], rows: Mapping[int, GttBinding]) -> dict[int, int]:
    """The units the broker may hold for each journal GTT (by `seq`) of `views` whose cut
    is under way at the stop (module docstring) besides the journal's: the cut's while the
    journal's are those before it, else those before it."""
    found = {}
    for view in views:
        row = rows.get(int(view["gtt_id"]))
        if row is None or not _cut_under_way(view, row):
            continue
        cut, before = _cut_terms(view), _before_cut(view)
        found[row.seq] = before.quantity if row.terms.quantity == cut.quantity else cut.quantity
    return found


def _cut_terms(view: Mapping[str, Any]) -> GttTerms:
    """The terms of GTT `view`'s cut under way (its pending terms)."""
    pending = view["pending"]
    return GttTerms(
        str(pending.get("side", view["side"])),
        float(pending["trigger_price"]),
        float(pending.get("price", view["price"])),
        round(float(pending["quantity_units"])),
    )


def _before_cut(view: Mapping[str, Any]) -> GttTerms:
    """The terms GTT `view` rests on before its cut under way."""
    return GttTerms(
        str(view["side"]),
        float(view["trigger_price"]),
        float(view["price"]),
        round(float(view["quantity_units"])),
    )


def _answer(engine: Any, view: Mapping[str, Any], row: GttBinding, done: GttsApplied) -> None:
    """Give the kernel the answer to the request `view` waited for (module docstring)."""
    gtt_id, state = int(view["gtt_id"]), view["state"]
    if state == "Requested":
        call(engine.apply_gtt_placed, gtt_id)
        done.applied += 1
    elif state == "ModifyPending" and row.state in _RESTING:
        call(engine.apply_gtt_modified, gtt_id)
        done.applied += 1
    elif state == "CancelPending" and row.state is GttState.CANCELLED:
        call(engine.apply_gtt_cancelled, gtt_id)
        done.applied += 1


__all__ = ["GttContext", "GttsApplied", "apply", "cut_units", "unsent"]
