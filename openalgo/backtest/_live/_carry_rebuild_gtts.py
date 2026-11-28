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
  broker's GTT to. Resting on the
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
- Resting or waiting, fired with its child bound: `apply_gtt_triggered`, then the child's
  fills from the journal; fired with no child found (the fall applied as its fill):
  `apply_gtt_triggered`, the child filled at the GTT's limit, flagged `price_unverified`.
  Fired before the save (Triggered) with its child bound after it: the child's fills.
- Triggered, the journal's still triggered with no child bound (the session took the fire
  and its child, and stopped before the order worker bound that child in the journal):
  nothing, since the journal holds no word of the child. The kernel ends the child at the
  stop as the close does, the position is carried as the save and the updates leave it,
  without that GTT, and the journal's GTT is ended (FIRED, noted) once the record is
  written (`GttsApplied.fired`). This start's read of the books judges what the child
  filled: the units the books show held get a stop GTT from `protect`, and a leg the books
  show other than the record holds it is a mismatch that locks entries.
- Resting or waiting, gone from the GTT book after the save with its child not found (the
  journal's triggered): nothing, carried resting, and this start's follower judges it, as a
  record's.
- A stop GTT fired before the save (Triggered) with its child unbound (the crash in the
  minute after it fired) that the start's books show fired by the leg's fall (the lead's
  ruling N5d-1, `_carry_fired.fired_by_fall`: gone or triggered in the GTT book, the leg
  fallen by exactly its units from the save's settled reference): its child's fill of its
  units at its limit, flagged `price_unverified` (and `missed_day` when trading days were
  missed since), applied before the rule of a Triggered GTT above, so the record carries
  the leg as the fire left it and its writing ends the journal's GTT. One at the broker at
  the save that is gone after it is carried, confirmed by the save's settled reference
  when the journal shows it resting at that read (`_carry_rebuild_record`), and the
  start's follower records its fire the same way, counted in the start's day (20 4.3).
  Without the fall, the rules above stand: any other fall is a reconciliation mismatch at
  the start, entries locked and nothing exited.
- Resting or waiting, ended outside the session: `apply_gtt_ended` (expired, rejected) or
  `apply_gtt_cancelled`.
- Anything else is not accounted for: the start is refused.

Each one given is an update applied; each left to the next start is named with why. Times
are UTC nanoseconds, quantities whole units, prices rupees. Run by the main thread at the
start.
"""

from __future__ import annotations

import enum
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .._engine import call
from ._carry_rebuild_words import (
    NamedWords,
    cut_words,
    gtt_name,
    under_way_words,
    unheard_words,
)
from ._fill_ledger import FillLedger
from ._gtt_book import Seen
from ._gtt_followed import ENDINGS
from ._gtt_types import PRICE_UNVERIFIED
from ._journal_gtt_rows import GttBinding, GttState
from ._session_restore_gtts import same_terms
from ._venue_children import missed_child_id
from .journal import Journal

#: The kernel's states of a GTT whose request waits for the broker's answer.
_WAITING = frozenset({"Requested", "ModifyPending", "CancelPending"})
#: The kernel's states of a GTT that rests or waits (not ended, not fired).
_AT_VENUE = frozenset({"Active", *_WAITING})
#: The journal's states of a GTT that rests at the broker.
_RESTING = frozenset({GttState.PLACED, GttState.ACTIVE})
#: The journal's states of a GTT that fired, its child resolved or not.
_FIRED = (GttState.TRIGGERED, GttState.FIRED)
#: How the journal notes an ending the kernel takes as `apply_gtt_ended`, by its note.
_ENDED_HOW = {ENDINGS[Seen.EXPIRED][1]: "expired", ENDINGS[Seen.REJECTED][1]: "rejected"}


@dataclass
class GttsApplied:
    """What `apply` did: the updates applied, the words of each one left to the next
    start, the words of each one not accounted for, the latest journal time read (UTC
    nanoseconds), the journal's GTTs (their `seq`) that fired before the session stopped
    with their child not recorded (module docstring), which the record leaves out and its
    writing ends, and the words of each strategy GTT order's child bound with no word of
    its fills, or GTT order whose place was under way, an opening order still working when
    the session stopped (the lead's ruling N5d-5, a crash-point sweep's finding:
    `_carry_rebuild.Rebuilt.opening`), and the journal's stop GTTs whose fire by the leg's
    fall it applied (`fell`), which the record's writing ends too."""

    applied: int = 0
    left: list[str] = field(default_factory=list)
    unaccounted: list[str] = field(default_factory=list)
    latest_ns: int = 0
    fired: list[int] = field(default_factory=list)
    opening: list[str] = field(default_factory=list)
    fell: list[int] = field(default_factory=list)


class _Step(enum.Enum):
    """What one GTT's waiting request became (module docstring)."""

    ANSWERED = "answered"
    UNDER_WAY = "under_way"
    NEVER_SENT = "never_sent"
    UNACCOUNTED = "unaccounted"


@dataclass(frozen=True)
class GttContext:
    """What `apply` reads besides the kernel: the `journal` (handle of the session's
    ledger), the instrument's `tick` (rupees, which prices a child's fills), the kernel
    orders the rebuild's order step gave their fills already (`handled`), the journal's
    stop GTTs the start's books show fired by the leg's fall (`fell`,
    `_carry_fired.fired_by_fall`), the flags of such a fire's fill (`flags`) and the save's
    time (`saved_ns`, UTC nanoseconds: no such fill is earlier)."""

    journal: Journal
    tick: float
    handled: Collection[int] = ()
    fell: Collection[int] = ()
    flags: tuple[str, ...] = (PRICE_UNVERIFIED,)
    saved_ns: int = 0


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
        if row is not None and _fell(engine, view, row, context, done):
            continue
        if view["state"] == "Triggered" and row is not None:
            if row.state is GttState.TRIGGERED:
                # It fired before the save: the record leaves it out, and its writing ends it.
                done.fired.append(row.seq)
            _child_fills(engine, view, row, context, done)
            continue
        if view["state"] not in _AT_VENUE:
            continue
        if row is not None and _cut_under_way(view, row):
            call(engine.apply_gtt_modify_refused, int(view["gtt_id"]))
            done.applied += 1
            done.left.append(cut_words(view, row))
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
            _later(engine, view, row, context, done)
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


def _later(
    engine: Any, view: Mapping[str, Any], row: GttBinding, context: GttContext, done: GttsApplied
) -> None:
    """Give the kernel what became of GTT `view` once it rested (module docstring)."""
    gtt_id = int(view["gtt_id"])
    if row.state is GttState.TRIGGERED:
        done.left.append(
            f"{gtt_name(view, row)}: it went from the GTT book after the save, its child not "
            "found: this start's read of the GTT book judges it"
        )
    elif row.state is GttState.FIRED:
        fired_ns = _state_ns(context.journal, row, _FIRED)
        child = call(engine.apply_gtt_triggered, gtt_id, fired_ns)
        done.applied += 1
        _child_fills(engine, {**view, "child_order_id": child}, row, context, done)
    elif row.state is GttState.ENDED:
        how = _ENDED_HOW.get(_last_note(context.journal, row))
        if how is None:
            call(engine.apply_gtt_cancelled, gtt_id)
        else:
            call(engine.apply_gtt_ended, gtt_id, how)
        done.applied += 1
    elif row.state not in _RESTING and not (
        view["state"] == "CancelPending" and row.state is GttState.CANCELLED
    ):
        why = f"the engine's was {view['state']} and the journal's says {row.state.value}"
        done.unaccounted.append(f"{gtt_name(view, row)}: {why}")


def _child_fills(
    engine: Any, view: Mapping[str, Any], row: GttBinding, context: GttContext, done: GttsApplied
) -> None:
    """The fills of the child of fired GTT `view` (its kernel order `child_order_id`): from
    the journal's updates of the child bound to its journal GTT `row`, or, for a child
    never found (none bound, or the session's own ID for one it could not find), its units
    at the GTT's limit, flagged (module docstring); a child the journal never recorded is
    named. None for a child the order step gave its fills already, or one the save holds
    filled."""
    child = view.get("child_order_id")
    if child is None or int(child) in context.handled:
        return
    order = call(engine.order, int(child))
    if order is None or int(child) not in call(engine.working_orders):
        return
    bound = context.journal.gtt_child(row.seq)
    missed = row.trigger_id is not None and missed_child_id(row.trigger_id)
    if bound is None and row.state is GttState.TRIGGERED:
        done.left.append(
            f"{gtt_name(view, row)} fired before the session stopped, its child order not "
            "recorded: the position is carried without that GTT, and this start's read of "
            "the books judges what the child filled"
        )
        return
    if bound is None or bound.order_id == missed:
        if row.state is not GttState.FIRED:
            return
        fired_ns = _state_ns(context.journal, row, _FIRED)
        units, price = float(row.terms.quantity), row.terms.limit_price
        call(engine.apply_fill, int(child), units, price, fired_ns, [PRICE_UNVERIFIED])
        done.applied += 1
        done.left.append(
            f"{gtt_name(view, row)}: it fired after the save with its child order not found: "
            f"its {row.terms.quantity} units are recorded at its limit, {price:.2f}, flagged "
            f"{PRICE_UNVERIFIED}"
        )
        return
    update = context.journal.last_update(bound.order_id, day=bound.day)
    if update is None:
        # A GTT order's child is an opening order the books judge (`_carry_unrecorded`).
        opening = unheard_words(view, row, bound.order_id)
        if opening is not None:
            done.opening.append(opening)
        return
    done.latest_ns = max(done.latest_ns, update.ts_recv_ns)
    filled = round(float(order["filled_units"]))
    value = filled * float(order.get("average_fill_rupees") or 0.0)
    ledger = FillLedger(
        engine,
        int(child),
        tick=context.tick,
        alerts=NamedWords(done.left),
        filled_units=filled,
        filled_value=value,
    )
    result = ledger.apply(update)
    if result.increment is not None or result.ended is not None:
        done.applied += 1


def _fell(
    engine: Any, view: Mapping[str, Any], row: GttBinding, context: GttContext, done: GttsApplied
) -> bool:
    """Apply the fire of stop GTT `view` (the journal's `row`), fired before the save
    (Triggered) with no child the journal binds, that the start's books show fired by the
    leg's fall (module docstring; the lead's ruling N5d-1): its child's fill of its units at
    its limit, flagged `context.flags`. False, applying nothing, for any other GTT: one at
    the broker at the save is carried, and the start's follower records its fire."""
    if view["state"] != "Triggered" or row.seq not in context.fell:
        return False
    if context.journal.gtt_child(row.seq) is not None:
        return False
    fired_ns = max(_state_ns(context.journal, row, _FIRED), context.saved_ns)
    child = view.get("child_order_id")
    if child is None or int(child) not in call(engine.working_orders):
        return False
    units, price = float(row.terms.quantity), row.terms.limit_price
    call(engine.apply_fill, int(child), units, price, fired_ns, list(context.flags))
    done.applied += 1
    done.fell.append(row.seq)
    done.left.append(
        f"{gtt_name(view, row)}: it fired before the session stopped with its child order not "
        f"recorded, and the books show the leg fallen by its units: its {row.terms.quantity} "
        f"units are recorded at its limit, {price:.2f}, flagged {', '.join(context.flags)}"
    )
    return True


def _last_note(journal: Journal, row: GttBinding) -> str:
    states = journal.gtt_states(row.seq)
    return states[-1][1] if states else ""


def _state_ns(journal: Journal, row: GttBinding, states: tuple[GttState, ...]) -> int:
    """When `row` first took one of `states`, by the journal (its last change if none)."""
    found = [at for state, _, at in journal.gtt_states(row.seq) if state in states]
    return min(found) if found else row.changed_ns


__all__ = ["GttContext", "GttsApplied", "apply", "unsent"]
