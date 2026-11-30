"""What became of each GTT of a rebuilt session after its last save once it rested
(`_carry_rebuild_gtts`, which says what each waiting request became; 20-positional-live 3,
4.2 step 2 and 4.3; the lead's rulings N5c-2 and N5d-1), split from it so each module keeps
one job, with the types the two share: what the rebuild applied (`GttsApplied`) and what it
reads besides the kernel (`GttContext`).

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
- A stop GTT whose cut of its units was under way at the stop, that the start's books show
  fired by the leg's fall by the cut's units (the lead's ruling 3 of 2026-11-30,
  `_carry_fired.fired_by_fall` given the cut's units): the cut taken as made before the
  fire, then the fire and its child's fill of the cut's units at the cut's limit, flagged
  as above (`fired_on_cut`); the record's writing ends the journal's GTT.
- Resting or waiting, ended outside the session: `apply_gtt_ended` (expired, rejected) or
  `apply_gtt_cancelled`.

Each one given is an update applied; each left to the next start is named with why. Times
are UTC nanoseconds, quantities whole units, prices rupees. Run by the main thread at the
start.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from .._engine import call
from ._carry_rebuild_words import NamedWords, gtt_name, unheard_words
from ._fill_ledger import FillLedger
from ._gtt_book import Seen
from ._gtt_followed import ENDINGS
from ._gtt_types import PRICE_UNVERIFIED
from ._journal_gtt_rows import GttBinding, GttState, GttTerms
from ._venue_children import missed_child_id
from .journal import Journal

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
    `_carry_rebuild.Rebuilt.opening`), the journal's stop GTTs whose fire by the leg's
    fall it applied (`fell`), which the record's writing ends too, and the terms the
    broker may hold for a journal's GTT instead of the journal's (`may_hold`: a cut under
    way, `_carry_rebuild_gtts`)."""

    applied: int = 0
    left: list[str] = field(default_factory=list)
    unaccounted: list[str] = field(default_factory=list)
    latest_ns: int = 0
    fired: list[int] = field(default_factory=list)
    opening: list[str] = field(default_factory=list)
    fell: list[int] = field(default_factory=list)
    may_hold: dict[int, GttTerms] = field(default_factory=dict)


@dataclass(frozen=True)
class GttContext:
    """What `apply` reads besides the kernel: the `journal` (handle of the session's
    ledger), the instrument's `tick` (rupees, which prices a child's fills), the kernel
    orders the rebuild's order step gave their fills already (`handled`), the journal's
    stop GTTs the start's books show fired by the leg's fall, with the units each fell by
    (`fell`, `_carry_fired.fired_by_fall`), the flags of such a fire's fill (`flags`) and the save's
    time (`saved_ns`, UTC nanoseconds: no such fill is earlier)."""

    journal: Journal
    tick: float
    handled: Collection[int] = ()
    fell: Mapping[int, int] = field(default_factory=dict)
    flags: tuple[str, ...] = (PRICE_UNVERIFIED,)
    saved_ns: int = 0


def later(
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
        child_fills(engine, {**view, "child_order_id": child}, row, context, done)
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


def child_fills(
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


def fell(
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


def fired_on_cut(
    engine: Any,
    view: Mapping[str, Any],
    row: GttBinding,
    cut: GttTerms,
    context: GttContext,
    done: GttsApplied,
) -> None:
    """Apply the fire of stop GTT `view` (the journal's `row`), whose cut of its units to
    `cut` was under way at the stop and that the start's books show fired by the leg's
    fall by the cut's units (`_carry_rebuild_gtts`; the lead's ruling 3 of 2026-11-30): the
    cut taken as made before the fire (`apply_gtt_modified`), the fire, and its child's
    fill of the cut's units at the cut's limit, flagged `context.flags`, so the record
    carries the leg as the fire left it and its writing ends the journal's GTT."""
    gtt_id = int(view["gtt_id"])
    fired_ns = max(_state_ns(context.journal, row, _FIRED), context.saved_ns)
    call(engine.apply_gtt_modified, gtt_id)
    child = call(engine.apply_gtt_triggered, gtt_id, fired_ns)
    units, price = float(cut.quantity), cut.limit_price
    call(engine.apply_fill, int(child), units, price, fired_ns, list(context.flags))
    done.applied += 1
    done.fell.append(row.seq)
    done.left.append(
        f"{gtt_name(view, row)}: its cut to {cut.quantity} units was under way when the "
        f"session stopped, and the books show the leg fallen by those units: it fired on "
        f"the cut's terms, its {cut.quantity} units recorded at its limit, {price:.2f}, "
        f"flagged {', '.join(context.flags)}"
    )


def _last_note(journal: Journal, row: GttBinding) -> str:
    states = journal.gtt_states(row.seq)
    return states[-1][1] if states else ""


def _state_ns(journal: Journal, row: GttBinding, states: tuple[GttState, ...]) -> int:
    """When `row` first took one of `states`, by the journal (its last change if none)."""
    found = [at for state, _, at in journal.gtt_states(row.seq) if state in states]
    return min(found) if found else row.changed_ns


__all__ = ["GttContext", "GttsApplied", "child_fills", "fell", "fired_on_cut", "later"]
