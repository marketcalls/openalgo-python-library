"""What a close's day-close record adds to the carried state of a session rebuilt after it
stopped without its close (`_carry_rebuild`; 20-positional-live 4.1 and 4.2 step 2; the
lead's ruling N5c-2), split from it so each module keeps one job.

- **The leg's reference** of the broker's units: the save's last reconciliation read, when
  it still holds (settled, no order of the session working when it stopped, the units the
  leg's, and nothing of the day's orders filled after the read). A strategy GTT order
  resting at the broker as a GTT (`resting_gtt_orders`) is no order working here: it moves
  the leg only by firing, which the reference is there to judge (the review of unit N5d,
  round 3: a `validity="gtt"` entry that fires while no session runs is then the
  strategy's, its rise from the reference by its units); nor is an order the save holds as
  not sent, which never reached the broker (the review of unit N5d, round 4: an exit that
  waited for a cut of the stop GTT the crash caught, whose GTT then fired), or one whose
  intent the journal never recorded (round 6: that exit released once the cut was
  confirmed, the crash before its intent was written); nor is an order that only closes the
  leg (reduce-only), whose fill after the read can only lower the leg: a fall by exactly a
  stop GTT's units is then that GTT's fire or that exit's fill, and either leaves the leg
  at the units the books show (the lead's ruling 3 of 2026-11-30: its place unanswered at
  the crash, that exit cannot be told on a later day). With none, a
  stop GTT gone from the next start's book is a mismatch, as for any record without one.
- **Each carried GTT that reference confirms**: the journal's state history shows a read
  of the GTT book found it resting at the reference's read, so it had not fired then (the
  lead's ruling N5d-1: its current state, triggered once the session found it gone after
  the read, is not asked). The others are named not confirmed (`NOT_CONFIRMED`: no close
  read was made, so the start's first read of the GTT book judges them).
- **The journal's GTT each carried GTT is bound to**, by kernel id (`BINDINGS_KEY`).
- **The terms the broker may hold** for a journal's GTT instead of the journal's
  (`MAY_HOLD_KEY`): a cut of its units under way at the stop (`_carry_rebuild_gtts`), by
  which the next start's follower judges the leg's fall too (`_carry_start.may_hold`).

Times are UTC nanoseconds, quantities whole units. Run by the main thread at the start.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

from .._engine import call
from ._broker_units import strategy_units
from ._carry_start import (
    BINDINGS_KEY,
    CONFIRMED_KEY,
    MAY_HOLD_KEY,
    REFERENCES_KEY,
    UNCONFIRMED_KEY,
    may_hold_record,
)
from ._journal_gtt_rows import GttBinding, GttState, GttTerms
from ._plan_catch_up import INSTRUMENT
from .journal import Journal

#: The kernel's states of a GTT that rests at the broker, its place answered.
_GTT_RESTING = frozenset({"Active", "ModifyPending", "CancelPending"})
#: Why a rebuilt record's stop GTTs are not confirmed.
NOT_CONFIRMED = "the session stopped before its close read the GTT book"


def add_record_parts(
    carried: dict[str, Any],
    rows: Mapping[int, GttBinding],
    saved_state: Mapping[str, Any],
    journal: Journal,
    day: dt.date,
    working: set[int],
    may_hold: Mapping[int, GttTerms],
) -> None:
    """Add to `carried` (the kernel's carried state of the session of `day`) what a close's
    record adds (module docstring): the leg's reference, from the save's `saved_state`
    while no kernel order was `working` when the session stopped; each carried GTT it
    confirms, and each other named not confirmed; the journal's GTT each carried GTT is
    bound to (`rows`, by kernel id); and the terms the broker may hold for a journal's GTT
    instead of the journal's (`may_hold`, by journal GTT). Raises JournalError when the
    journal cannot be read."""
    reference = _reference(saved_state, carried, journal, day, working)
    gtts = [int(gtt["gtt"]) for gtt in carried.get("gtts", []) if int(gtt["gtt"]) in rows]
    read_ns = int(reference[0]["read_ns"]) if reference else None
    confirmed = [gtt for gtt in gtts if _confirmed(rows[gtt], read_ns, journal)]
    carried[REFERENCES_KEY] = reference
    carried[CONFIRMED_KEY] = confirmed
    carried[UNCONFIRMED_KEY] = [
        {"gtt": gtt, "trigger_id": rows[gtt].trigger_id or "", "why": NOT_CONFIRMED}
        for gtt in gtts
        if gtt not in confirmed
    ]
    carried[BINDINGS_KEY] = [{"gtt": gtt, "seq": rows[gtt].seq} for gtt in gtts]
    carried[MAY_HOLD_KEY] = [may_hold_record(seq, terms) for seq, terms in sorted(may_hold.items())]


def resting_gtt_orders(engine: Any, product: str) -> set[int]:
    """The kernel orders of the strategy's GTT orders that rest at the broker as GTTs in
    `engine` (its rebuilt session): a `validity="gtt"` entry whose place was answered and
    that has not fired (module docstring). One whose place was under way may have landed
    and fired after the read, so it is not among them."""
    return {
        int(view["order_id"])
        for view in call(engine.gtts, INSTRUMENT, product)
        if view["purpose"] != "stop"
        and view.get("order_id") is not None
        and view["state"] in _GTT_RESTING
    }


def quiet_orders(engine: Any, saved: Any, pairs: Mapping[int, int], journal: Journal) -> set[int]:
    """The kernel orders of `engine` (the rebuilt session) that cannot have filled after the
    save's read though they work in the kernel, which the leg's reference stands beside
    (module docstring): the strategy's GTT orders resting at the broker as GTTs
    (`resting_gtt_orders`), the orders `saved` (a `_session_saved.Saved`) holds as not
    sent, and those it holds bound to no broker order whose intent `journal` never
    recorded (the journal records each intent before its call): neither reached the broker
    (`pairs` maps the save's kernel orders to the rebuilt session's). Raises JournalError
    when the journal cannot be read."""
    unsent = {new for old, new in pairs.items() if not saved.sent.get(old, False)}
    unrecorded = {
        new
        for old, new in pairs.items()
        if (order := saved.orders.get(old)) is not None
        and not order.order_id
        and journal.intent(order.intent.intent_id) is None
    }
    closing = {new for new in pairs.values() if _closes_only(engine, new)}
    return resting_gtt_orders(engine, saved.product) | unsent | unrecorded | closing


def _closes_only(engine: Any, kernel_order: int) -> bool:
    """Whether `kernel_order` of `engine` only closes the leg (reduce-only): its fill can
    only lower the leg's units toward flat (module docstring)."""
    order = call(engine.order, kernel_order)
    return order is not None and bool(order.get("reduce_only"))


def _reference(
    state: Mapping[str, Any],
    carried: Mapping[str, Any],
    journal: Journal,
    day: dt.date,
    working: set[int],
) -> list[dict[str, Any]]:
    """The leg's reference of the broker's units the rebuilt record keeps (module
    docstring): the save's, when it still holds (no order of the session's still `working`
    when it stopped); else none."""
    references = list(state.get(REFERENCES_KEY) or [])
    if len(references) != 1 or working:
        return []
    reference = dict(references[0])
    if not reference.get("settled"):
        return []
    held = sum(round(float(p["quantity_units"])) for p in carried.get("positions", []))
    broker = int(reference["units"])
    if strategy_units(str(reference["product"]), held, broker) != held:
        return []
    read_ns = int(reference["read_ns"])
    for order in journal.bound_orders(day=day):
        if _filled_after(journal.updates(order.order_id, day=day), read_ns):
            return []
    return [reference]


def _filled_after(words: Sequence[Any], read_ns: int) -> bool:
    """Whether an order's journal `words` (its updates, cumulative) show units filled after
    `read_ns` (UTC nanoseconds): more filled in all of them than in those received by then
    (a later word of a fill made before, a poll's, moves nothing)."""
    before = max((w.filled_quantity for w in words if w.ts_recv_ns <= read_ns), default=0)
    return max((w.filled_quantity for w in words), default=0) > before


def _confirmed(row: GttBinding, read_ns: int | None, journal: Journal) -> bool:
    """Whether the leg's reference read at `read_ns` (None for none) confirms the GTT the
    journal's `row` is: by its state history, its latest state at or before that read was
    ACTIVE (a read of the GTT book showed it resting), so it had not fired by then (the
    reference's units hold the leg's, which a fire would have lowered). Its current row is
    not asked: one the session found gone after the read (TRIGGERED) rested at it all the
    same (the lead's ruling N5d-1). Raises JournalError when the journal cannot be read."""
    if read_ns is None or row.trigger_id is None:
        return False
    before = [state for state, _, at in journal.gtt_states(row.seq) if at <= read_ns]
    return bool(before) and before[-1] is GttState.ACTIVE


__all__ = ["NOT_CONFIRMED", "add_record_parts", "quiet_orders", "resting_gtt_orders"]
