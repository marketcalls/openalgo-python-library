"""The GTTs a same-day restart takes back (16-session-design 3.6; 20-positional-live 3; the
lead's ruling N3b-2, review finding 1 of unit N3b): each GTT the kernel restores from the
saved state, joined to the journal's GTT of the same strategy, day and kernel GTT id, so
the strategy's GTT map (`_venue_gtts.GttMap.take_back`) sends the kernel's later commands
about it and applies the follower's findings.

The state is saved after the loop takes a batch of commands and before the order worker
sends them, and again at each slice it releases; the journal is written before each GTT
call and with each answer (`_gtt_send`). So the journal tells what became of a call the
saved state still waits for (`settle`), by the kernel's state and the journal's GTT:

- Requested, none in the journal: its place never reached the worker; placed now.
- Requested, bound with the same terms: placed before the crash; confirmed
  (`apply_gtt_placed`) and taken back.
- Active, bound with the same terms: taken back. So is one the save holds Active that the
  kernel asked to modify or cancel since its restore (an order of the save the restart
  rejected, after which the kernel fits its stop again: the review of unit N5d, round 2):
  the loop sends that request once, with the kernel's other commands. So is one the journal
  shows triggered with no trigger ID: a place under way that a later day's start took as
  gone, its leg flat at the broker (`_gtt_follow_unanswered`; the lead's ruling 9 of
  2026-11-30), which the follower follows as gone.
- ModifyPending, bound with the resting terms: its modify never reached the worker; taken
  back and modified now.
- ModifyPending, bound with the modify's terms: modified before the crash; taken back
  and confirmed (`apply_gtt_modified`).
- ModifyPending, the journal's modifying (the crash caught the modify under way: sent and
  unanswered, or about to be sent, or answered and not yet noted): taken back, and its
  modify handed to the order worker, which settles it by the GTT book before anything is
  sent (`_gtt_send`, the review of unit N5d, round 3): resting on its terms, it is
  confirmed; on the terms from before it, the modify is sent again; anything else is an
  unanswered modify's (the replace of one that cannot be told, or the follower's).
- CancelPending, bound with the resting terms: its cancel never reached the worker; taken
  back and cancelled now.
- CancelPending, the journal's cancelled with the same terms: cancelled before the crash;
  taken back and confirmed (`apply_gtt_cancelled`), so the kernel goes on with what waited
  for the cancel (a target's exit). Left unsettled, that exit would never be sent, beside
  a stop the broker no longer holds (review finding 5 of round 3 of unit N3b). The same
  for the journal's ended (the start's read of the GTT book found it ended without firing,
  its cancel's answer lost at the crash: the review of unit N5d, round 2): the cancel's
  aim is met, and the finding on its way to the loop changes nothing more
  (`_venue_gtts`).
- Requested, the journal's not placed (refused by the broker, or never reached it): placed
  again; a second refusal is answered as one (`apply_gtt_refused`: the leg is exited and
  entries locked for the day), and a transient one is placed.
- At the broker (requested, resting, or with a modify or cancel waiting), the journal's
  fired (it fired after the save and the follower resolved it before the session stopped,
  the loop not yet: the lead's ruling N5d-5, a crash-point sweep's finding): taken back,
  and the follower's finding handed to the loop as it would have been, TRIGGERED with the
  child the journal binds (which the order worker follows again; the journal keeps it as
  it is), or CHILD_MISSED for its units at its child's limit, flagged `price_unverified`.
  The start counted the child's fills in the leg's journal position (`_restart_fired`).
- Requested, or ModifyPending (a replace's place after its cancel), the journal's
  requested and bound to no trigger ID (its place under way when the crash came: it may
  rest at the broker, which only a read of the GTT book can tell): settled by the order
  worker as an unanswered place (`_carry_restore.settle_place`; the lead's ruling N5a-5):
  one of its shape resting is bound, none with no fall since a reference from before the
  place is placed again once, anything else is unresolved. But a Requested stop GTT whose
  place the start found fired with its child (`fired`, `_restart_unanswered`; the review
  of unit N5d, round 4) is taken back placed, and its child handed to the loop as the
  follower's TRIGGERED finding, which the kernel follows as the leg's exit; nothing is
  sent for it.
- Anything else: unsettled.

"Bound" is a journal's GTT bound to the broker's trigger ID that has not ended (placed,
resting, or fired with its child not resolved, which the follower finds). The journal's
GTT of a restored one is the latest of the day's GTTs of the strategy with its kernel id
that has not ended, else the latest that has (`Journal.day_gtts`), else, for a GTT carried
from an earlier day, the one the saved state binds it to (`_carry_restore.gtt_bindings`).
A modify or cancel the crash caught under way, a GTT that fired or ended with its child
followed, or terms that agree with neither is **unsettled**: the GTT map sends nothing
more about it, the strategy's entries are locked with an ERROR alert naming it, and
nothing is exited (as for an unresolved GTT, 16-session-design 5.3): the user settles it
by hand.

Quantities are whole units, prices rupees. Run by the main thread at a restart.
"""

from __future__ import annotations

import datetime as dt
import enum
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .._engine import call
from ._carry_restore import settle_place
from ._gtt_followed import Followed, outcome_of
from ._gtt_types import PRICE_UNVERIFIED, GttEvent, GttNews, GttOutcome, GttRequest
from ._journal_gtt_rows import GttBinding, GttState
from ._plan_catch_up import INSTRUMENT
from ._session_gtts import lock_unresolved
from ._session_trader import Trader
from ._stops_gtt import overnight
from ._venue_gtts import GttMap

#: The kernel's states (the binding's `GTT_STATES`) of a GTT that has not ended.
_LIVE_STATES = frozenset({"Requested", "Active", "ModifyPending", "CancelPending", "Triggered"})
#: The kernel's states of a GTT at the broker, not fired.
AT_VENUE_STATES = frozenset({"Requested", "Active", "ModifyPending", "CancelPending"})
#: The journal's states of a GTT bound at the broker that has not ended.
_BOUND = frozenset({GttState.PLACED, GttState.ACTIVE, GttState.TRIGGERED})
#: The kernel's states of a GTT with a request of the kernel's waiting (a modify, a cancel).
_ASKED_SINCE = frozenset({"ModifyPending", "CancelPending"})
#: Half a paisa: two trigger prices closer than it are the same price.
_PAISA = 0.005


class Settle(enum.Enum):
    """What a restart does with one restored GTT (module docstring)."""

    PLACE = "place"
    CONFIRM_PLACE = "confirm_place"
    TAKE_BACK = "take_back"
    MODIFY = "modify"
    CONFIRM_MODIFY = "confirm_modify"
    CANCEL = "cancel"
    CONFIRM_CANCEL = "confirm_cancel"
    SETTLE_PLACE = "settle_place"
    SETTLE_MODIFY = "settle_modify"
    FIRED = "fired"
    FIRED_PLACE = "fired_place"
    UNSETTLED = "unsettled"


@dataclass(frozen=True)
class Settled:
    """What `settle` decided for a restored GTT, why when it is unsettled, and the child
    order of a place under way that the start found fired (FIRED_PLACE)."""

    settle: Settle
    why: str = ""
    child: str = ""


def settle(view: Mapping[str, Any], row: GttBinding | None) -> Settled:
    """What a restart does with the kernel's restored GTT `view` (an `Engine.gtt` dict of a
    GTT that has not ended) given the journal's GTT of it (`row`, None for none): module
    docstring's table."""
    state = view["state"]
    if row is not None and row.state.terminal:
        return _ended(view, row)
    bound = row is not None and row.state in _BOUND
    # A place under way a start took as gone has no trigger ID (`_gtt_follow_unanswered`).
    bound = bound and (row.trigger_id is not None or row.state is GttState.TRIGGERED)
    if state == "Requested" and row is None:
        return Settled(Settle.PLACE)
    under_way = row is not None and row.state is GttState.REQUESTED and row.trigger_id is None
    if state in ("Requested", "ModifyPending") and under_way:
        # A place, or a replace's place after its cancel, under way: settled (module docstring).
        return Settled(Settle.SETTLE_PLACE)
    if bound and state in ("Requested", "Active") and same_terms(view, row):
        return Settled(Settle.CONFIRM_PLACE if state == "Requested" else Settle.TAKE_BACK)
    if bound and state == "ModifyPending" and same_terms(view, row):
        return Settled(Settle.MODIFY)
    modifying = row is not None and row.state is GttState.MODIFYING and bool(row.trigger_id)
    if state == "ModifyPending" and modifying:
        return Settled(Settle.SETTLE_MODIFY)
    if bound and state == "ModifyPending" and same_terms(view["pending"], row):
        return Settled(Settle.CONFIRM_MODIFY)
    if bound and state == "CancelPending" and same_terms(view, row):
        return Settled(Settle.CANCEL)
    seen = "none in the journal" if row is None else f"the journal's says {row.state.value}"
    return Settled(Settle.UNSETTLED, f"the engine's GTT was {state} and {seen}")


def _ended(view: Mapping[str, Any], row: GttBinding) -> Settled:
    """What a restart does with the kernel's restored GTT `view` whose journal's GTT `row`
    has ended (module docstring's table)."""
    state = view["state"]
    ended = row.state in (GttState.CANCELLED, GttState.ENDED)
    if state == "CancelPending" and ended and same_terms(view, row):
        return Settled(Settle.CONFIRM_CANCEL)
    if state == "Requested" and row.state is GttState.NOT_PLACED:
        return Settled(Settle.PLACE)
    if state in AT_VENUE_STATES and row.state is GttState.FIRED:
        return Settled(Settle.FIRED)
    return Settled(
        Settle.UNSETTLED, f"the engine's GTT was {state} and the journal's says {row.state.value}"
    )


def restore_gtts(
    session: Any,
    trader: Trader,
    bindings: Mapping[int, int] | None = None,
    saved: Mapping[int, str] | None = None,
    fired: Mapping[int, str] | None = None,
) -> None:
    """Take back `trader`'s restored GTTs (module docstring) and hand the order worker the
    calls that never reached it, after the kernel's restore and before its leg is
    protected; `session` is the `_session_loop.Session`, `bindings` the journal's GTT of
    each kernel GTT the saved state kept (`_carry_restore.gtt_bindings`), by which a GTT
    carried from an earlier day is found, and `saved` the kernel's state of each GTT the
    saved state holds, by kernel id (None: every GTT of the kernel, as it stands), and
    `fired` the child order of each stop GTT place under way the start found fired, by the
    journal's GTT (`_restart_unanswered`). A GTT
    the save holds Active that the kernel moved to a modify or cancel since (an order of
    the save the restart rejected, after which the kernel fits its stop again: the review
    of unit N5d, round 2) is taken back as the save holds it, and the loop sends the
    kernel's command once with the others. Used for a saved state of today only: a
    carry from an earlier day is taken back by `_carry_restore`, and a GTT the kernel made
    since the restore (the stop GTT of an entry whose fill the restore applied) goes out
    with the loop's commands, so it is not taken back here: taken back too, it would be
    placed twice. A GTT the strategy's GTT map holds already is left as it is."""
    gtts = trader.gtts
    if gtts is None or not overnight(trader):
        return
    views = [dict(v) for v in call(trader.engine.gtts, INSTRUMENT, trader.product)]
    views = [v for v in views if v["state"] in _LIVE_STATES and gtts.gtt(int(v["gtt_id"])) is None]
    if saved is not None:
        views = [_as_saved(v, saved) for v in views if int(v["gtt_id"]) in saved]
    if not views:
        return
    journal = session.parts.journal
    rows = journal_rows(journal, trader.name, session.parts.spec.day, bindings or {})
    requests: list[GttRequest] = []
    for view in views:
        row = rows.get(int(view["gtt_id"]))
        decided = settle(view, row)
        child = None if row is None else (fired or {}).get(row.seq)
        if decided.settle is Settle.SETTLE_PLACE and child and view["state"] == "Requested":
            decided = Settled(Settle.FIRED_PLACE, child=child)
        requests += _apply(session, trader, gtts, view, row, decided)
        session.event(
            "gtt_restored", strategy=trader.name, gtt=view["gtt_id"], settle=decided.settle.value
        )
    session.hand_over(requests)


def _as_saved(view: dict[str, Any], saved: Mapping[int, str]) -> dict[str, Any]:
    """`view` as the save holds its GTT when the save holds it Active and the kernel has
    asked for a modify or cancel of it since (`restore_gtts`): that request is the loop's
    to send with the kernel's commands, never the restart's."""
    if saved[int(view["gtt_id"])] == "Active" and view["state"] in _ASKED_SINCE:
        return {**view, "state": "Active", "pending": None}
    return view


def _apply(
    session: Any,
    trader: Trader,
    gtts: GttMap,
    view: dict[str, Any],
    row: GttBinding | None,
    decided: Settled,
) -> list[GttRequest]:
    """Apply one decision (module docstring) to `trader`'s GTT map `gtts`; the GTT calls to
    send now."""
    gtt_id = int(view["gtt_id"])
    if decided.settle is Settle.PLACE:
        return gtts.requests({**view, "command": "place_gtt"})
    if decided.settle is Settle.SETTLE_PLACE and row is not None:
        return settle_place(gtts, view, row)
    if decided.settle is Settle.FIRED_PLACE and row is not None:
        # Its place reached the broker and it fired while no session ran: the kernel takes
        # it placed, then its child as the leg's exit (`_restart_unanswered`).
        gtts.take_back(view, seq=row.seq, trigger_id="", unsettled=False)
        call(trader.engine.apply_gtt_placed, gtt_id)
        found = outcome_of(Followed(row), GttEvent.TRIGGERED, order_id=decided.child)
        session.parts.inbox.put(GttNews(found))
        return []
    seq = None if row is None else row.seq
    trigger_id = "" if row is None or row.trigger_id is None else row.trigger_id
    unsettled = decided.settle is Settle.UNSETTLED
    settling = decided.settle is Settle.SETTLE_MODIFY
    gtts.take_back(view, seq=seq, trigger_id=trigger_id, unsettled=unsettled, settling=settling)
    if unsettled:
        kind = "stop GTT" if view["purpose"] == "stop" else "GTT order"
        name = f"{kind} {trigger_id}" if trigger_id else f"{kind} g{gtt_id}"
        lock_unresolved(
            session, trader, f"{name} cannot be taken back by the restart ({decided.why})"
        )
        return []
    if decided.settle is Settle.FIRED and row is not None:
        if view["state"] == "Requested":
            # Its place answered before it fired: the kernel takes it placed first.
            call(trader.engine.apply_gtt_placed, gtt_id)
        session.parts.inbox.put(GttNews(_fired_finding(session.parts.journal, row)))
        return []
    if decided.settle is Settle.CONFIRM_PLACE:
        call(trader.engine.apply_gtt_placed, gtt_id)
    elif decided.settle is Settle.CONFIRM_CANCEL:
        call(trader.engine.apply_gtt_cancelled, gtt_id)
    elif decided.settle is Settle.CONFIRM_MODIFY:
        call(trader.engine.apply_gtt_modified, gtt_id)
    elif decided.settle in (Settle.MODIFY, Settle.SETTLE_MODIFY):
        return gtts.requests({**view["pending"], "command": "modify_gtt", "gtt_id": gtt_id})
    elif decided.settle is Settle.CANCEL:
        return gtts.requests({**view, "command": "cancel_gtt"})
    return []


def _fired_finding(journal: Any, row: GttBinding) -> GttOutcome:
    """The finding the GTT follower made of `row` (the journal's GTT, FIRED) before the
    session stopped, which the loop had not applied (module docstring): TRIGGERED with its
    bound child, or, with none bound, CHILD_MISSED for its units at its child's limit,
    flagged `price_unverified` (the trade book's price the follower may have used is not
    in the journal). Raises JournalError when the journal cannot be read."""
    child = journal.gtt_child(row.seq)
    followed = Followed(row)
    if child is not None:
        return outcome_of(followed, GttEvent.TRIGGERED, order_id=child.order_id)
    terms = row.terms
    return outcome_of(
        followed,
        GttEvent.CHILD_MISSED,
        units=terms.quantity,
        price=terms.limit_price,
        flags=(PRICE_UNVERIFIED,),
    )


def journal_rows(
    journal: Any, strategy: str, day: dt.date, bindings: Mapping[int, int]
) -> dict[int, GttBinding]:
    """The journal's GTT of each kernel GTT of `strategy`'s session of `day`, by kernel id
    (module docstring): the latest of the day's that has not ended, else the latest that
    has, else the one `bindings` (kernel id to journal `seq`) bind it to. Raises
    JournalError when the journal cannot be read."""
    of_day = journal.day_gtts(strategy, day=day)
    rows = {row.gtt_id: row for row in of_day if row.state.terminal}
    rows.update({row.gtt_id: row for row in of_day if not row.state.terminal})
    for gtt_id, seq in bindings.items():
        if gtt_id not in rows and (carried := journal.gtt(seq)) is not None:
            rows[gtt_id] = carried
    return rows


def same_terms(terms: Mapping[str, Any] | None, row: GttBinding | None) -> bool:
    """Whether the kernel's `terms` are the journal's GTT's: side, units and trigger (the
    limit is the broker's own rounding, 20-positional-live 3.6)."""
    if terms is None or row is None:
        return False
    return (
        terms["side"] == row.terms.side
        and round(float(terms["quantity_units"])) == row.terms.quantity
        and abs(float(terms["trigger_price"]) - row.terms.trigger_price) < _PAISA
    )


__all__ = [
    "AT_VENUE_STATES",
    "Settle",
    "Settled",
    "journal_rows",
    "restore_gtts",
    "same_terms",
    "settle",
]
