"""The GTT map of one strategy's kernel session (20-positional-live 2 and 3; the lead's
ruling N3b-2): the kernel's GTT commands turned into the order worker's GTT requests, and
each GTT answer and finding of the worker turned into the one kernel call it calls for, in
the style of the venue map's orders (`venue_map`).

- **Commands to requests.** A "place_gtt" becomes a `GttRequest` (purpose STOP for a
  leg's stop, ENTRY for a strategy's GTT order, which the command names by its order id;
  the trigger's side of the price as `Direction`, which the worker sends in OpenAlgo's
  field of that side, 3.6). A "modify_gtt" or "cancel_gtt" names the journal's GTT the
  place's answer bound (`seq`): one made before that answer waits here, in order, and
  goes with it. A trailing modify (the same units) is ADJUST, any other change of a stop
  PROTECT, as an order's (`_venue_requests`); every change of a GTT entry is ADJUST. A
  place of a GTT this map sent already is that same place: nothing more is sent, with a
  warning in the log, never a session-ending error (the lead's ruling N5d-9).
- **Answers to kernel calls.** PLACED `apply_gtt_placed` (a place a restart settled as
  the kernel holds it: `_venue_gtt_known.GttTakeBack.placed`); REFUSED of a place
  `apply_gtt_refused` (a leg's stop: the kernel exits the leg and locks the day's entries,
  decision 11.7); REFUSED of a modify (its replacement was refused, the old GTT
  cancelled: nothing rests) `apply_gtt_modify_refused`, then `apply_gtt_cancelled`, after
  which the kernel places the leg's stop again (a second refusal exits it); MODIFIED,
  MODIFY_REFUSED, CANCELLED and CANCEL_REFUSED their calls; UNRESOLVED none: the session
  locks the strategy's entries and alerts (`_session_gtts`), never an exit (a carried
  place under way the settle could not tell is then unsettled: `_carried_place`). The
  answer to a modify or cancel of a GTT the kernel holds fired (its fire found while the
  call waited: a restart's settle of a modify the crash caught under way, the review of
  unit N5d, round 4) changes nothing: the kernel follows its child; nor does one of a GTT
  the kernel holds ended (the follower's finding that it ended outside the session went
  to the loop first, round 5). A GTT whose modify waits for its answer that fired on the
  modify's units takes the modify as made before its fire (`fired_on_modify`).
- **Findings to kernel calls.** TRIGGERED and CHILD_MISSED `apply_gtt_triggered`, whose
  child order the session binds (`_session_gtts`); EXPIRED and REJECTED
  `apply_gtt_ended`; ENDED_OUTSIDE `apply_gtt_cancelled` as not asked for, after which
  the kernel places the stop again or exits flagged `stop_crossed`; IN_FLIGHT and
  RESTING none; MISMATCH and OTHER_TERMS none: the session locks and alerts. A finding
  is about a kernel GTT only when it names the kernel's GTT id and the journal's GTT bound
  to it (`gtt_found`): kernel GTT ids start again at 1 with each kernel session, and the
  follower follows the journal's GTTs of every day. Each finding is kept as the GTT's
  latest (`KernelGtt.finding`). A finding that a GTT ended about one the kernel holds
  ended already (a restart confirmed its cancel by the journal, which the start's read
  ended) changes nothing.
- **A restart** and a GTT carried from an earlier day: `_venue_gtt_known.GttTakeBack`.

A result call the kernel refuses (`VenueRefusalError`) is reported in the result
(`GttHandled.refused`), never swallowed: the session alerts and locks. Quantities are
whole units, prices rupees, times UTC nanoseconds. Used by the loop only.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from ..errors import LiveError, VenueRefusalError
from ._gtt_types import (
    BindGttChild,
    Direction,
    GttAction,
    GttAnswer,
    GttAnswerKind,
    GttEvent,
    GttOutcome,
    GttRequest,
)
from ._journal_gtt_rows import GttTerms
from ._types import LOGGER_NAME, Now, Purpose
from ._venue_gtt_handled import APPLIED, GttApplied, GttHandled, refusal_words
from ._venue_gtt_known import GttTakeBack, KernelGtt, gtt_terms
from ._venue_requests import Priority

logger = logging.getLogger(LOGGER_NAME)

#: The kernel's GTT commands (the binding's `gtts` module).
GTT_COMMANDS = frozenset({"place_gtt", "modify_gtt", "cancel_gtt"})
#: How a GTT that ended at the venue is named to `apply_gtt_ended` (the binding's
#: `GTT_ENDS`).
_ENDS = {GttEvent.EXPIRED: "expired", GttEvent.REJECTED: "rejected"}
_ACTIONS = {"place_gtt": GttAction.PLACE, "modify_gtt": GttAction.MODIFY}
#: The kernel's states of a GTT that ended without firing (the binding's `GTT_STATES`).
_KERNEL_ENDED = frozenset({"Canceled", "Rejected", "VenueEnded", "Expired"})
#: The kernel call of each answer that is one call alone.
_CALLS = {
    GttAnswerKind.MODIFY_REFUSED: "apply_gtt_modify_refused",
    GttAnswerKind.CANCELLED: "apply_gtt_cancelled",
    GttAnswerKind.CANCEL_REFUSED: "apply_gtt_cancel_refused",
}
#: The kernel's states of a GTT that fired, its child working or ended.
_KERNEL_FIRED = frozenset({"Triggered", "ChildFilled", "ChildCanceled"})
#: The answers to a modify or cancel, which a GTT that fired takes no more.
_CHANGES = frozenset({GttAnswerKind.MODIFIED, *_CALLS})


class GttMap(GttTakeBack):
    """The GTT map of `engine` (an `Engine.session`), the session of strategy `strategy`
    (module docstring): `markets` are its instruments' (symbol, exchange) in registration
    order, `product` the strategy's, `request_ids` the session's request numbers (shared
    with every venue map), `now` gives UTC nanoseconds."""

    def __init__(
        self,
        engine: Any,
        *,
        strategy: str,
        markets: Sequence[tuple[str, str]],
        product: str,
        request_ids: Iterator[int],
        now: Now,
    ) -> None:
        self._engine = engine
        self._strategy = strategy
        self._markets = tuple(markets)
        self._product = product
        self._request_ids = request_ids
        self._now = now
        self._gtts: dict[int, KernelGtt] = {}

    def gtt(self, gtt_id: int) -> KernelGtt | None:
        """What the session knows of kernel GTT `gtt_id`, or None."""
        return self._gtts.get(gtt_id)

    def handed(self, request: GttRequest) -> None:
        """`request` was handed to the order worker: a cancel's GTT may be cancelled at the
        broker from now (`KernelGtt.cancel_sent`), and a place waits for its answer from
        now (`KernelGtt.placing_ns`; one the exit guard holds has not been handed over). A
        restart's settle of a place under way at the crash (`seq` given) is not a place
        sent now: the worker settles it by the GTT book before anything is sent for the
        leg (20-positional-live 3.1 "Unanswered calls"), which may take until the window
        in which OpenAlgo could still be working on the place sent before the crash has
        passed, so the deadline of a stop never confirmed (`_stops_deadline`) does not run
        for it: its exit would cancel the very stop the settle confirms."""
        known = self._gtts.get(request.gtt_id)
        if known is None:
            return
        if request.action is GttAction.CANCEL:
            known.cancel_sent = True
        elif request.action is GttAction.PLACE and request.seq is None:
            known.placing_ns = self._now()

    def gtt_found(self, outcome: GttOutcome) -> KernelGtt | None:
        """What the session knows of the kernel GTT a follower's finding is about: kernel
        GTT `outcome.gtt_id` when the journal's GTT bound to it is `outcome.seq`, else None
        (a GTT of another kernel session, such as an earlier day's, may have the same
        kernel id: module docstring)."""
        known = self._gtts.get(outcome.gtt_id)
        return known if known is not None and known.seq == outcome.seq else None

    def gtt_of_child(self, kernel_order: int) -> KernelGtt | None:
        """The GTT whose child the kernel follows as `kernel_order`, or None."""
        return next((known for known in self._gtts.values() if known.child == kernel_order), None)

    def placing(self) -> list[tuple[int, int]]:
        """(kernel GTT, since when its place waits, UTC ns) of each leg's stop GTT whose
        place was handed over and not answered yet, in GTT order."""
        return sorted(
            (gtt_id, known.placing_ns)
            for gtt_id, known in self._gtts.items()
            if known.placing_ns is not None and known.purpose is Purpose.STOP
        )

    # ----- commands to requests --------------------------------------------------------

    def requests(self, command: Mapping[str, Any]) -> list[GttRequest]:
        """The order worker's requests for one of the kernel's GTT commands: none for a
        modify or cancel that waits for its place's answer, for a GTT a restart left
        unsettled, nor for a place of a GTT this map sent already (module docstring).
        Raises LiveError for a command this map cannot send."""
        kind, gtt_id = command.get("command"), int(command["gtt_id"])
        unsettled = self._gtts.get(gtt_id)
        if unsettled is not None and unsettled.unsettled:
            logger.warning(
                "%s: kernel GTT g%d was left unsettled by the restart: its %s is not sent",
                self._strategy,
                gtt_id,
                kind,
            )
            return []
        if kind == "place_gtt":
            if gtt_id in self._gtts:
                logger.warning(
                    "%s: kernel GTT g%d was handed for placing again: it is the place sent "
                    "already, so nothing more is sent",
                    self._strategy,
                    gtt_id,
                )
                return []
            purpose = Purpose.STOP if command.get("order_id") is None else Purpose.ENTRY
            self._gtts[gtt_id] = KernelGtt(purpose, gtt_terms(command))
            return [self._request(command, None)]
        known = self._gtts.get(gtt_id)
        if known is None or kind not in ("modify_gtt", "cancel_gtt"):
            raise LiveError(f"the kernel handed a GTT command this map cannot send: {command!r}")
        if known.seq is None:
            known.deferred.append(command)
            return []
        return [self._request(command, known.seq)]

    def _request(self, command: Mapping[str, Any], seq: int | None) -> GttRequest:
        gtt_id = int(command["gtt_id"])
        known = self._gtts[gtt_id]
        terms = gtt_terms(command)
        action = _ACTIONS.get(str(command["command"]), GttAction.CANCEL)
        symbol, exchange = self._markets[int(command["instrument"])]
        request = GttRequest(
            request_id=next(self._request_ids),
            action=action,
            purpose=known.purpose,
            strategy=self._strategy,
            gtt_id=gtt_id,
            symbol=symbol,
            exchange=exchange,
            product=str(command["product"]),
            side=terms.side,
            trigger_price=terms.trigger_price,
            limit_price=terms.limit_price,
            quantity=terms.quantity,
            direction=Direction.BELOW if command["trigger_below"] else Direction.ABOVE,
            priority=_priority(known, action, terms),
            seq=seq,
        )
        if action is not GttAction.CANCEL:
            known.asked = terms
        return request

    # ----- answers and findings --------------------------------------------------------

    def answered(self, answer: GttAnswer) -> GttHandled:
        """Apply the order worker's answer to one of this map's GTT requests (module
        docstring)."""
        request = answer.request
        known = self._gtts.get(request.gtt_id)
        if known is None:
            raise LiveError(f"GTT answer of g{request.gtt_id}, which {self._strategy} never placed")
        kind, gtt_id = answer.kind, request.gtt_id
        known.settling = False
        if request.action is GttAction.CANCEL:
            known.cancel_sent = False
        if kind in _CHANGES and (self._fired(gtt_id) or self._ended(gtt_id)):
            logger.info(
                "%s: GTT g%d fired or ended before the answer to its %s (%s): nothing applied",
                self._strategy,
                gtt_id,
                request.action.value,
                kind.value,
            )
            return GttHandled(GttApplied.NOTHING)
        if kind is GttAnswerKind.UNRESOLVED:
            known.placing_ns = None
            # A place carried from an earlier day under way rests in the kernel (its
            # restore rests every GTT): one the settle could not tell is unsettled, so no
            # line or record calls it confirmed and nothing more is sent about it.
            known.unsettled = known.unsettled or _carried_place(self._engine, request)
            return GttHandled(GttApplied.UNRESOLVED)
        if kind in (GttAnswerKind.PLACED, GttAnswerKind.MODIFIED):
            known.seq, known.trigger_id, known.placing_ns = answer.seq, answer.trigger_id, None
            placed = kind is GttAnswerKind.PLACED
            call = self.placed if placed else self.modified
            applied = GttApplied.PLACED if placed else GttApplied.MODIFIED
            return GttHandled(applied, self._released(known), refused=self._call(call, gtt_id))
        if kind is GttAnswerKind.REFUSED:
            known.placing_ns, known.deferred = None, []
            if request.action is GttAction.PLACE:
                return GttHandled(GttApplied.REFUSED, refused=self._call(self._refused, gtt_id))
            refused = self._call(self._engine.apply_gtt_modify_refused, gtt_id)
            refused = refused or self._call(self._engine.apply_gtt_cancelled, gtt_id)
            return GttHandled(GttApplied.REFUSED, refused=refused)
        applied = APPLIED[kind]
        call = getattr(self._engine, _CALLS[kind])
        return GttHandled(applied, refused=self._call(call, gtt_id))

    def found(self, outcome: GttOutcome) -> GttHandled:
        """Apply a finding of the GTT follower about one of this map's GTTs (module
        docstring). A finding about a GTT this session never placed nor took back (one of
        an earlier day the follower follows from the journal, though its kernel id may be
        one of this session's: unit N5 restores those), or one a restart left unsettled,
        changes nothing in the kernel."""
        known = self.gtt_found(outcome)
        event, gtt_id = outcome.event, outcome.gtt_id
        if known is not None:
            known.finding = event
        if known is None or known.unsettled:
            logger.warning(
                "%s: GTT %s (%s) is not one this session placed: nothing applied",
                self._strategy,
                outcome.trigger_id,
                event.value,
            )
            return GttHandled(GttApplied.NOTHING)
        if event in (GttEvent.TRIGGERED, GttEvent.CHILD_MISSED):
            return self._triggered(known, outcome)
        if event in (*_ENDS, GttEvent.ENDED_OUTSIDE) and self._ended(gtt_id):
            logger.info(
                "%s: GTT %s (%s) has ended in the engine already: nothing applied",
                self._strategy,
                outcome.trigger_id,
                event.value,
            )
            return GttHandled(GttApplied.NOTHING)
        if event in _ENDS:
            refused = self._call(self._engine.apply_gtt_ended, gtt_id, _ENDS[event])
            return GttHandled(GttApplied.ENDED, refused=refused)
        if event is GttEvent.ENDED_OUTSIDE:
            refused = self._call(self._engine.apply_gtt_cancelled, gtt_id)
            return GttHandled(GttApplied.ENDED_OUTSIDE, refused=refused)
        if event in (GttEvent.MISMATCH, GttEvent.OTHER_TERMS):
            return GttHandled(GttApplied.UNRESOLVED)
        return GttHandled(GttApplied.NOTHING)

    def _triggered(self, known: KernelGtt, outcome: GttOutcome) -> GttHandled:
        """The kernel follows the fired GTT's child as an order of its own; a child found
        is bound in the journal by the order worker (`BindGttChild`). A GTT whose modify
        waits for its answer that fired on the modify's units (`fired_on_modify`) takes
        the modify as made first, so the child is followed on the terms it fired on."""
        try:
            if fired_on_modify(self._engine.gtt(outcome.gtt_id), outcome.units):
                self._engine.apply_gtt_modified(outcome.gtt_id)
            child = int(self._engine.apply_gtt_triggered(outcome.gtt_id, self._now()))
        except VenueRefusalError as error:
            return GttHandled(GttApplied.NOTHING, refused=refusal_words(outcome.gtt_id, error))
        known.child = child
        if outcome.event is GttEvent.CHILD_MISSED:
            return GttHandled(GttApplied.CHILD_MISSED, child=child)
        bind = BindGttChild(outcome.seq, outcome.order_id, child)
        return GttHandled(GttApplied.TRIGGERED, (bind,), child=child)

    def _refused(self, gtt_id: int) -> None:
        self._engine.apply_gtt_refused(gtt_id)

    def _ended(self, gtt_id: int) -> bool:
        """Whether the kernel holds GTT `gtt_id` ended: neither at the venue nor fired."""
        view = self._engine.gtt(gtt_id)
        return view is not None and view["state"] in _KERNEL_ENDED

    def _fired(self, gtt_id: int) -> bool:
        """Whether the kernel holds GTT `gtt_id` fired: its child working or ended."""
        view = self._engine.gtt(gtt_id)
        return view is not None and view["state"] in _KERNEL_FIRED

    def _released(self, known: KernelGtt) -> tuple[GttRequest, ...]:
        deferred, known.deferred = known.deferred, []
        return tuple(self._request(command, known.seq) for command in deferred)

    def _call(self, call: Callable[..., Any], gtt_id: int, *args: Any) -> str:
        """Make a result call on kernel GTT `gtt_id`: "" when the kernel took it, else
        the words of its refusal (module docstring)."""
        try:
            call(gtt_id, *args)
        except VenueRefusalError as error:
            return refusal_words(gtt_id, error)
        return ""


def fired_on_modify(view: Mapping[str, Any] | None, units: int) -> bool:
    """Whether a kernel GTT (its `view`, None for an unknown one) whose modify waits for
    its answer fired on that modify's terms: the child order the follower found, or the
    leg's move it took as a missed child, is for `units`, the modify's units and not the
    ones it rests with (a partial exit's cut that reached the broker, its answer lost at a
    crash; the review of unit N5d, round 5, finding 3). A modify of the same units (a
    trail) changes no units, so the child is followed on them either way."""
    if view is None or view["state"] != "ModifyPending" or not units:
        return False
    pending = view.get("pending")
    if pending is None:
        return False
    resting = round(float(view["quantity_units"]))
    return round(float(pending["quantity_units"])) == units != resting


def _carried_place(engine: Any, request: GttRequest) -> bool:
    """Whether `request` settles a place under way (`seq` given) of a GTT the kernel holds
    resting: one carried from an earlier day, which the restore rests whatever its place's
    answer (`_carry_restore.settle_place`)."""
    if request.action is not GttAction.PLACE or request.seq is None:
        return False
    view = engine.gtt(request.gtt_id)
    return view is not None and view["state"] == "Active"


def _priority(known: KernelGtt, action: GttAction, terms: GttTerms) -> Priority:
    """A strategy's GTT order is ADJUST (its place ENTER); a leg's stop PROTECT, but a
    trailing modify (the same units) ADJUST."""
    if known.purpose is not Purpose.STOP:
        return Priority.ENTER if action is GttAction.PLACE else Priority.ADJUST
    trailing = action is GttAction.MODIFY and terms.quantity == known.asked.quantity
    return Priority.ADJUST if trailing else Priority.PROTECT


__all__ = ["GTT_COMMANDS", "GttMap", "fired_on_modify"]
