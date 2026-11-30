"""A CNC or NRML leg's stop GTT as the stops supervisor sees it (20-positional-live 2 and
10.4; 16-session-design 4.2; the lead's ruling N3b-2): the leg's stop is a SINGLE GTT the
broker holds, not a stop order, so what covers the leg, whether it ever had a stop, and how
its stop is named in an alert or a line are read from the kernel's GTTs of the position
(`Engine.gtts`) and the strategy's GTT map (`_venue_gtts`, the broker's trigger ID).

- **Covered**: the units of the leg's stop GTTs that rest confirmed (the kernel's
  "Active", and "ModifyPending", whose old terms rest until the modify's answer). One
  whose cancel was handed to the order worker covers nothing (the broker may have
  cancelled it already; `_venue_gtt_known.KernelGtt.cancel_sent`), nor one not confirmed yet
  ("Requested", or a place carried from an earlier day under way, which the kernel's
  restore rests and the start settles: `_awaiting`, the review of unit N5d, round 3, its
  words those of one not confirmed yet), nor one the close's read of the GTT book did not
  confirm after the
  kernel's session closed (`KernelGtt.unconfirmed`, `_session_carry`: the kernel still
  holds it as resting); one whose cancel the kernel decided and the session never handed
  over (after a guard lock) still rests.
- **Reported**: a stop GTT a restart could not tell where it stands
  (`KernelGtt.unsettled`: its entries locked with an ERROR alert) still covers the leg
  for the stops supervisor, which must not exit or protect around it, but no line, alert
  or result calls it confirmed: it may have been cancelled or have fired at the broker,
  so the books come first (`gtt_words`, `gtt_unconfirmed`, `gtt_unsettled`). Nor is one
  the GTT follower last found gone from the book or not told apart (`_gone`: its latest
  finding in flight or a mismatch, which the kernel still holds resting) called confirmed
  while that stands (the review of unit N5d, round 3: a start's line named a carried stop
  GTT confirmed that the start's own read had found gone). The unprotected windows count
  the units of either as uncovered, with its reason (`gtt_untold`; the review of unit N5d,
  round 4: a next day whose start could not tell its place under way was summed as 2 s
  unprotected in a session with no stop at the broker), and so does the supervisor's count
  of the units its stops cover (`StopsSupervisor.covered`, `gtt_confirmed_cover`), which
  counts only a stop GTT a read showed resting or whose call the broker answered (the lead's
  ruling 2 of 2026-11-30); the cover of the leg's state (`gtt_cover`), which keeps a second
  stop from being placed beside it, still counts them.
- **Guarded**: the leg was given a stop GTT, resting, ended or fired.
- **Waiting**: a stop GTT's place or modify waits for its answer; **cancelling**: a stop
  GTT's cancel does.

Quantities are whole units, prices rupees. Used by the loop only.
"""

from __future__ import annotations

from typing import Any

from .._engine import call
from .._products import OVERNIGHT_PRODUCTS
from ._gtt_types import GttEvent
from ._plan_catch_up import INSTRUMENT

#: The kernel's states (the binding's `GTT_STATES`) of a stop GTT that rests confirmed,
#: one not confirmed yet, and one whose cancel waits for its answer.
RESTING = frozenset({"Active", "ModifyPending"})
REQUESTED = "Requested"
CANCEL_PENDING = "CancelPending"
#: The GTT follower's findings of a stop GTT the kernel still holds resting that say it
#: went from the book or cannot be told apart (`_gone`).
_MAY_BE_GONE = frozenset({GttEvent.IN_FLIGHT, GttEvent.MISMATCH})
#: The unprotected windows' reasons of a leg covered only by a stop GTT a restart could not
#: tell, or by one the follower last found gone (`gtt_untold`).
STOP_GTT_UNTOLD = "stop GTT the restart could not tell"
STOP_GTT_GONE = "stop GTT gone from the GTT book"
#: What a carried leg whose stop GTT the close did not confirm asks of the operator.
PLACE_GTT_BY_HAND = "place its stop GTT in OpenAlgo by hand before the next open"
#: The same in a line of a leg left open, which the operator reads once the session ended:
#: a stop GTT gone from the book may have fired, so the books come first.
CHECK_THEN_PLACE = f"check the order book and the position, then {PLACE_GTT_BY_HAND}"


def overnight(trader: Any) -> bool:
    """Whether `trader` trades CNC or NRML: its leg is carried overnight, never squared off
    (its stop is a GTT unless it chose `positional_stops="rearm_daily"`, `stop_gtt`)."""
    return trader.product in OVERNIGHT_PRODUCTS


def stop_gtt(trader: Any) -> bool:
    """Whether `trader`'s leg stop is a SINGLE GTT at the broker: a CNC or NRML strategy
    with `positional_stops="gtt"`. With `"rearm_daily"` its stop is a day stop order, as an
    MIS leg's is, and the supervisor follows it as one (20-positional-live 6)."""
    return overnight(trader) and trader.part.spec.stop_gtt


def stop_gtts(trader: Any) -> list[dict[str, Any]]:
    """The kernel's stop GTTs of `trader`'s position, in GTT order (its kernel session
    answers the query after its close too)."""
    gtts = call(trader.engine.gtts, INSTRUMENT, trader.product)
    return [gtt for gtt in gtts if gtt["purpose"] == "stop"]


def gtt_guarded(trader: Any) -> bool:
    """Whether `trader`'s leg was given a stop GTT (module docstring)."""
    return bool(stop_gtts(trader))


def gtt_cover(trader: Any) -> int:
    """The units the leg's confirmed stop GTTs cover at the broker (module docstring)."""
    return sum(round(gtt["quantity_units"]) for gtt in resting_gtts(trader))


def gtt_confirmed_cover(trader: Any) -> int:
    """The units the leg's stop GTTs cover that a read showed resting or whose call the
    broker answered: `gtt_cover` less the units no line calls confirmed (`gtt_untold`;
    module docstring)."""
    return gtt_cover(trader) - gtt_untold(trader)[0]


def resting_gtts(trader: Any) -> list[dict[str, Any]]:
    """The leg's stop GTTs that rest confirmed at the broker (module docstring)."""
    return [gtt for gtt in stop_gtts(trader) if _rests(trader, gtt)]


def _rests(trader: Any, gtt: dict[str, Any]) -> bool:
    if _unconfirmed(trader, gtt) or _awaiting(trader, gtt):
        return False
    if gtt["state"] in RESTING:
        return True
    return gtt["state"] == CANCEL_PENDING and not _cancel_sent(trader, gtt)


def _unconfirmed(trader: Any, gtt: dict[str, Any]) -> str:
    """Why the close's read did not confirm `gtt`, or "" (module docstring)."""
    known = None if trader.gtts is None else trader.gtts.gtt(int(gtt["gtt_id"]))
    return "" if known is None else known.unconfirmed


def _gone(trader: Any, gtt: dict[str, Any]) -> bool:
    """Whether the GTT follower's latest finding of `gtt` says it went from the book or
    cannot be told apart, while the kernel still holds it resting (module docstring)."""
    known = None if trader.gtts is None else trader.gtts.gtt(int(gtt["gtt_id"]))
    return known is not None and known.finding in _MAY_BE_GONE


def _awaiting(trader: Any, gtt: dict[str, Any]) -> bool:
    """Whether `gtt` rests in the kernel only as a place carried under way that the start
    settles and has not answered (module docstring): its place was handed over again, no
    answer bound it, and the restart did not leave it unsettled; or whether a restart
    settles a modify of it the crash caught under way (`KernelGtt.settling`), its terms at
    the broker not known until that is answered."""
    known = None if trader.gtts is None else trader.gtts.gtt(int(gtt["gtt_id"]))
    if known is None or known.unsettled:
        return False
    return known.settling or (known.seq is None and gtt["state"] == "Active")


def _unsettled(trader: Any, gtt: dict[str, Any]) -> bool:
    """Whether a restart could not tell where `gtt` stands (module docstring)."""
    known = None if trader.gtts is None else trader.gtts.gtt(int(gtt["gtt_id"]))
    return known is not None and known.unsettled


def _cancel_sent(trader: Any, gtt: dict[str, Any]) -> bool:
    known = None if trader.gtts is None else trader.gtts.gtt(int(gtt["gtt_id"]))
    return known is not None and known.cancel_sent


def gtt_gone(trader: Any) -> bool:
    """Whether a stop GTT of the leg the stops supervisor counts as resting is one the
    follower last found gone or not told apart (`_gone`): no line calls it confirmed."""
    return any(_gone(trader, gtt) for gtt in resting_gtts(trader))


def gtt_untold(trader: Any) -> tuple[int, str]:
    """The units of the leg's stop GTTs the supervisor counts as resting that no line
    calls confirmed, one a restart could not tell or one the follower last found gone, and
    the reason of the unprotected window they leave ("" for none; module docstring)."""
    if not stop_gtt(trader):
        return 0, ""
    resting = resting_gtts(trader)
    unsettled = [gtt for gtt in resting if _unsettled(trader, gtt)]
    gone = [gtt for gtt in resting if _gone(trader, gtt) and not _unsettled(trader, gtt)]
    units = sum(round(gtt["quantity_units"]) for gtt in (*unsettled, *gone))
    reason = STOP_GTT_UNTOLD if unsettled else STOP_GTT_GONE if gone else ""
    return units, reason


def gtt_waiting(trader: Any) -> bool:
    """Whether a stop GTT of the leg waits for the answer to its place or modify."""
    return any(
        gtt["state"] in (REQUESTED, "ModifyPending") or _awaiting(trader, gtt)
        for gtt in stop_gtts(trader)
    )


def gtt_cancelling(trader: Any) -> bool:
    """Whether a stop GTT of the leg waits for the answer to a cancel handed over."""
    return any(
        gtt["state"] == CANCEL_PENDING and _cancel_sent(trader, gtt) for gtt in stop_gtts(trader)
    )


def gtt_words(trader: Any) -> str:
    """The leg's stop GTT in an alert's words: confirmed (its trigger ID, trigger and
    units, and the trigger and units it is being modified to while a modification waits
    for the broker's answer), one a restart could not tell where it stands, being
    cancelled, not confirmed yet, or "" for none."""
    gtts = stop_gtts(trader)
    resting = resting_gtts(trader)
    settled = [gtt for gtt in resting if not _unsettled(trader, gtt) and not _gone(trader, gtt)]
    if settled:
        gtt = settled[-1]
        words = (
            f"{_name(trader, gtt)} confirmed at the broker, trigger "
            f"{gtt['trigger_price']:.2f} for {round(gtt['quantity_units'])} units"
        )
        pending = gtt.get("pending") if gtt["state"] == "ModifyPending" else None
        if pending:
            words += (
                f", being modified to trigger {pending['trigger_price']:.2f} for "
                f"{round(pending['quantity_units'])} units"
            )
        return words
    gone = [gtt for gtt in resting if _gone(trader, gtt)]
    if gone:
        return (
            f"{_name(trader, gone[-1])} not confirmed at the broker: it went from the GTT "
            "book, and whether it fired is not known yet"
        )
    if resting:
        return (
            f"{_name(trader, resting[-1])} not confirmed at the broker: the restart could not "
            "tell whether it still rests"
        )
    if gtt_cancelling(trader):
        return f"{_name(trader, gtts[-1])} being cancelled, with no final word yet"
    unconfirmed = [gtt for gtt in gtts if _unconfirmed(trader, gtt)]
    if unconfirmed:
        gtt = unconfirmed[-1]
        return (
            f"{_name(trader, gtt)} not confirmed at the broker after the close "
            f"({_unconfirmed(trader, gtt)})"
        )
    if any(gtt["state"] == REQUESTED or _awaiting(trader, gtt) for gtt in gtts):
        return f"{_name(trader, gtts[-1])} not confirmed at the broker yet"
    return ""


def gtt_unconfirmed(trader: Any) -> bool:
    """Whether the leg has a stop GTT the close's read did not confirm, or one a restart
    could not tell where it stands, and none resting confirmed: its line asks the operator
    to check the books, then place it by hand."""
    resting = resting_gtts(trader)
    if any(not _unsettled(trader, gtt) and not _gone(trader, gtt) for gtt in resting):
        return False
    return bool(resting) or any(_unconfirmed(trader, gtt) for gtt in stop_gtts(trader))


def gtt_unsettled(trader: Any) -> bool:
    """Whether a stop GTT of the leg the stops supervisor counts as resting is one a
    restart could not tell where it stands (module docstring)."""
    return any(_unsettled(trader, gtt) for gtt in resting_gtts(trader))


def gtt_trigger_id(trader: Any) -> str:
    """The broker's trigger ID of the leg's latest stop GTT that rests confirmed, else of
    its latest one the close's read did not confirm, or ""."""
    named = resting_gtts(trader) or [g for g in stop_gtts(trader) if _unconfirmed(trader, g)]
    return _trigger_id(trader, named[-1]) if named else ""


def resting_order_words(trader: Any, kernel_order: int) -> str | None:
    """The line naming `trader`'s strategy GTT order resting as kernel order
    `kernel_order` (a `validity="gtt"` entry) that a safe stop cancels with the entries
    (the lead's ruling N5d-8 (b)), or None when that order rests as no GTT."""
    if not overnight(trader):
        return None
    gtts = call(trader.engine.gtts, INSTRUMENT, trader.product)
    for gtt in gtts:
        if gtt["purpose"] != "stop" and gtt.get("order_id") == kernel_order:
            trigger_id = _trigger_id(trader, gtt)
            named = f"GTT order {trigger_id}" if trigger_id else "GTT order"
            return (
                f"{trader.name}: the stop cancels its {named} ({gtt['side']} "
                f"{round(gtt['quantity_units'])} {trader.symbol} {trader.exchange}, trigger "
                f"{float(gtt['trigger_price']):.2f}), which rested at the broker as an entry"
            )
    return None


def _trigger_id(trader: Any, gtt: dict[str, Any]) -> str:
    known = None if trader.gtts is None else trader.gtts.gtt(int(gtt["gtt_id"]))
    return "" if known is None else known.trigger_id


def _name(trader: Any, gtt: dict[str, Any]) -> str:
    trigger_id = _trigger_id(trader, gtt)
    return f"stop GTT {trigger_id}" if trigger_id else "stop GTT"


__all__ = [
    "CANCEL_PENDING",
    "CHECK_THEN_PLACE",
    "PLACE_GTT_BY_HAND",
    "REQUESTED",
    "RESTING",
    "STOP_GTT_GONE",
    "STOP_GTT_UNTOLD",
    "gtt_cancelling",
    "gtt_confirmed_cover",
    "gtt_cover",
    "gtt_gone",
    "gtt_guarded",
    "gtt_trigger_id",
    "gtt_unconfirmed",
    "gtt_unsettled",
    "gtt_untold",
    "gtt_waiting",
    "gtt_words",
    "overnight",
    "stop_gtt",
    "resting_gtts",
    "resting_order_words",
    "stop_gtts",
]
