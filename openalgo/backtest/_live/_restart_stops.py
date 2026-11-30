"""The alert of a leg a restart resumes without its stop (16-session-design 3.1 step 10;
unit 12), split from `_restart_books` so each module keeps one job: an ERROR alert for each
leg that resumes with a position whose saved stop does not work in the order book, saying
what the restart does about it by how the start judged the leg against the broker's books
(`missing_stop_words`): its stop is placed again at the end of step 11, unless the books
show the broker holding fewer units that no trade explains, or the other side (the exit
guard then holds a stop for the journal's units), or other orders closed the position.

A CNC or NRML leg whose stop is a GTT and whose stop GTT's place the journal shows under way
(the process ended after the place was recorded, before its answer) has no confirmed stop
while the order worker settles that place by the GTT book, which waits out the window in
which the lost call could still land before placing it once (20-positional-live 3.1
"Unanswered calls"): an ERROR alert at the start names the units the account holds with no
confirmed stop and says the place is being settled, as for an MIS stop lost at a crash
(`alert_unsettled_places`, the lead's ruling 14 of 2026-11-30). A leg the account holds no
units of is left to the start's judgement of the leg: nothing of it is unprotected.

A leg the start refuses as flat with nothing to explain it (an MIS leg, or a CNC or NRML
leg under `positional_stops="rearm_daily"`) may leave its saved stop order working at the
broker, where a trigger would sell, or buy, units the account no longer holds: the
refusal names it, and what to do (`working_stop_words`; the review of unit N5d, round 2),
since a refused start sends nothing.

Quantities are signed units. Run by the main thread at the start.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ._group_rules import and_join
from ._journal_gtt_rows import GttState
from ._reconcile_rules import Kind
from ._types import AlertKind, Purpose

if TYPE_CHECKING:
    from ._reconcile_rules import LegBooks
    from ._restart_books import LegStart
    from ._session_saved import Saved


def alert_missing_stops(spec: Any, legs: Mapping[str, LegStart], journal: Any, alerts: Any) -> None:
    """An ERROR alert for each leg that resumes with a position whose saved stop does not
    work in the order book (module docstring)."""
    for each in spec.strategies:
        leg = legs[each.name]
        stop = None if leg.saved is None else leg.saved.stop
        if leg.journal_units == 0 or stop is None:
            continue
        order_id = stop.order_id or journal.order_id_of(stop.intent.intent_id) or ""
        row = leg.books.row(order_id) if order_id else None
        if row is not None and row.working:
            continue
        alerts.send(
            AlertKind.ERROR,
            f"{each.name}: {leg.journal_units} units of {each.symbol} {each.exchange} have no "
            f"working stop at the broker (stop {order_id or 'not sent'}): "
            f"{missing_stop_words(leg, each.name)}",
        )


def alert_unsettled_places(
    spec: Any, legs: Mapping[str, LegStart], journal: Any, alerts: Any
) -> None:
    """An ERROR alert for each CNC or NRML leg that resumes holding units whose stop GTT's
    place the journal shows under way (module docstring). Raises JournalError when the
    journal cannot be read."""
    under_way = [
        gtt
        for gtt in journal.open_gtts()
        if gtt.purpose is Purpose.STOP
        and gtt.state is GttState.REQUESTED
        and gtt.trigger_id is None
    ]
    for each in spec.strategies:
        if not each.stop_gtt:
            continue
        leg = legs[each.name]
        units = _held_on_side(leg.journal_units, leg.broker_units)
        where = (each.symbol, each.exchange, each.product)
        places = [
            gtt
            for gtt in under_way
            if gtt.strategy == each.name and (gtt.symbol, gtt.exchange, gtt.product) == where
        ]
        if units == 0 or not places:
            continue
        alerts.send(
            AlertKind.ERROR,
            f"{each.name}: {units} units of {each.symbol} {each.exchange} have no confirmed "
            f"stop at the broker (stop GTT g{places[-1].seq}, its place under way when the "
            "session stopped): the place is being settled by the GTT book, which places it "
            "once if the broker does not hold it; the units are unprotected until it is "
            "confirmed",
        )


def _held_on_side(journal_units: int, broker_units: int) -> int:
    """The units of a leg of `journal_units` the account holds on its side, by
    `broker_units` (none on the other side)."""
    if journal_units * broker_units <= 0:
        return 0
    return min(abs(journal_units), abs(broker_units))


def missing_stop_words(leg: LegStart, name: str) -> str:
    """What the restart does about strategy `name`'s resumed leg's missing stop, by how
    the start judged the leg against the broker's books (module docstring); a member of a
    shared instrument's words name the group and the sum it was judged by, and a member
    an explained difference leaves flat (its share, `_reconcile_allocate`) is closed."""
    shown = f"OpenAlgo's books show {leg.broker_units} units"
    if leg.group is not None:
        shown += f" for {and_join(leg.group.members)} together, who hold {leg.group.units}"
    share = None if leg.group is None else leg.group.share(name)
    if leg.kind is Kind.EXPLAINED_FLAT or (share is not None and share.left == 0):
        return (
            "OpenAlgo's books show the position closed by other orders, which the engine "
            "takes as its own, so no stop is placed"
        )
    if leg.kind is Kind.UNEXPLAINED:
        return (
            f"{shown}, which no trade explains, so no stop is placed for the journal's units "
            "while they disagree: check the account in OpenAlgo"
        )
    if leg.kind is Kind.OTHER_SIDE:
        return (
            f"{shown}, the other side, so no stop is placed: close the position by hand in OpenAlgo"
        )
    return "it is placed again once the engine is restored"


def working_stop_words(saved: Saved | None, journal: Any, books: LegBooks) -> str:
    """What the refusal of a leg the books show flat adds for its saved stop order (of
    `saved`, read through `journal`) still working in the order book of `books` (module
    docstring); "" when none works."""
    stop = None if saved is None else saved.stop
    if stop is None:
        return ""
    order_id = stop.order_id or journal.order_id_of(stop.intent.intent_id) or ""
    row = books.row(order_id) if order_id else None
    if row is None or not row.working:
        return ""
    action = stop.intent.action
    return (
        f"; its stop order {order_id} ({row.price_type} {action} {row.quantity}) still works "
        f"at the broker: cancel it in OpenAlgo, since a trigger would {action.lower()} "
        f"{row.quantity} units the books do not show held"
    )


__all__ = [
    "alert_missing_stops",
    "alert_unsettled_places",
    "missing_stop_words",
    "working_stop_words",
]
