"""A restart judged against the books read at every start (16-session-design 3.1 step 10,
3.6, 5.5; unit 12), before the plan is built; the reads themselves (steps 9 and 10) are
`_restart_reads`'.

A strategy whose saved state is of another instrument than the session trades for it
(the same class name moved to another symbol or contract) refuses the start, naming both
and what to do (`_session_saved.another_instrument`); its position is not judged against
the other instrument's books, and it is never started afresh, since its saved state may
hold working orders. Every refusal of the start is raised at once, so a trader sees each
strategy to fix before starting again.

**The journal position** of each strategy (`judge_start`, 3.6): its saved position, plus,
for each order its saved state worked, the units filled beyond its saved ledger by the
journal's last update or the trade book, whichever says more; with nothing saved today,
what its day-close record of an earlier day carries (`_restart_carried`, which judges such
a leg: never refused). The restart rules (5.5, `_reconcile_rules.restart_kind`) judge it
against the broker's: a broker position on a traded symbol that no journal position
holds, and an MIS journal position the broker does not hold that no trade of another order
explains, refuse the start (LiveError naming them and what to do; nothing has been sent).
A CNC or NRML leg saved today counts the fills of its GTTs' children the journal binds
after the save, and its fall toward a GTT the start found fired or gone resumes it, a stop
GTT place under way at the crash that fired among them (`_restart_unanswered`); any
other fall of a leg whose stop is a GTT is a mismatch that locks its entries, never a
refusal, while one under `positional_stops="rearm_daily"` the books show flat is refused as
an MIS leg is; one resumed with a GTT entry the start found fired or gone, whose move the
broker's units do not show in full, awaits a read (`LegStart.awaits_read`,
`_restart_fired`).
An instrument several strategies share is judged as one, the sum of its members' journal
positions against the broker's net (`_restart_groups`, 18-multi-strategy 4.10). A resumed
leg whose saved stop does not work in the order book is an ERROR alert now, and so is one
holding units whose stop GTT's place is under way (`_restart_stops`). A CNC leg is judged
one-sided (`_broker_units.strategy_units`): the user's own units beyond it are no unknown
position. Times are UTC nanoseconds, quantities signed units. Run by the main thread at the
start.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .._products import OVERNIGHT_PRODUCTS
from ..errors import LiveError
from ._broker_units import strategy_units
from ._carry_start import CarryAtStart
from ._group_rules import GroupFigure
from ._groups import InstrumentGroup, instrument_groups
from ._reconcile_rules import Kind, LegBooks, RestartKind, judge, leg_books, restart_kind
from ._reconcile_rules import unexplained_by as unexplained_units
from ._restart_carried import carried_units, carried_verdict, gone_moves
from ._restart_fired import fired_verdict, saved_gtts, unseen_entry
from ._restart_groups import UNEXPLAINED_FLAT_ADVICE, judge_group
from ._restart_reads import StartBooks, unread_words
from ._restart_stops import alert_missing_stops, alert_unsettled_places, working_stop_words
from ._restart_unanswered import FiredPlace, fired_places
from ._session_saved import Saved, another_instrument, read_saved


@dataclass(frozen=True)
class LegStart:
    """One strategy at the start: its saved state (None: nothing saved today), its journal
    position, the broker's units, the books of its instrument, how the restart judged it
    and, for a difference, how the reconciler would (`_reconcile_rules.Kind`); for a
    member of a shared instrument, the group it was judged with (`group`, None alone);
    whether it resumes awaiting a read (`awaits_read`: a GTT entry the start found fired
    or gone, `_restart_fired.unseen_entry`); the stop GTT places under way at the crash the
    start found fired with their child (`fired_places`, `_restart_unanswered`)."""

    saved: Saved | None
    journal_units: int
    broker_units: int
    books: LegBooks
    restart: RestartKind
    kind: Kind = Kind.AGREE
    group: GroupFigure | None = None
    awaits_read: bool = False
    fired_places: tuple[FiredPlace, ...] = ()


@dataclass(frozen=True)
class _Found:
    """One strategy before it is judged: its spec, saved state, the books of its
    instrument (readable), the broker's units in them and its journal position; for a leg
    carried from an earlier day, its carried GTTs' moves by firing that the start's read
    found fired or gone (`_restart_carried.gone_moves`; None for a leg not carried); for a
    CNC or NRML leg saved today, its saved GTTs' moves by firing the start's read found
    fired or gone (`_restart_fired.saved_gtts`; None for any other), and those of its GTT
    entries (`entries`), and its stop GTT places under way that fired (`places`, their
    moves among `fired`); what a refusal of it as flat says of its saved stop order still
    working (`working_stop`, `_restart_stops.working_stop_words`)."""

    spec: Any
    saved: Saved | None
    books: LegBooks
    broker_units: int
    journal_units: int
    moves: frozenset[int] | None = None
    fired: frozenset[int] | None = None
    entries: tuple[int, ...] = ()
    working_stop: str = ""
    places: tuple[FiredPlace, ...] = ()


@dataclass(frozen=True)
class Restart:
    """What the start found: each strategy's `LegStart` by name, the broker order IDs of
    the day's orders in the journal (`own`), when the books were read."""

    legs: Mapping[str, LegStart]
    own: frozenset[str]
    read_ns: int


def judge_start(
    spec: Any, journal: Any, start: StartBooks, alerts: Any, carry: CarryAtStart | None = None
) -> Restart:
    """Each strategy's journal position judged against the broker's, an instrument several
    strategies share as one, a leg carried from an earlier day (`carry`) as
    `_restart_carried` judges it (module docstring). Raises LiveError, once, for the
    positions a restart cannot resume and the strategies saved on another instrument,
    naming them."""
    day = spec.day
    own = {order.order_id for order in journal.bound_orders(day=day)}
    groups = instrument_groups((s.name, s.symbol, s.exchange, s.product) for s in spec.strategies)
    shared = {name for group in groups if group.shared for name in group.members}
    found: dict[str, _Found] = {}
    moved: list[str] = []
    for each in spec.strategies:
        saved = read_saved(journal.rms_state(each.name, day=day), each.name, each.product)
        # Before its position is judged against another instrument's books.
        elsewhere = another_instrument(saved, each.name, each.symbol, each.exchange)
        if elsewhere is not None:
            moved.append(elsewhere)
            continue
        alone = each.name not in shared
        found[each.name] = _found(each, saved, journal, start, carry, own, day=day, alone=alone)
    own = frozenset(own)
    legs: dict[str, LegStart] = {}
    refused: list[str] = []
    for group in groups:
        members = [found[name] for name in group.members if name in found]
        if not members:
            continue
        starts, refusal = (
            _judge_shared(group, members, own) if group.shared else _judge_leg(members[0], own)
        )
        legs.update({m.spec.name: leg for m, leg in zip(members, starts, strict=True)})
        refused.extend([] if refusal is None else [refusal])
    if refused or moved:
        positions = ["the start cannot resume: " + "; ".join(refused)] if refused else []
        raise LiveError(". ".join([*positions, *moved]))
    alert_missing_stops(spec, legs, journal, alerts)
    alert_unsettled_places(spec, legs, journal, alerts)
    return Restart(legs, own, start.books.started_ns)


def _found(
    each: Any,
    saved: Saved | None,
    journal: Any,
    start: StartBooks,
    carry: CarryAtStart | None,
    own: set[str],
    *,
    day: dt.date,
    alone: bool,
) -> _Found:
    """Strategy `each` before it is judged (`_Found`), with `saved` its saved state of
    trading `day`, the session's: its leg's books, journal position and the broker's
    units; the broker order IDs its GTTs' children bind are added to `own`, and so are
    those of the GTT places under way that fired, judged for a strategy `alone` on its
    instrument (`_restart_unanswered`). Raises LiveError for books it cannot read,
    JournalError when the journal cannot be read."""
    books = start.books
    leg = leg_books(
        books.positionbook,
        books.tradebook,
        books.orderbook,
        each.symbol,
        each.exchange,
        product=each.product,
        holdings=books.holdings,
    )
    if leg.units is None or leg.trades is None:
        raise LiveError(unread_words(books))
    carried = None if saved is not None else carried_units(carry, each)
    units = _journal_units(saved, journal, day, leg) if carried is None else carried
    moves = None if carried is None else gone_moves(carry, each.name, start.deferred)
    fired: frozenset[int] | None = None
    entries: tuple[int, ...] = ()
    if saved is not None and each.product in OVERNIGHT_PRODUCTS:
        gtts = saved_gtts(saved, journal, day, each.name, leg, start.deferred)
        units, fired, entries = units + gtts.fallen, gtts.moves, gtts.entries
        own |= gtts.children
    broker = strategy_units(each.product, units, leg.units)
    places: tuple[FiredPlace, ...] = ()
    if saved is not None and fired is not None and alone:
        figures = (units, leg.units)
        places = fired_places(saved, journal, day, each.name, start.deferred, figures, leg)
        fired |= {place.move for place in places}
        own |= {place.order_id for place in places}
    stop = working_stop_words(saved, journal, leg)
    return _Found(each, saved, leg, broker, units, moves, fired, entries, stop, places)


def _judge_leg(found: _Found, own: frozenset[str]) -> tuple[list[LegStart], str | None]:
    """A strategy alone on its instrument judged against the broker's units (module
    docstring): its `LegStart`, and the words of its refusal (None when it resumes)."""
    each, leg, units, broker = found.spec, found.books, found.journal_units, found.broker_units
    external = sum(trade.signed for trade in leg.external(own))
    adopted = 0 if found.saved is None else found.saved.adopted
    unexplained = unexplained_units(units, broker, external, adopted)
    judged = (restart_kind(units, broker, unexplained), judge(units, broker, unexplained))
    if found.moves is not None:
        judged = carried_verdict(units, broker, judged, found.moves)
    elif found.fired is not None:
        judged = fired_verdict(units, broker, judged, found.fired, stop_gtt=each.stop_gtt)
    verdict, kind = judged
    awaits = verdict is RestartKind.RESUME and unseen_entry(units, broker, found.entries)
    # A working child that moved nothing is followed whatever the verdict: the kernel then
    # cancels it while the leg holds fewer units than it would sell (`_restart_unanswered`).
    places = found.places if verdict is RestartKind.RESUME else _unmoved(found.places)
    start = LegStart(
        found.saved, units, broker, leg, verdict, kind, awaits_read=awaits, fired_places=places
    )
    if verdict is RestartKind.UNKNOWN_POSITION:
        return [start], (
            f"OpenAlgo's books show {broker} units of {each.symbol} {each.exchange}, which "
            f"{each.name} trades, and the journal holds none: close them or start with "
            "another symbol"
        )
    if verdict is RestartKind.UNEXPLAINED_FLAT:
        return [start], (
            f"the journal holds {units} units of {each.symbol} {each.exchange} for "
            f"{each.name}, OpenAlgo's books show none and no trade explains it"
            f"{found.working_stop}. {UNEXPLAINED_FLAT_ADVICE}"
        )
    return [start], None


def _unmoved(places: tuple[FiredPlace, ...]) -> tuple[FiredPlace, ...]:
    """The fired places whose child moved nothing: a child working unfilled."""
    return tuple(place for place in places if place.move == 0)


def _judge_shared(
    group: InstrumentGroup, members: list[_Found], own: frozenset[str]
) -> tuple[list[LegStart], str | None]:
    """The members of a shared instrument judged together (`_restart_groups`): each
    member's `LegStart`, in `members`' order, and the words of the group's refusal (None
    when it resumes)."""
    external = members[0].books.external(own)
    adopted = sum(0 if m.saved is None else m.saved.adopted for m in members)
    units = {m.spec.name: m.journal_units for m in members}
    opened = {m.spec.name: None if m.saved is None else m.saved.opened_ns for m in members}
    group_start = judge_group(group, units, members[0].broker_units, external, adopted, opened)
    moves = [move for m in members for move in m.entries]
    unseen = group_start.restart is RestartKind.RESUME and unseen_entry(
        sum(units.values()), members[0].broker_units, moves
    )
    starts = [
        LegStart(
            m.saved,
            m.journal_units,
            m.broker_units,
            m.books,
            group_start.restart,
            group_start.kind,
            group_start.figure,
            awaits_read=unseen and bool(m.entries),
        )
        for m in members
    ]
    return starts, group_start.refusal


def _journal_units(saved: Saved | None, journal: Any, day: Any, leg: LegBooks) -> int:
    """The journal position (module docstring)."""
    if saved is None:
        return 0
    units = saved.units
    for old, record in saved.orders.items():
        if not saved.sent.get(old, False):
            continue
        order_id = record.order_id or journal.order_id_of(record.intent.intent_id) or ""
        if not order_id:
            continue
        last = journal.last_update(order_id, day=day)
        filled = max(0 if last is None else last.filled_quantity, leg.fills(order_id)[0])
        more = max(0, filled - record.filled_units)
        units += more if record.intent.action == "BUY" else -more
    return units


__all__ = ["LegStart", "Restart", "judge_start"]
