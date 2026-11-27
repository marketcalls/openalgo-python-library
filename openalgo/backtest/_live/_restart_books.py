"""The books read at every start, and a restart judged against them (16-session-design 3.1
steps 9 and 10, 3.6, 5.5; unit 12), before the plan is built.

**Step 9** (`read_start`): while the journal holds unbound intents of the day (a restart),
the order worker resolves them against the order book before anything else is sent; an
ERROR alert names them after `UNBOUND_AT_START_ALERT_S`, and an intent the book cannot
tell from another order refuses the start (LiveError: the user checks the order book).
**Step 10**: the worker reads the position, order and trade books (`ReadBooks`; with the
holdings in a session with a CNC strategy), again every `START_BOOKS_RETRY_S` while one
cannot be read, for at most `START_BOOKS_WAIT_S` (then LiveError naming the books that
failed). The messages the worker
posts meanwhile are kept for the loop (`StartBooks.deferred`), but the resolutions, which
the journal holds already.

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
after the save, and its fall toward a GTT the start found fired or gone resumes it; any
other fall of a leg whose stop is a GTT is a mismatch that locks its entries, never a
refusal, while one under `positional_stops="rearm_daily"` the books show flat is refused as
an MIS leg is; one resumed with a GTT entry the start found fired or gone, whose move the
broker's units do not show in full, awaits a read (`LegStart.awaits_read`,
`_restart_fired`).
An instrument several strategies share is judged as one, the sum of its members' journal
positions against the broker's net (`_restart_groups`, 18-multi-strategy 4.10). A resumed
leg whose saved stop does not work in the order book is an ERROR alert now
(`_restart_stops`). A CNC leg is judged one-sided (`_broker_units.strategy_units`): the
user's own units beyond it are no unknown position. Times are UTC nanoseconds, quantities
signed units. Run by the main thread at the start.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .._layout import NANOS_PER_SECOND
from .._products import OVERNIGHT_PRODUCTS
from ..errors import LiveError
from ._broker_units import strategy_units
from ._carry_start import CarryAtStart
from ._group_rules import GroupFigure, and_join
from ._groups import InstrumentGroup, instrument_groups
from ._order_book import Resolved
from ._reconcile_rules import Kind, LegBooks, RestartKind, judge, leg_books, restart_kind
from ._reconcile_rules import unexplained_by as unexplained_units
from ._restart_carried import carried_units, carried_verdict, gone_moves
from ._restart_fired import fired_verdict, saved_gtts, unseen_entry
from ._restart_groups import UNEXPLAINED_FLAT_ADVICE, judge_group
from ._restart_stops import alert_missing_stops, working_stop_words
from ._session_saved import Saved, another_instrument, read_saved
from ._types import LOGGER_NAME, AlertKind
from ._worker_queue import ReadBooks
from .inbox import Books, Envelope, GuardLocked, NotSent, Resolutions, WorkerFailed

logger = logging.getLogger(LOGGER_NAME)

#: Seconds unbound intents may wait at a start before an ERROR alert names them (3.1 step 9).
UNBOUND_AT_START_ALERT_S = 60.0
#: Seconds the start waits for readable books, and between two reads (3.1 step 10).
START_BOOKS_WAIT_S = 30.0
START_BOOKS_RETRY_S = 2.0
#: Seconds the start waits between two looks at the worker under the test seam.
START_POLL_S = 0.5
#: The generation of the start's book reads (the reconciler numbers its own from 1).
_START_GENERATION = 0

_NS = NANOS_PER_SECOND


@dataclass(frozen=True)
class StartBooks:
    """The start's book read (`books`) and the worker's messages kept for the loop."""

    books: Books
    deferred: tuple[Envelope, ...] = ()


@dataclass(frozen=True)
class LegStart:
    """One strategy at the start: its saved state (None: nothing saved today), its journal
    position, the broker's units, the books of its instrument, how the restart judged it
    and, for a difference, how the reconciler would (`_reconcile_rules.Kind`); for a
    member of a shared instrument, the group it was judged with (`group`, None alone);
    whether it resumes awaiting a read (`awaits_read`: a GTT entry the start found fired
    or gone, `_restart_fired.unseen_entry`)."""

    saved: Saved | None
    journal_units: int
    broker_units: int
    books: LegBooks
    restart: RestartKind
    kind: Kind = Kind.AGREE
    group: GroupFigure | None = None
    awaits_read: bool = False


@dataclass(frozen=True)
class _Found:
    """One strategy before it is judged: its spec, saved state, the books of its
    instrument (readable), the broker's units in them and its journal position; for a leg
    carried from an earlier day, its carried GTTs' moves by firing that the start's read
    found fired or gone (`_restart_carried.gone_moves`; None for a leg not carried); for a
    CNC or NRML leg saved today, its saved GTTs' moves by firing the start's read found
    fired or gone (`_restart_fired.saved_gtts`; None for any other), and those of its GTT
    entries (`entries`); what a refusal of it as flat says of its saved stop order still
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


@dataclass(frozen=True)
class Restart:
    """What the start found: each strategy's `LegStart` by name, the broker order IDs of
    the day's orders in the journal (`own`), when the books were read."""

    legs: Mapping[str, LegStart]
    own: frozenset[str]
    read_ns: int


def read_start(
    worker: Any, inbox: Any, settings: Any, journal: Any, day: Any, alerts: Any
) -> StartBooks:
    """Steps 9 and 10 (module docstring). Raises LiveError for an ambiguous unbound
    intent, a mode change, or books that cannot be read in time; the worker's own failure
    as it failed."""
    deferred: list[Envelope] = []
    began_ns, alerted = settings.now(), False
    while unbound := journal.unbound(day=day):
        if not alerted and settings.now() - began_ns >= round(UNBOUND_AT_START_ALERT_S * _NS):
            alerted = True
            names = ", ".join(intent.intent_id for intent in unbound)
            alerts.send(
                AlertKind.ERROR,
                f"the start waits for the order book to show intents {names}: nothing is "
                "sent for their instruments until it does",
            )
        _turn(worker, inbox, settings, deferred)
    until_ns = settings.now() + round(START_BOOKS_WAIT_S * _NS)
    last: Books | None = None
    while True:
        worker.put(ReadBooks(_START_GENERATION))
        asked_ns = settings.now()
        while (books := _turn(worker, inbox, settings, deferred)) is None:
            if settings.now() >= until_ns:
                raise LiveError(_unread(last))
        if not _failed(books):
            return StartBooks(books, tuple(deferred))
        last = books
        while settings.now() < asked_ns + round(START_BOOKS_RETRY_S * _NS):
            _turn(worker, inbox, settings, deferred)
        if settings.now() >= until_ns:
            raise LiveError(_unread(last))


def _unread(books: Books | None) -> str:
    """The refusal of a start whose books could not be read, naming those of the last read
    (`books`) that failed; with none failed or none read, every book the start judges by."""
    failed = [] if books is None else _failed(books)
    named = and_join(failed) or (
        "position, order and trade books (and the holdings, for a CNC strategy)"
    )
    return (
        f"OpenAlgo's {named} could not be read at the start, so the session cannot tell what "
        "the broker holds: check OpenAlgo and the broker's login, then start again"
    )


def _turn(worker: Any, inbox: Any, settings: Any, deferred: list[Envelope]) -> Books | None:
    """Let the worker work once (inline under the test seam) and take what it posted: the
    books when they came, else None. Raises as `read_start` does."""
    if settings.threads:
        envelope = inbox.take(wait_s=START_POLL_S)
        envelopes = [] if envelope is None else [envelope]
    else:
        worker.step()
        envelopes = []
        while (envelope := inbox.take()) is not None:
            envelopes.append(envelope)
        if not envelopes:
            settings.sleep(START_POLL_S)
    books = None
    for envelope in envelopes:
        message = envelope.message
        if isinstance(message, Books):
            books = message
        elif isinstance(message, WorkerFailed):
            raise message.error
        elif isinstance(message, GuardLocked):
            raise LiveError(
                "OpenAlgo's mode changed during the start: start again in the mode wanted"
            )
        elif isinstance(message, NotSent) and isinstance(message.request, ReadBooks):
            raise LiveError(f"the books were not read at the start: {message.error}")
        elif isinstance(message, Resolutions):
            _ambiguous(message)
        else:
            deferred.append(envelope)
    return books


def _ambiguous(message: Resolutions) -> None:
    for resolution in message.resolutions:
        if resolution.kind is Resolved.AMBIGUOUS:
            raise LiveError(
                f"intent {resolution.intent.intent_id} of {resolution.intent.symbol} cannot "
                f"be told apart in the order book from {', '.join(resolution.candidates)}: "
                "check the order book in OpenAlgo, then start again"
            )


def _failed(books: Books) -> list[str]:
    """The books the start judges by that a read failed, by name: of the position, order
    and trade books, and the holdings when the session reads them (a CNC strategy)."""
    answers = (
        ("position book", books.positionbook),
        ("holdings", books.holdings),
        ("order book", books.orderbook),
        ("trade book", books.tradebook),
    )
    read = [(name, answer) for name, answer in answers if answer is not None]
    return [name for name, answer in read if answer.get("status") != "success"]


def judge_start(
    spec: Any, journal: Any, start: StartBooks, alerts: Any, carry: CarryAtStart | None = None
) -> Restart:
    """Each strategy's journal position judged against the broker's, an instrument several
    strategies share as one, a leg carried from an earlier day (`carry`) as
    `_restart_carried` judges it (module docstring). Raises LiveError, once, for the
    positions a restart cannot resume and the strategies saved on another instrument,
    naming them."""
    day, books = spec.day, start.books
    own = {order.order_id for order in journal.bound_orders(day=day)}
    found: dict[str, _Found] = {}
    moved: list[str] = []
    for each in spec.strategies:
        saved = read_saved(journal.rms_state(each.name, day=day), each.name, each.product)
        # Before its position is judged against another instrument's books.
        elsewhere = another_instrument(saved, each.name, each.symbol, each.exchange)
        if elsewhere is not None:
            moved.append(elsewhere)
            continue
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
            raise LiveError(_unread(books))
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
        stop = working_stop_words(saved, journal, leg)
        found[each.name] = _Found(each, saved, leg, broker, units, moves, fired, entries, stop)
    own = frozenset(own)
    legs: dict[str, LegStart] = {}
    refused: list[str] = []
    named = ((s.name, s.symbol, s.exchange, s.product) for s in spec.strategies)
    for group in instrument_groups(named):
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
    return Restart(legs, own, books.started_ns)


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
    start = LegStart(found.saved, units, broker, leg, verdict, kind, awaits_read=awaits)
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


__all__ = [
    "START_BOOKS_RETRY_S",
    "START_BOOKS_WAIT_S",
    "START_POLL_S",
    "UNBOUND_AT_START_ALERT_S",
    "LegStart",
    "Restart",
    "StartBooks",
    "judge_start",
    "read_start",
]
