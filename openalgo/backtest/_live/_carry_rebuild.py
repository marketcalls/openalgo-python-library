"""A strategy's session of an earlier trading day that stopped without its day-close record (a
crash, a power cut, a killed process), rebuilt from its last save and the journal's updates
newer than it, and written as that day's day-close record, marked rebuilt
(20-positional-live 4.2 step 2, review M7; the lead's ruling N5c-2). The kernel's day-close
rules make the record (`Engine.restore_stopped_state`, `stop_session`, `carried_state`), so
the start continues it exactly as a record a close wrote (`_carry_start`).

**The session rebuilt.** A kernel session of the saved day on the instruments the save
names (`_session_saved.KERNEL_INSTRUMENTS_KEY`, the facts that session had) and the
strategy's settings with the save's capital (a start passing another is refused by the
carry's own capital rule, as for a record), with none of that day's bars, takes the save
where it stood.

**The updates newer than the save**, each accounted for: applied, or named in the banner
with why it was not.

- *Orders* the save works and sent: the journal's last word of each (its fills and its end)
  through the order's fill ledger, from the units the save gave the kernel
  (`_fill_ledger.FillLedger`, the one door of fills). An order whose outcome the journal
  does not know (unbound, or waiting in OpenAlgo's Action Center) is named: this start's
  read of the books judges what it did. One never recorded never reached the broker.
- *GTTs*: `_carry_rebuild_gtts`.

**The record.** The kernel's carried state with what a close's record adds
(`_carry_rebuild_record`: the leg's reference of the broker's units from the save's last
reconciliation read when it still holds (a strategy GTT order resting at the broker leaves
it standing, and so does an order the save holds as not sent, an exit that waited for its
GTT's modify or cancel: the review of unit N5d, round 4), the carried GTTs it confirms, and
the journal's
GTT each carried GTT is bound to, by the save's bindings and the day's GTTs by kernel id).
A GTT that fired before the session stopped is not carried, and `write` ends its journal
GTT. Under `REBUILT_KEY`: when the session stopped (the latest of its save and the
journal's updates read), when it last saved, how many updates were applied and the words
of those named. The strategy's `self.state` is the last it saved, its version id the one
its session of that day started with. `write` writes it; `Rebuilt.opening` names each order
that opens or adds that still worked when the session stopped, which the start judges
against the books (`_carry_unrecorded`).

**Refused** (`LiveError`, the words naming what and what to do): a save that cannot be read
or names no instruments (one an earlier version wrote), one of another instrument than the
strategy trades now, one the kernel refuses (naming why), and an update that cannot be
accounted for.

Days are IST trading days, times UTC nanoseconds, quantities whole units, prices rupees.
Run by the main thread at the start, before the preflight.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .._calendar_convert import to_day
from .._engine import call
from .._market import market_settings
from .._series import ist_time
from ..calendar import Calendar
from ..errors import ConfigError, LiveError
from ._carry_books import BookReads
from ._carry_fired import fired_after_save
from ._carry_rebuild_gtts import GttContext, apply, cut_units, unsent
from ._carry_rebuild_record import add_record_parts, quiet_orders
from ._carry_rebuild_words import NamedWords
from ._carry_start import BINDINGS_KEY
from ._fill_ledger import FillLedger
from ._journal_gtt_rows import GttState
from ._order_state import ENTRY_PURPOSES
from ._plan_catch_up import INSTRUMENT
from ._plan_engine import session_engine
from ._plan_setup import with_facts
from ._preflight_plan import InstrumentFacts
from ._session_restore_gtts import journal_rows
from ._session_saved import KERNEL_INSTRUMENTS_KEY, Saved, read_saved
from .journal import Journal

#: The key of a rebuilt day-close record's account of its rebuild (module docstring).
REBUILT_KEY = "rebuilt_after_stop"
#: The journal's note of a GTT that fired before the session stopped, which the rebuilt
#: record leaves out (`_carry_rebuild_gtts`), as `write` ends it.
FIRED_BEFORE_STOP = (
    "fired before the session stopped: the day-close record rebuilt after the stop carries "
    "the position without it"
)
#: The journal's note of a stop GTT whose fire (its child unbound) the rebuild applied by
#: the leg's fall (`_carry_rebuild_gtts`, the lead's ruling N5d-1), as `write` ends it.
FELL_AFTER_SAVE = (
    "fired before the session stopped, its child not recorded: the day-close record rebuilt "
    "after the stop records its units at its limit, flagged price_unverified"
)


@dataclass(frozen=True)
class Rebuilt:
    """A strategy's record rebuilt, not written yet (module docstring): its `name`, the
    trading `day` its session stopped on, when it stopped and when it last saved (UTC
    nanoseconds), the updates applied, the words of each one named, the day-close
    record's carried state (`carried`, with what a close's record adds), the strategy's
    `self.state` and version id, the words of each order that opens or adds and still
    worked when the session stopped (`opening`: it may have filled after the stop, which
    the journal cannot tell), and the journal's GTTs (their `seq`) that fired before the
    session stopped (`fired`): the record leaves them out, and `write` ends them, as it
    ends those whose fire by the leg's fall after the save the rebuild applied (`fell`)."""

    name: str
    day: dt.date
    stopped_ns: int
    saved_ns: int
    updates: int
    named: tuple[str, ...]
    carried: Mapping[str, Any] = field(default_factory=dict)
    user_state: Mapping[str, Any] = field(default_factory=dict)
    version_id: str = ""
    opening: tuple[str, ...] = ()
    fired: tuple[int, ...] = ()
    fell: tuple[int, ...] = ()

    @property
    def units(self) -> int:
        """The signed units the record carries."""
        return sum(round(float(p["quantity_units"])) for p in self.carried.get("positions", []))

    @property
    def bound(self) -> frozenset[int]:
        """The journal's GTTs (their `seq`) the record binds."""
        return frozenset(int(row["seq"]) for row in self.carried.get(BINDINGS_KEY, []))

    def lines(self) -> list[str]:
        """The banner's lines of it."""
        head = (
            f"{self.name}: its session of {self.day} stopped at {_clock(self.stopped_ns)} IST "
            "without its day-close record; its position is continued from its last save of "
            f"{_clock(self.saved_ns)} and {self.updates} later updates"
        )
        return [head, *(f"{self.name}: {word}" for word in self.named)]


@dataclass
class _Orders:
    """What the order step did: updates applied, words named, the latest journal time
    read, and the kernel orders it gave fills to."""

    applied: int = 0
    named: list[str] = field(default_factory=list)
    latest_ns: int = 0
    handled: set[int] = field(default_factory=set)


def rebuild(
    journal: Journal,
    spec: Any,
    day: dt.date,
    today: dt.date,
    calendar: Calendar,
    books: BookReads | None = None,
) -> Rebuilt:
    """Rebuild strategy `spec`'s (a `_plan_strategies.StrategySpec`) session of `day`, which
    stopped without its day-close record, for the start of `today`, from what `journal`
    holds (module docstring), with the start's reads of the broker's `books` (None: none
    read), by which a stop GTT that fired after the save with its child not recorded is
    applied (`_carry_rebuild_gtts`); `write` writes its record. Raises LiveError for what
    is refused, and JournalError when the journal cannot be read."""
    name = spec.name
    found = journal.rms_saved(name, day=day)
    if found is None:
        raise LiveError(f"{name}: no save of its session of {day} is in the journal")
    saved = read_saved(found.state, name, spec.product)
    instruments = _instruments(found.state, name, day)
    rows = journal_rows(journal, name, day, saved.bindings)
    days = (day, today)
    views = _gtt_views(_engine(spec, day, saved, instruments, calendar), saved, days, name)
    engine = _engine(spec, day, saved, instruments, calendar)
    pairs = _restore(engine, saved, days, unsent(views, rows), name)
    tick = float(instruments[INSTRUMENT]["tick_size"])
    orders = _orders(engine, saved, pairs, journal, day, tick)
    cuts = cut_units(views, rows)
    fell, flags = fired_after_save(spec, journal, days, rows, books, calendar, cuts)
    context = GttContext(journal, tick, orders.handled, fell, flags, found.saved_ns)
    gtts = apply(engine, views, rows, context)
    _refuse_unaccounted(name, day, gtts.unaccounted)
    working = set(call(engine.working_orders))
    opening = (*_opening(saved, pairs, working), *gtts.opening)
    quiet = quiet_orders(engine, saved, pairs, journal)
    call(engine.stop_session)
    carried = dict(call(engine.carried_state))
    add_record_parts(carried, rows, found.state, journal, day, working - quiet, gtts.may_hold)
    kept = journal.user_state(name)
    versions = [v for v in journal.versions(day=day) if v.strategy == name]
    rebuilt = Rebuilt(
        name,
        day,
        stopped_ns=max(found.saved_ns, orders.latest_ns, gtts.latest_ns),
        saved_ns=found.saved_ns,
        updates=orders.applied + gtts.applied,
        named=(*orders.named, *gtts.left),
        carried=carried,
        user_state={} if kept is None else dict(kept.state),
        version_id=versions[-1].version_id if versions else spec.version.version_id,
        opening=opening,
        fired=tuple(gtts.fired),
        fell=tuple(gtts.fell),
    )
    carried[REBUILT_KEY] = _account(rebuilt)
    return rebuilt


def _refuse_unaccounted(name: str, day: dt.date, unaccounted: Sequence[str]) -> None:
    """Raise LiveError for what strategy `name`'s rebuild of `day` left `unaccounted`."""
    if unaccounted:
        raise LiveError(
            f"{name}: its session of {day} stopped without its day-close record, and what "
            f"the journal holds after its last save cannot be accounted for: "
            f"{'; '.join(unaccounted)}"
        )


def _account(rebuilt: Rebuilt) -> dict[str, Any]:
    """The record's account of its rebuild, under `REBUILT_KEY` (module docstring, "The
    record")."""
    return {
        "stopped_ns": rebuilt.stopped_ns,
        "saved_ns": rebuilt.saved_ns,
        "updates": rebuilt.updates,
        "named": list(rebuilt.named),
    }


def _instruments(state: Mapping[str, Any], name: str, day: dt.date) -> Any:
    """The instruments strategy `name`'s save of `day` (its `state`) names (module
    docstring, "The session rebuilt"). Raises LiveError for a save that names none."""
    instruments = state.get(KERNEL_INSTRUMENTS_KEY)
    if not instruments:
        raise LiveError(
            f"{name}: its save of {day} names no instruments (an earlier version of openalgo "
            "wrote it), so what it holds cannot be rebuilt"
        )
    return instruments


def write(journal: Journal, rebuilt: Rebuilt) -> None:
    """Write `rebuilt`'s day-close record of its day (module docstring), then end each
    journal GTT that fired before the session stopped (`Rebuilt.fired`), noted
    `FIRED_BEFORE_STOP`: the record first, so a start that finds a GTT ended finds the
    record that carries its position. Raises JournalError when the journal cannot write
    them."""
    journal.put_day_close(
        rebuilt.name,
        dict(rebuilt.carried),
        dict(rebuilt.user_state),
        rebuilt.version_id,
        day=rebuilt.day,
    )
    for seq in rebuilt.fired:
        journal.set_gtt_state(seq, GttState.FIRED, note=FIRED_BEFORE_STOP)
    for seq in rebuilt.fell:
        journal.set_gtt_state(seq, GttState.FIRED, note=FELL_AFTER_SAVE)


def _opening(saved: Saved, pairs: Mapping[int, int], working: set[int]) -> tuple[str, ...]:
    """The words of each order of the save that opens or adds and still worked when the
    session stopped (`Rebuilt.opening`)."""
    found = []
    for old, new in sorted(pairs.items(), key=lambda pair: pair[1]):
        record = saved.orders.get(old)
        if record is None or new not in working or record.intent.purpose not in ENTRY_PURPOSES:
            continue
        intent = record.intent
        found.append(
            f"its {intent.purpose.value} order {record.order_id or intent.intent_id} "
            f"({intent.action} {intent.quantity} {intent.symbol})"
        )
    return tuple(found)


def _engine(
    spec: Any, day: dt.date, saved: Saved, instruments: Sequence[Mapping[str, Any]], calendar: Any
) -> Any:
    """A kernel session of `day` for `spec` on the saved `instruments`, with the save's
    capital (module docstring). Raises LiveError for a save of another instrument than the
    strategy trades now, and for saved facts its market settings refuse."""
    saved_on = ", ".join(f"{i['exchange']}:{i['symbol']}" for i in instruments)
    traded = {(i.symbol, i.exchange) for i in spec.instruments}
    if traded != {(str(i["symbol"]), str(i["exchange"])) for i in instruments}:
        now_on = ", ".join(f"{i.exchange}:{i.symbol}" for i in spec.instruments)
        raise LiveError(
            f"{spec.name}: its save of {day} is of {saved_on}, and it trades {now_on} now, "
            "so what it holds cannot be rebuilt"
        )
    capital = float(saved.live_state["account"]["capital_rupees"])
    plan = dataclasses.replace(spec.plan, start=day, end=day, capital=capital)
    facts = [
        InstrumentFacts(
            str(item["symbol"]),
            str(item["exchange"]),
            int(item["lot_size"]),
            float(item["tick_size"]),
            item.get("freeze_qty"),
        )
        for item in instruments
    ]
    try:
        with_tick, _ = with_facts(spec.instruments, facts)
        arguments = spec.arguments
        market = market_settings(
            plan,
            list(with_tick),
            {"costs": arguments["costs"], "slippage": arguments["slippage"], "margin": plan.margin},
            announce=False,
        )
    except ConfigError as error:
        raise LiveError(
            f"{spec.name}: its save of {day} is of {saved_on}, which it no longer trades as "
            f"saved ({error}): what it holds cannot be rebuilt"
        ) from None
    config = plan.native_config(deliver_events=False) | market.config
    return session_engine(config, instruments, calendar)


def _restore(
    engine: Any,
    saved: Saved,
    days: tuple[dt.date, dt.date],
    never_sent: list[int],
    name: str,
) -> dict[int, int]:
    """Give `engine` strategy `name`'s save of its session of `days[0]`, carried to
    `days[1]`, standing where it stood; the kernel's (saved id, new id) pairs. Raises
    LiveError naming why the kernel refuses it."""
    day, today = days
    try:
        pairs = call(engine.restore_stopped_state, saved.live_state, to_day(today), never_sent)
    except Exception as error:
        raise LiveError(
            f"{name}: the engine refuses its last save of its session of {day} ({error}), "
            "so what it holds cannot be rebuilt"
        ) from error
    return {int(old): int(new) for old, new in pairs.items()}


def _gtt_views(probe: Any, saved: Saved, days: tuple[dt.date, dt.date], name: str) -> list[dict]:
    """The kernel's GTTs of strategy `name`'s save as `Engine.gtts` dicts, read from
    `probe`, a session given the save with no update (the views the GTT step judges by;
    `days` as `_restore` takes them). Raises LiveError naming why the kernel refuses the
    save."""
    _restore(probe, saved, days, [], name)
    return [dict(view) for view in call(probe.gtts, INSTRUMENT, saved.product)]


def _orders(
    engine: Any, saved: Saved, pairs: Mapping[int, int], journal: Journal, day: dt.date, tick: float
) -> _Orders:
    """Give `engine` the journal's last word of each order the save works and sent (module
    docstring)."""
    done = _Orders()
    unbound = {intent.intent_id for intent in journal.unbound(day=day)}
    queued = {each.intent.intent_id for each in journal.queued(day=day)}
    for old, new in sorted(pairs.items(), key=lambda pair: pair[1]):
        record = saved.orders.get(old)
        if record is None or not saved.sent.get(old, False):
            continue
        intent = record.intent
        order_id = record.order_id or journal.order_id_of(intent.intent_id) or ""
        what = f"its order {intent.intent_id} ({intent.action} {intent.quantity} {intent.symbol})"
        if not order_id and intent.intent_id in unbound | queued:
            where = (
                "waited in OpenAlgo's Action Center"
                if intent.intent_id in queued
                else ("had no known outcome")
            )
            done.named.append(
                f"{what} {where} when the session stopped: this start's read of the books "
                "shows what it filled"
            )
        update = journal.last_update(order_id, day=day) if order_id else None
        if update is None:
            continue
        done.latest_ns = max(done.latest_ns, update.ts_recv_ns)
        ledger = FillLedger(
            engine,
            new,
            tick=tick,
            alerts=NamedWords(done.named),
            filled_units=record.filled_units,
            filled_value=record.filled_value,
        )
        result = ledger.apply(update)
        done.handled.add(new)
        if result.increment is not None or result.ended is not None:
            done.applied += 1
    return done


def _clock(ns: int) -> str:
    """IST wall-clock time of `ns` (UTC nanoseconds), HH:MM:SS."""
    return ist_time(ns).strftime("%H:%M:%S")


__all__ = ["FIRED_BEFORE_STOP", "REBUILT_KEY", "Rebuilt", "rebuild", "write"]
