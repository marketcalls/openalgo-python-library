"""The crash-point sweep of the positional live session on the fake OpenAlgo (the lead's
ruling N5d-5): each scenario's process ended at every journal write and at every venue
call it makes in turn, enumerated, then continued by a restart the same day and,
separately, by a start on the next trading day, and the invariants checked.

**The scenarios** (`SCENARIOS`), each on a CNC leg of SBIN (10 units, base price 500.00)
and an NRML leg of a NIFTY future (one lot of 65 units, base price 120.00), with a stop
3 points below the entry held by a stop GTT: the entry and its stop GTT placed; the stop
trailed (a GTT modify); a breakeven move; a partial exit by the first of two targets (the
stop GTT cut first); a target exit (the stop GTT cancelled, then the exit); the stop GTT
fired with its child filled; a strategy's `validity="gtt"` entry filled; a daily strategy's
pre-open decision sent at the open (CNC only); and the entry with its day stop under
`positional_stops="rearm_daily"` (CNC only). The entry is decided at 14:42:01 IST on Monday
2026-11-16 (09:15 for the daily strategy), and the price moves as the scenario says at
14:43:00.

**The crash points** (`CrashPoints`): every write of the journal (each write method of
`journal.Journal`, the write not made) and every call that changes the broker's books
(placing, modifying or cancelling an order or a GTT), each twice: before the call reaches
the fake (nothing done) and after the fake acted, its answer lost. Only those within the
scenario's window are counted (the start and the close are not: a process that ends in
the close is the crash before the record of unit N5c, and the start sends nothing before
its books are judged). A first run records them in order; each crash run ends the process
at one of them by its place in that order (the runs are deterministic on the fake's
manual clock), as `restart_samples.crashing` does: nothing more is sent, nothing of the
close runs.

**The continuations**: the same day, 30 seconds after the crash, a restart that runs four
minutes; or the market runs on to the day's end with no session (a GTT may fire, a child
or an exit fill), and the next trading day's session runs from 14:40:05 IST for six
minutes. Both end with Ctrl+C, which keeps CNC and NRML legs. Either may have the leg sold
by hand while no session runs (`sold_by_hand`: 10 seconds after the crash, or at the next
day's start, its trades not in the trade book the session reads, so nothing explains the
fall), the price then rising `RISE_AFTER_SALE` points from a minute after the start, which
trails a stop, moves it to breakeven and reaches a target: none of them may send a GTT or
an order for units the account no longer holds. A crash point at a GTT's place or modify
(`FIRE_POINTS`), and one after a GTT modify reached the broker up to the place of the exit
that waited for it (`fire_points`: a partial exit's cut, the review of unit N5d, round 5,
finding 3), is continued too with the price fallen `FALL_WHILE_DOWN` points from the
crash on, through the leg's stop, so a stop GTT the call left at the broker fires and its
child fills while no session runs (`continue_fired_same_day`, `continue_fired_next_day`;
the review of unit N5d, round 4, finding 1); the next day too with the price gapped through
the stop's trigger and its child's limit (`GAP_WHILE_DOWN`), so the GTT fires and its child
rests unfilled until the close ends it (`continue_gapped_next_day`; the review of unit N5d,
round 6, finding 2): the next day's start must protect the leg again; and the same day with
that gap, the child cancelled by the trader before selling the leg by hand
(`continue_cancelled_child_sold`; the review of unit N5d, round 5, finding 1): no exit may
follow the cancelled child for units the account no longer holds. And, with a sale by hand,
the trader cancels the stop GTT and sells the leg while no session runs, a restart the same
day keeps the leg locked, and the next trading day's start finds the account holding none of
it with no order of it today (`continue_closed_by_hand_next_day`; the lead's ruling 9 of
2026-11-30): the leg is closed as a fired stop with no child found, with no lock.

**The invariants** (`check`), over the fake's books and the continuation's outcome:
never two stop GTTs of one leg active at once; never a GTT placed or modified for more
units than the account holds on the leg's side; never an exit the books do not explain
(each fill the engine took is a broker order's, by units, or a fired GTT's missed child,
flagged price_unverified; no fill adopted from another order's trade, since no other
order trades); entries locked exactly with an alert (a reconciliation or GTT lock comes
with an ERROR or RECONCILE_MISMATCH alert naming the strategy; the engine's units equal the
broker's, but after a sale by hand under such a lock, or under a reconciliation lock for
an exit order that worked at the crash, continued on a later day (`EXIT_UNHEARD`); and with
nothing done outside the session no reconciliation lock stands while they are equal, nor a
lock of a GTT whose fate is unknown while every GTT of the strategy rests followed); every
order working and GTT resting at the broker is followed by the session (the journal's open
orders and GTTs) or named in its lines; and the leg is protected at the end
(`crash_sweep_protect`: one stop at the broker for the units held, no line or alert
calling a stop confirmed that the broker does not hold, and the time a leg held units with
none counted in the result's unprotected windows; the session invariant "protected"
is waived for the crashed run only, whose windows end with the process, and takes a leg
whose stop GTT the session reports not confirmed as left unprotected by decision, since
the session never counts such a GTT as covered: the lead's ruling 2 of 2026-11-30). A start refused
is a finding too, unless the scenario's crash point makes the refusal the design's
(`DECIDED_REFUSAL`; after a sale by hand, `AMBIGUOUS_REFUSAL`, and `FLAT_REFUSAL` when its
words name each order of the strategy still working at the broker, which a refused start
leaves there). The session invariants of 16-session-design
7.1 run too; after a sale by hand that the next day's start finds settled (`SETTLED`), the
sum rule is waived: the strategy starts flat, and no kernel holds the earlier day's fills;
and isolation (I5) is waived when the start bound the sale by hand, in a broker's order
book, which names no strategy, as an exit whose place the crash left unanswered (one order
of the intent's shape placed after it is the intent's, 16-session-design 5.5) or as the
child of a GTT gone from a book of active GTTs (an order of the child's shape placed since,
20-positional-live 3.2): the leg's units are right either way.

Times are UTC nanoseconds on the fake's clock, prices rupees, quantities units.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import functools
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from carry_samples import DAY1, DAY2, FUTURE, FUTURE_LOT, journal_of, list_future, on, to_day
from crash_sweep_protect import (
    no_stop_falsely_confirmed,
    one_stop_for_the_units,
    unprotected_counted,
)
from daily_samples import daily_world
from fake_openalgo import rest as rest_module
from positional_samples import gtt_world
from restart_samples import Crash, crashing
from session_invariants import InvariantBroken, assert_session_invariants
from session_samples import NS, StopFlag

import openalgo.backtest as bt
from openalgo.backtest._live._journal_gtt_rows import GttState
from openalgo.backtest._live._order_state import ENTRY_PURPOSES
from openalgo.backtest._live._types import Mode
from openalgo.backtest._live._venue_children import missed_child_id
from openalgo.backtest._live.journal import Journal
from openalgo.backtest.errors import LiveError, PreflightError

#: The journal's write methods (`journal.Journal` and its parts).
JOURNAL_WRITES = (
    "record_intent",
    "bind",
    "mark_unbound",
    "mark_not_placed",
    "mark_queued",
    "record_update",
    "put_rms_state",
    "put_user_state",
    "put_day_close",
    "keep_refusal",
    "clear_refusals",
    "put_decided_bar",
    "record_gtt",
    "bind_gtt",
    "set_gtt_state",
    "set_gtt_terms",
    "bind_gtt_child",
    "fire_unanswered",
    "take_unanswered_gone",
    "set_stop",
    "clear_stop",
    "record_version",
)
#: The calls that change the broker's books.
VENUE_CALLS = (
    "placeorder",
    "modifyorder",
    "cancelorder",
    "placegttorder",
    "modifygttorder",
    "cancelgttorder",
)
#: The locks that mean the session could not tell something: a reconciliation mismatch and
#: a GTT whose fate is unresolved.
RECONCILIATION = "reconciliation"
GTT_UNRESOLVED = "gtt_unresolved"
CANNOT_TELL = frozenset({RECONCILIATION, GTT_UNRESOLVED})
#: The words of the one refusal of a start the design makes after a crash (unit N5c, the
#: lead's ruling D5): the next day's start, when an order still worked at a crash before
#: the day-close record and the books show units its last save and the journal's updates
#: do not (the trade book covers only today, so what it filled cannot be told from units
#: of the user's own). The sweep counts it as kept, not broken.
DECIDED_REFUSAL = "without its day-close record, and the books show"
#: The words of the refusal a same-day restart keeps for a leg whose stop is a day stop order
#: (MIS, or `positional_stops="rearm_daily"`) that the books show flat with nothing to
#: explain it (16-session-design 5.5): the sweep counts it as kept after a sale by hand.
FLAT_REFUSAL = "OpenAlgo's books show none and no trade explains it"
#: The words of the refusal of a restart whose unanswered order (an exit whose answer the
#: crash lost) the order book cannot tell apart from the sale by hand, which has its very
#: shape (16-session-design 5.5): kept after a sale by hand too.
AMBIGUOUS_REFUSAL = "cannot be told apart in the order book from"
#: The one difference of the engine's units from the broker's that the sweep accepts beside
#: a sale by hand (put to the lead for a ruling, the review of unit N5d, round 3, finding 4;
#: it follows 20-positional-live 4.3 and 7.3): an exit order that worked at a crash before
#: the day-close record, continued on a later day, whose fill cannot be told then
#: (`_exit_unheard`), so the start locks entries as a mismatch with an alert and exits
#: nothing. Seen on the partial exit's order of 5 units, continued the next day: the engine
#: holds 10, the broker 5 with the stop GTT cut to 5. A same-day restart reads its fill in
#: the order and trade books.
EXIT_UNHEARD = "an exit that worked at the crash, continued on a later day"
#: The banner's words of a strategy whose earlier day's session, which stopped without its
#: day-close record, the books show settled by hand: it starts flat
#: (`_carry_unrecorded.Unrecorded.settled`).
SETTLED = "with no day-close record is closed at the broker"
#: How the alerts that tell a lock begin (an ERROR or RECONCILE_MISMATCH alert, `alerted`).
LOCK_ALERTS = ("alert error: ", "alert reconcile_mismatch: ")
#: The words of an open position whose stop GTT the session does not call confirmed.
UNTOLD_NOTE = "not confirmed at the broker"
#: How long each continuation runs, seconds, and the wait before a same-day restart.
SAME_DAY_RUN_S, NEXT_DAY_RUN_S, RESTART_AFTER_S = 240, 360, 30
#: How far the price falls below the leg's base (points) from the crash on in a fire's
#: continuation (`continue_fired_same_day`): through every stop of the scenarios, 3 points
#: below the entry, or a trail's 3 points below the 4-point rise.
FALL_WHILE_DOWN = 4.0
#: How far the price gaps below each leg's base (points, by leg name) from the crash on in
#: the cancelled child's continuation: through every stop of the scenarios and its child's
#: limit (1 percent beyond its trigger, on the tick), so a stop GTT at the broker fires and
#: its child rests unfilled.
GAP_WHILE_DOWN = {"Cnc": 9.0, "Nrml": 5.0}
#: The crash points a fire's continuations follow too (module docstring): the calls that
#: place or modify a GTT, before they reach the fake and after it acted.
FIRE_POINTS = frozenset(
    f"{when} {call}" for when in ("before", "after") for call in ("placegttorder", "modifygttorder")
)
#: The crash point after which a GTT modify reached the broker, and the one before the
#: place of the exit that waited for it (`fire_points`).
MODIFY_REACHED, EXIT_PLACE = "after modifygttorder", "before placeorder"
#: After a crash, when a sale by hand is made (seconds; before the restart), and how far the
#: price rises (points) a minute after the continuation starts (module docstring).
SOLD_AFTER_S, RISE_AFTER_SALE, RISE_AFTER_S = 10, 4.0, 60


@dataclasses.dataclass(frozen=True)
class Leg:
    """Where a scenario trades: the instrument, its product, the units bought, the base
    price (rupees) and the exchange's session start a test uses."""

    name: str
    symbol: str
    exchange: str
    product: str
    units: int
    base: float


CNC = Leg("Cnc", "SBIN", "NSE", "CNC", 10, 500.0)
NRML = Leg("Nrml", FUTURE, "NFO", "NRML", FUTURE_LOT, 120.0)


@dataclasses.dataclass(frozen=True)
class Scenario:
    """One scenario of the sweep (module docstring): its name, the leg rules of the entry
    (`rules`, made per leg by `rules_of`), the move of the price at 14:43:00 in points
    from the base (None: no move), whether the entry is a `validity="gtt"` order resting
    1 point below the base, the window of its crash points (IST (h, m, s) of the day), the
    run's own end (a Ctrl+C), its `bt.live` options, and whether it is a daily strategy
    started before the open."""

    name: str
    rules: Callable[[], dict[str, Any]]
    move: float | None
    window: tuple[tuple[int, int, int], tuple[int, int, int]]
    stop_at: tuple[int, int, int]
    gtt_entry: bool = False
    options: tuple[tuple[str, Any], ...] = ()
    daily: bool = False


def _stop() -> dict[str, Any]:
    return {"stop": bt.points(3)}


SCENARIOS = (
    Scenario("entry", _stop, None, ((14, 42, 0), (14, 42, 30)), (14, 44, 0)),
    Scenario(
        "trail",
        lambda: {"stop": bt.points(3), "trail": bt.trail_points(3)},
        4.0,
        ((14, 43, 0), (14, 44, 30)),
        (14, 45, 0),
    ),
    Scenario(
        "breakeven",
        lambda: {"stop": bt.points(3), "breakeven": bt.breakeven(bt.points(2))},
        3.0,
        ((14, 43, 0), (14, 44, 30)),
        (14, 45, 0),
    ),
    Scenario(
        "partial",
        lambda: {"stop": bt.points(3), "targets": [(bt.points(2), 0.5), (bt.points(4), 0.5)]},
        2.5,
        ((14, 43, 0), (14, 44, 30)),
        (14, 45, 0),
    ),
    Scenario(
        "target",
        lambda: {"stop": bt.points(3), "target": bt.points(2)},
        3.0,
        ((14, 43, 0), (14, 44, 30)),
        (14, 45, 0),
    ),
    Scenario("fired", _stop, -4.0, ((14, 43, 0), (14, 45, 0)), (14, 46, 0)),
    Scenario("gtt_entry", _stop, -1.5, ((14, 42, 0), (14, 44, 0)), (14, 45, 0), gtt_entry=True),
    Scenario(
        "daily",
        _stop,
        None,
        ((9, 14, 50), (9, 16, 30)),
        (9, 18, 0),
        daily=True,
    ),
    Scenario(
        "rearm",
        _stop,
        None,
        ((14, 42, 0), (14, 42, 30)),
        (14, 44, 0),
        options=(("positional_stops", "rearm_daily"),),
    ),
)
#: The scenarios of the CNC leg only (module docstring).
CNC_ONLY = frozenset({"daily", "rearm"})


def fire_points(events: Sequence[str]) -> frozenset[int]:
    """The crash points (their place in `events`, the recorded order) a fire's
    continuations follow (module docstring): each in `FIRE_POINTS`, and each after a GTT
    modify reached the broker (`MODIFY_REACHED`) up to the place of the exit that waited
    for it (`EXIT_PLACE`, the first after it), when one comes."""
    points = {index for index, event in enumerate(events) if event in FIRE_POINTS}
    for start, event in enumerate(events):
        if event != MODIFY_REACHED or EXIT_PLACE not in events[start:]:
            continue
        end = events.index(EXIT_PLACE, start)
        points |= set(range(start, end + 1))
    return frozenset(points)


def strategy_of(scenario: Scenario, leg: Leg) -> type[bt.Strategy]:
    """The strategy class of `scenario` on `leg`: it buys `leg.units` once (kept in its
    `self.state`, so a restart buys no more) with the scenario's rules."""
    rules = scenario.rules()
    entry: dict[str, Any] = dict(rules)
    if scenario.gtt_entry:
        entry |= {"price": leg.base - 1.0, "validity": "gtt"}

    def on_bar(self: bt.Strategy, bar: Any) -> None:
        if not self.state.get("bought"):
            self.state["bought"] = True
            self.buy(leg.units, **entry)

    return type(
        f"Sweep{leg.name}{scenario.name.title().replace('_', '')}",
        (bt.Strategy,),
        {
            "symbol": leg.symbol,
            "exchange": leg.exchange,
            "interval": "D" if scenario.daily else "1m",
            "product": leg.product,
            "on_bar": on_bar,
        },
    )


@dataclasses.dataclass
class CrashPoints:
    """The scenario's crash points (module docstring): while `active`, each journal write
    and venue call within [`from_ns`, `to_ns`) is an event; a recording run keeps them in
    `seen`, a crash run raises `Crash` at the one numbered `target`."""

    clock: Callable[[], int]
    from_ns: int
    to_ns: int
    target: int | None = None
    active: bool = True
    seen: list[tuple[str, int]] = dataclasses.field(default_factory=list)

    def event(self, name: str) -> None:
        """One event (module docstring)."""
        now = self.clock()
        if not self.active or not self.from_ns <= now < self.to_ns:
            return
        index = len(self.seen)
        self.seen.append((name, now))
        if self.target is not None and index == self.target:
            self.active = False
            raise Crash(f"the process ends at {name}, event {index}")

    def install(self, monkeypatch: Any) -> None:
        """Hook the journal's writes and the fake's answers to the venue calls."""
        points = self
        for name in JOURNAL_WRITES:
            original = getattr(Journal, name)

            def write(
                journal: Any,
                *args: Any,
                _name: str = name,
                _original: Any = original,
                **kwargs: Any,
            ) -> Any:
                points.event(f"write {_name}")
                return _original(journal, *args, **kwargs)

            monkeypatch.setattr(Journal, name, write)
        answer = rest_module.RestHandler._answer

        def answered(handler: Any, request: Any) -> Any:
            endpoint = request.url.path.removeprefix(rest_module.API_PREFIX)
            if endpoint in VENUE_CALLS:
                points.event(f"before {endpoint}")
            response = answer(handler, request)
            if endpoint in VENUE_CALLS:
                points.event(f"after {endpoint}")
            return response

        monkeypatch.setattr(rest_module.RestHandler, "_answer", answered)


@dataclasses.dataclass
class GttCalls:
    """Each GTT place and modify the fake took: (action, units, the leg's units at the
    broker then), the child's limit each asked for (rupees, `limits`), and its spy on the
    routes."""

    leg: Leg
    taken: list[tuple[str, int, int]] = dataclasses.field(default_factory=list)
    limits: list[float] = dataclasses.field(default_factory=list)

    def install(self, monkeypatch: Any) -> None:
        """Spy on the fake's GTT place and modify routes."""
        for endpoint in ("placegttorder", "modifygttorder"):
            route = rest_module.ROUTES[endpoint]

            def spied(venue: Any, payload: dict[str, Any], _route: Any = route) -> Any:
                if payload.get("symbol") == self.leg.symbol:
                    self.taken.append(
                        (
                            str(payload.get("action")),
                            int(payload.get("quantity", 0)),
                            units_held(venue, self.leg),
                        )
                    )
                    self.limits.append(float(payload.get("price", 0.0)))
                return _route(venue, payload)

            monkeypatch.setitem(rest_module.ROUTES, endpoint, spied)


def units_held(venue: Any, leg: Leg) -> int:
    """The leg's units at the fake's selected book: its holdings and position for CNC."""
    book = venue.book
    held = book.positions.net(leg.symbol, leg.exchange)
    if leg.product == "CNC":
        holding = book.holdings.get((leg.symbol, leg.exchange))
        held += 0 if holding is None else holding[0]
    return held


@dataclasses.dataclass
class Sweep:
    """One crash point's world, its scenario, leg and strategy, the GTT spy, the events,
    the units each order of an earlier day filled (the next day's books hold none), and the
    order IDs of the sales by hand (`sales`: an earlier day's are in no book of today's)."""

    world: Any
    scenario: Scenario
    leg: Leg
    strategy: type[bt.Strategy]
    points: CrashPoints
    gtt_calls: GttCalls
    earlier_fills: dict[str, int] = dataclasses.field(default_factory=dict)
    sold_by_hand: bool = False
    sales: set[str] = dataclasses.field(default_factory=set)
    continued_ns: int = 0
    lines_from: int = 0


def build(
    make_fake_openalgo: Any,
    monkeypatch: Any,
    folder: Any,
    scenario: Scenario,
    leg: Leg,
    *,
    analyzer: bool,
    history: bool,
    target: int | None,
) -> Sweep:
    """A fresh world of `scenario` on `leg` in `folder`, its hooks installed (module
    docstring), the crash at event `target` (None: a recording run)."""
    if scenario.daily:
        shaped = functools.partial(make_fake_openalgo, gtt_history=history)
        world = daily_world(shaped, monkeypatch, folder, analyzer=analyzer)
    else:
        world = gtt_world(
            make_fake_openalgo,
            monkeypatch,
            folder,
            analyzer=analyzer,
            history=history,
            trades_until=(15, 32),
        )
    base_day = DAY1
    if not history:
        world.fake.sandbox_gtt_book_active_only()
    world.trace.waive("books agree", "the process ends at a crash point before the books agree")
    world.future = None
    if leg is NRML:
        list_future(world, FUTURE)
        _future_trades(world, leg)
    _moves(world, scenario, leg)
    start, end = scenario.window
    points = CrashPoints(world.fake.clock.now, on(base_day, *start), on(base_day, *end), target)
    points.install(monkeypatch)
    gtt_calls = GttCalls(leg)
    gtt_calls.install(monkeypatch)
    crashing(monkeypatch)
    world.day = base_day
    return Sweep(world, scenario, leg, strategy_of(scenario, leg), points, gtt_calls)


def _future_trades(world: Any, leg: Leg) -> None:
    """The future trades a lot every 10 s from the start to 15:32 at `world.future_price`."""
    fake = world.fake
    world.future_price = lambda now_ns: leg.base
    start, end = fake.clock.now(), on(DAY1, 15, 32)
    fake.trade(leg.symbol, leg.exchange, leg.base, volume=leg.units)
    for instant in range(start + 10 * NS, end, 10 * NS):
        world.script.at(
            instant,
            lambda: fake.trade(
                leg.symbol, leg.exchange, world.future_price(fake.clock.now()), volume=leg.units
            ),
        )


def _moves(world: Any, scenario: Scenario, leg: Leg) -> None:
    """The scenario's price from 14:43:00 (module docstring)."""
    if scenario.move is None:
        return
    moved_at, price = on(DAY1, 14, 43), leg.base + scenario.move
    if leg is CNC:
        before = world.script.price
        world.script.price = lambda now_ns: price if now_ns >= moved_at else before(now_ns)
    else:
        world.future_price = lambda now_ns: price if now_ns >= moved_at else leg.base


def run_first(sweep: Sweep) -> Any:
    """The scenario's first run, to its own end (a Ctrl+C), or to the crash: the outcome,
    or None when it crashed. Raises what the run raises but the crash."""
    world, scenario = sweep.world, sweep.scenario
    world.stop_at(on(DAY1, *scenario.stop_at))
    options = dict(scenario.options)
    try:
        return world.run(sweep.strategy, **options)
    except Crash:
        return None


def crashed_at(
    make_fake_openalgo: Any,
    folder: Any,
    name: str,
    leg: Leg,
    analyzer: bool,
    history: bool,
    event: str,
    *,
    after: str | None = None,
) -> tuple[Sweep, Any]:
    """Scenario `name` on `leg` in `folder`, its process ended at the first `event` (a
    crash point, as `CrashPoints` names it) after the first event `after` (None: from the
    window's start), found by a recording run on a world of its own: the crashed sweep,
    whose hooks stay installed, and their `pytest.MonkeyPatch`, which the caller undoes
    (`patch.undo()`) once the continuation is checked."""
    scenario = next(s for s in SCENARIOS if s.name == name)
    shape = {"analyzer": analyzer, "history": history}
    with pytest.MonkeyPatch.context() as patch:
        recorded = build(
            make_fake_openalgo, patch, folder / "r", scenario, leg, **shape, target=None
        )
        assert run_first(recorded) is not None
        events = [seen for seen, _ in recorded.points.seen]
        start = 0 if after is None else events.index(after) + 1
        target = events.index(event, start)
    patch = pytest.MonkeyPatch()
    sweep = build(make_fake_openalgo, patch, folder / "c", scenario, leg, **shape, target=target)
    assert run_first(sweep) is None
    return sweep, patch


def continue_same_day(
    sweep: Sweep,
    *,
    sold_by_hand: bool = False,
    before_sale: Callable[[Sweep], None] | None = None,
) -> Any:
    """The same day's restart, `RESTART_AFTER_S` after the crash, run for `SAME_DAY_RUN_S`,
    the leg `sold_by_hand` first when asked (module docstring), `before_sale` run at the
    broker just before the sale when given. Returns its outcome, or the error that refused
    it."""
    world = sweep.world
    sweep.points.active = False
    if sold_by_hand:
        world.script.sleep(SOLD_AFTER_S)
        if before_sale is not None:
            before_sale(sweep)
        sell_by_hand(sweep)
        world.script.sleep(RESTART_AFTER_S - SOLD_AFTER_S)
    else:
        world.script.sleep(RESTART_AFTER_S)
    world.stop, world.feed = StopFlag(), None
    world.stop_at(world.fake.clock.now() + SAME_DAY_RUN_S * NS)
    return _run(sweep)


def fall_while_down(sweep: Sweep, points: float = FALL_WHILE_DOWN) -> None:
    """From now on the leg's price stands `points` below its base: SBIN's script price, or
    the future's traded price, which the fake's GTTs fire on while no session runs."""
    world, leg = sweep.world, sweep.leg
    now, price = world.fake.clock.now(), leg.base - points
    if leg is CNC:
        before = world.script.price
        world.script.price = lambda now_ns: price if now_ns >= now else before(now_ns)
    else:
        moved = world.future_price
        world.future_price = lambda now_ns: price if now_ns >= now else moved(now_ns)


def continue_fired_same_day(sweep: Sweep) -> Any:
    """`continue_same_day` with the price fallen `FALL_WHILE_DOWN` points from the crash
    on: a stop GTT at the broker fires and its child fills while no session runs."""
    fall_while_down(sweep)
    return continue_same_day(sweep)


def continue_fired_next_day(sweep: Sweep) -> Any:
    """`continue_next_day` with the price fallen as `continue_fired_same_day` says until the
    day's end: the next day's start finds what fired while no session ran."""
    fall_while_down(sweep)
    return continue_next_day(sweep)


def continue_gapped_next_day(sweep: Sweep) -> Any:
    """`continue_next_day` with the price gapped `GAP_WHILE_DOWN` points from the crash on
    until the day's end: a stop GTT at the broker fires and its LIMIT child rests unfilled
    until the close ends it, so the next day's start finds the GTT fired with no fill."""
    fall_while_down(sweep, GAP_WHILE_DOWN[sweep.leg.name])
    return continue_next_day(sweep)


def continue_cancelled_child_sold(sweep: Sweep) -> Any:
    """`continue_same_day` with the price gapped `GAP_WHILE_DOWN` points from the crash on,
    so a stop GTT at the broker fires and its child rests unfilled; the trader cancels
    every order of the strategy working at the broker (that child), then sells the leg by
    hand (module docstring)."""
    fall_while_down(sweep, GAP_WHILE_DOWN[sweep.leg.name])
    return continue_same_day(sweep, sold_by_hand=True, before_sale=cancel_working)


def cancel_working(sweep: Sweep) -> None:
    """Cancel every order of the sweep's strategy working at the fake's book."""
    fake, name = sweep.world.fake, sweep.strategy.__name__
    client = fake.client()
    for order in fake.orders(fake.mode):
        if order.strategy == name and order.status in ("open", "trigger pending"):
            client.cancelorder(order_id=order.order_id, strategy=order.strategy)


def cancel_stop_gtts(sweep: Sweep) -> None:
    """Cancel every GTT of the sweep's strategy resting at the fake, as the trader would
    by hand."""
    fake, name = sweep.world.fake, sweep.strategy.__name__
    client = fake.client()
    for gtt in fake.gtts(fake.mode):
        if gtt.active and gtt.strategy == name:
            client.cancelgttorder(trigger_id=gtt.trigger_id, strategy=gtt.strategy)


def continue_closed_by_hand_same_day(sweep: Sweep) -> Any:
    """`continue_same_day` after the trader cancels the stop GTT and sells the leg by hand
    while no session runs (module docstring)."""
    return continue_same_day(sweep, sold_by_hand=True, before_sale=cancel_stop_gtts)


def continue_closed_by_hand_next_day(sweep: Sweep) -> Any:
    """`continue_closed_by_hand_same_day`, then `continue_next_day` (module docstring):
    the next day's outcome, or the error that refused it."""
    continue_closed_by_hand_same_day(sweep)
    return continue_next_day(sweep)


def continue_sold_by_hand(sweep: Sweep) -> Any:
    """`continue_same_day` with the leg sold by hand while no session runs."""
    return continue_same_day(sweep, sold_by_hand=True)


def continue_next_day_sold_by_hand(sweep: Sweep) -> Any:
    """`continue_next_day` with the leg sold by hand at the next day's start."""
    return continue_next_day(sweep, sold_by_hand=True)


def sell_by_hand(sweep: Sweep) -> None:
    """Sell the account's units of the leg by hand (a MARKET order of no strategy of the
    session), the sale's trades left out of every trade book the session reads, so nothing
    explains the fall; then the price rises `RISE_AFTER_SALE` points from `RISE_AFTER_S`
    after the continuation's start (module docstring)."""
    world, leg = sweep.world, sweep.leg
    sweep.sold_by_hand = True
    held = units_held(world.fake._venue, leg)
    if held > 0:
        answer = world.fake.client().placeorder(
            strategy="manual",
            symbol=leg.symbol,
            action="SELL",
            exchange=leg.exchange,
            price_type="MARKET",
            product=leg.product,
            quantity=held,
        )
        world.fake.hide_trades(str(answer["orderid"]), reads=10_000)
        sweep.sales.add(str(answer["orderid"]))
    rise_at = world.fake.clock.now() + (RESTART_AFTER_S - SOLD_AFTER_S + RISE_AFTER_S) * NS
    if leg is CNC:
        before = world.script.price
        world.script.price = lambda now_ns: (
            before(now_ns) + (RISE_AFTER_SALE if now_ns >= rise_at else 0.0)
        )
    else:
        moved = world.future_price
        world.future_price = lambda now_ns: (
            moved(now_ns) + (RISE_AFTER_SALE if now_ns >= rise_at else 0.0)
        )


def continue_next_day(
    sweep: Sweep,
    *,
    sold_by_hand: bool = False,
    before_start: Callable[[Sweep], None] | None = None,
) -> Any:
    """The market runs to the day's end with no session, then the next trading day's
    session, the leg `sold_by_hand` at its start when asked (module docstring), and
    `before_start` run first when given (what a test does at the broker before it). Returns
    its outcome, or the error that refused it."""
    world, leg = sweep.world, sweep.leg
    sweep.points.active = False
    world.script.sleep((on(DAY1, 15, 32) - world.fake.clock.now()) / NS)
    fake = world.fake
    # The exchange's close ends the day's orders still working (the fake's day boundary
    # clears them with no word, which the session invariants would read as working).
    client = fake.client()
    for order in fake.orders(fake.mode):
        if order.status in ("open", "trigger pending"):
            client.cancelorder(order_id=order.order_id, strategy=order.strategy)
    sweep.earlier_fills = {o.order_id: o.filled for o in fake.orders(fake.mode)}
    world.script.price = lambda now_ns: CNC.base
    world.future_price = lambda now_ns: leg.base
    world.future = FUTURE if leg is NRML else None
    world.day = DAY1
    to_day(world, DAY2)
    if before_start is not None:
        before_start(sweep)
    if sold_by_hand:
        sell_by_hand(sweep)
    world.stop, world.feed = StopFlag(), None
    world.stop_at(on(DAY2, 14, 40, 5) + NEXT_DAY_RUN_S * NS)
    return _run(sweep)


def _run(sweep: Sweep) -> Any:
    world = sweep.world
    sweep.continued_ns, sweep.lines_from = world.fake.clock.now(), len(world.lines)
    try:
        return world.run(sweep.strategy, **dict(sweep.scenario.options))
    except (LiveError, PreflightError) as error:
        return error


def check(
    sweep: Sweep, outcome: Any, alerted: list[str], said: Sequence[str] | None = None
) -> list[str]:
    """The invariants (module docstring) after a continuation whose `outcome` is given
    (or the error that refused it), `alerted` the texts of the runs' alerts and `said`
    those of the continuation alone (`alerted`; None: `alerted` are the continuation's, a
    caller that cleared the log before it): each one broken, in words, none when all
    hold."""
    if isinstance(outcome, Exception):
        if _decided(outcome) or _ambiguous(sweep, outcome):
            return []
        if _flat_refused(sweep, outcome):
            return _working_named(sweep, outcome)
        return [f"the start was refused: {outcome}"]
    if _sale_taken_as_unanswered(sweep):
        # A broker's order book names no strategy, and the sale by hand has the shape of an
        # exit the crash left unanswered, or of a gone GTT's child: the start binds it as
        # that order (module docstring), which leaves the leg's units right either way.
        sweep.world.trace.waive("isolation", "the sale by hand bound as the session's order")
    if sweep.sold_by_hand and any(SETTLED in line for line in sweep.world.lines):
        # The sale by hand closed what the earlier day's session held and the strategy
        # started flat: no kernel holds that day's own fills, which the sum rule (I4) takes
        # an earlier run's kernels to hold.
        sweep.world.trace.waive(
            "the sum rule", "an earlier day's units were sold by hand and the start began flat"
        )
    broken: list[str] = []
    broken += _one_stop_gtt(sweep)
    broken += _gtts_within(sweep)
    broken += _exits_explained(sweep, outcome)
    broken += _locks_and_units(sweep, outcome, alerted)
    broken += _followed(sweep)
    held = units_held(sweep.world.fake._venue, sweep.leg)
    broken += one_stop_for_the_units(sweep, held)
    broken += unprotected_counted(sweep, outcome, held)
    lines = sweep.world.lines[sweep.lines_from :]
    broken += no_stop_falsely_confirmed(
        sweep, outcome, [*lines, *(alerted if said is None else said)]
    )
    _untold_left_unprotected(sweep, outcome, held)
    try:
        sweep.world.trace.check_now(assert_session_invariants)
    except InvariantBroken as error:
        broken.append(f"session invariant: {error}")
    return broken


def _untold_left_unprotected(sweep: Sweep, outcome: Any, held: int) -> None:
    """A leg the account holds whose stop GTT the session reports not confirmed (a restart
    could not tell where it stands, or the follower found it gone) is not counted covered
    by the session, even when the broker still holds that GTT (the lead's ruling 2 of
    2026-11-30): the session invariant 7.1 then takes the decided end, which it checks
    names the leg with no confirmed stop and in an ERROR alert, instead of the count."""
    name = sweep.strategy.__name__
    rows = [p for p in outcome.open_positions if p.strategy == name]
    if held > 0 and rows and all(UNTOLD_NOTE in (p.note or "") for p in rows):
        sweep.world.trace.left_unprotected_by_decision(
            name, "20-positional-live 3.1: a stop GTT no read showed resting is not covered"
        )


def _sale_taken_as_unanswered(sweep: Sweep) -> bool:
    """Whether the session bound an order of the sale by hand to one of its intents, or as
    a GTT's child, in a broker's book, which names no strategy (`check`)."""
    fake = sweep.world.fake
    if not sweep.sold_by_hand or fake.mode is not Mode.LIVE:
        return False
    sales = {order.order_id for order in fake.orders(fake.mode) if order.strategy == "manual"}
    sales |= sweep.sales
    bound: set[str] = set()
    with journal_of(sweep.world) as journal:
        for day in {DAY1, _day_of(sweep.world)}:
            bound |= {order.order_id for order in journal.bound_orders(day=day)}
            for gtt in journal.day_gtts(sweep.strategy.__name__, day=day):
                child = journal.gtt_child(gtt.seq)
                bound |= set() if child is None else {child.order_id}
    return bool(sales & bound)


def _decided(error: Exception) -> bool:
    """Whether a refused start is the design's (`DECIDED_REFUSAL`): every failure of a
    preflight refusal is the next day's refusal of an order that worked at a crash before
    the day-close record."""
    failures = getattr(error, "failures", ())
    return bool(failures) and all(DECIDED_REFUSAL in failure for failure in failures)


def _flat_refused(sweep: Sweep, error: Exception) -> bool:
    """Whether a refused start is one a sale by hand makes the design's: the same-day
    refusal of a leg whose stop is a day stop order (`FLAT_REFUSAL`)."""
    day_stop = dict(sweep.scenario.options).get("positional_stops") == "rearm_daily"
    return sweep.sold_by_hand and day_stop and FLAT_REFUSAL in str(error)


def _ambiguous(sweep: Sweep, error: Exception) -> bool:
    """Whether a refused start is the refusal of an unanswered order a sale by hand cannot
    be told apart from (`AMBIGUOUS_REFUSAL`), which the sale makes the design's."""
    return sweep.sold_by_hand and AMBIGUOUS_REFUSAL in str(error)


def _working_named(sweep: Sweep, error: Exception) -> list[str]:
    """A refused start sends nothing, so the leg's day stop works on at the broker after a
    sale by hand, for units the account no longer holds: the refusal names each order of
    the strategy still working, and then 7.1's checks of what works at the broker
    (`exits within the position`, `no orphan`) are waived for the world, as the refusal
    leaves it to the trader."""
    fake, name = sweep.world.fake, sweep.strategy.__name__
    working = [
        order.order_id
        for order in fake.orders(fake.mode)
        if order.strategy == name and order.status in ("open", "trigger pending")
    ]
    unnamed = [order_id for order_id in working if order_id not in str(error)]
    if unnamed:
        return [f"the refusal names no working order of {', '.join(unnamed)}: {error}"]
    reason = "a refused start sends nothing: the stop order its words name works on"
    sweep.world.trace.waive("exits within the position", reason)
    sweep.world.trace.waive("no orphan", reason)
    return []


def _one_stop_gtt(sweep: Sweep) -> list[str]:
    """Never two stop GTTs (SELL, of a long leg) of the leg active at once."""
    leg, fake = sweep.leg, sweep.world.fake
    spans = []
    for gtt in fake.gtts(fake.mode):
        if gtt.symbol != leg.symbol or gtt.action != "SELL":
            continue
        ended = float("inf") if gtt.active else (gtt.updated_ns or gtt.created_ns)
        spans.append((gtt.created_ns, ended, gtt.trigger_id))
    spans.sort()
    broken = []
    for (_, end, first), (later, _, second) in zip(spans, spans[1:], strict=False):
        if later < end:
            broken.append(f"stop GTTs {first} and {second} were active at once")
    return broken


def _gtts_within(sweep: Sweep) -> list[str]:
    """Never a stop GTT placed or modified for more units than the account held."""
    return [
        f"a SELL GTT for {units} units was {'sent'} while the account held {held}"
        for action, units, held in sweep.gtt_calls.taken
        if action == "SELL" and units > held
    ]


def _exits_explained(sweep: Sweep, outcome: Any) -> list[str]:
    """Each fill the engine took in the continuation is a broker order's (no more units
    than it filled) or a fired GTT's missed child, flagged price_unverified; none is
    adopted from another order's trade."""
    fake = sweep.world.fake
    filled = dict(sweep.earlier_fills)
    filled |= {o.order_id: o.filled for o in fake.orders(fake.mode)}
    missed = {missed_child_id(g.trigger_id) for g in fake.gtts(fake.mode) if not g.active}
    # A place whose answer the crash lost and that a start took as gone is named by its
    # journal number (`_session_gtts`).
    with journal_of(sweep.world) as journal:
        day_gtts = journal.day_gtts(sweep.strategy.__name__, day=DAY1)
    missed |= {missed_child_id(f"g{g.seq}") for g in day_gtts if g.trigger_id is None}
    taken: dict[str, int] = {}
    broken = []
    for fill in outcome.fills:
        if fill.order_id in missed:
            if "price_unverified" not in fill.flags:
                broken.append(f"a missed child's fill not flagged: {fill}")
            continue
        if not fill.order_id or fill.purpose == "external":
            broken.append(f"a fill adopted from another order's trade: {fill}")
            continue
        taken[fill.order_id] = taken.get(fill.order_id, 0) + fill.units
    for order_id, units in taken.items():
        if units > filled.get(order_id, 0):
            broken.append(
                f"the engine took {units} units of order {order_id}, the broker filled "
                f"{filled.get(order_id, 0)}"
            )
    return broken


def _locks_and_units(sweep: Sweep, outcome: Any, alerted: list[str]) -> list[str]:
    """A lock that says the session could not tell comes with an alert naming the
    strategy; the engine's units are the broker's, but after a sale by hand, which the
    session never exits around (a mismatch locks entries and exits nothing,
    20-positional-live 7.3), where they may differ under such a lock alone."""
    name = sweep.strategy.__name__
    locked = {lock.reason for lock in outcome.locks if lock.strategy == name} & CANNOT_TELL
    engine = sum(round(p.units) for p in outcome.open_positions if p.strategy == name)
    broker = units_held(sweep.world.fake._venue, sweep.leg)
    told = [text for text in alerted if text.startswith(LOCK_ALERTS)]
    if locked and not any(name in text for text in told):
        return [f"entries locked ({sorted(locked)}) with no alert naming {name}"]
    excused = sweep.sold_by_hand or (RECONCILIATION in locked and _exit_unheard(sweep))
    if engine != broker and (not locked or not excused):
        return [f"the engine holds {engine} units, the broker {broker} ({sorted(locked)})"]
    if RECONCILIATION in locked and engine == broker and not sweep.sold_by_hand:
        # Nothing was done outside the session: a mismatch lock with the books agreeing
        # with the engine is a lock taken when everything could be told.
        return [f"entries locked as a mismatch while the engine and the broker hold {engine}"]
    if GTT_UNRESOLVED in locked and not sweep.sold_by_hand and not _unresolved(sweep):
        # Likewise a lock of a GTT whose fate is unknown while every GTT of the strategy is
        # one the session follows resting at the broker (the review of unit N5d, round 2).
        return [f"entries locked as {GTT_UNRESOLVED} while every GTT of {name} rests followed"]
    return []


def _exit_unheard(sweep: Sweep) -> bool:
    """Whether the next day's start continues an exit order of the strategy that worked at
    the crash with no final word in the journal (`EXIT_UNHEARD`): what it filled after the
    crash cannot be told on a later day, whose trade book holds no trade of it
    (20-positional-live 4.3), so a fall of the leg by it is a reconciliation mismatch
    (7.3): entries locked with an alert, nothing exited, and the engine's units differ
    from the broker's by the ruling."""
    if _day_of(sweep.world) == DAY1:
        return False
    name = sweep.strategy.__name__
    with journal_of(sweep.world) as journal:
        intents = [order.intent for order in journal.bound_orders(day=DAY1) if not order.terminal]
        intents += journal.unbound(day=DAY1)
    return any(
        intent.strategy == name and intent.purpose not in ENTRY_PURPOSES for intent in intents
    )


def _unresolved(sweep: Sweep) -> list[str]:
    """The GTTs of the strategy whose fate the session cannot tell at the end: one of the
    journal not ended that is bound to no trigger ID or does not rest (fired with its child
    not resolved, a modify or cancel under way), and one resting at the broker that the
    journal does not follow."""
    world, name = sweep.world, sweep.strategy.__name__
    fake = world.fake
    with journal_of(world) as journal:
        open_gtts = [gtt for gtt in journal.open_gtts() if gtt.strategy == name]
    resting = (GttState.PLACED, GttState.ACTIVE)
    unresolved = [
        f"g{gtt.gtt_id}" for gtt in open_gtts if gtt.trigger_id is None or gtt.state not in resting
    ]
    followed = {gtt.trigger_id for gtt in open_gtts}
    unresolved += [
        gtt.trigger_id
        for gtt in fake.gtts(fake.mode)
        if gtt.active and gtt.strategy == name and gtt.trigger_id not in followed
    ]
    return unresolved


def _followed(sweep: Sweep) -> list[str]:
    """Every order working and GTT resting at the broker of the strategy is followed by
    the session (the journal's open orders and GTTs) or named in its lines."""
    world, name = sweep.world, sweep.strategy.__name__
    fake = world.fake
    with journal_of(world) as journal:
        gtts = {g.trigger_id for g in journal.open_gtts()}
        orders = {o.order_id for o in journal.open_orders(day=_day_of(world))}
    named = "\n".join(world.lines)
    broken = []
    for gtt in fake.gtts(fake.mode):
        unfollowed = gtt.trigger_id not in gtts and gtt.trigger_id not in named
        if gtt.active and gtt.strategy == name and unfollowed:
            broken.append(f"GTT {gtt.trigger_id} rests at the broker unfollowed and unnamed")
    for order in fake.orders(fake.mode):
        working = order.status in ("open", "trigger pending")
        unfollowed = order.order_id not in orders and order.order_id not in named
        if working and order.strategy == name and unfollowed:
            broken.append(f"order {order.order_id} works at the broker unfollowed")
    return broken


def _day_of(world: Any) -> dt.date:
    return world.day


def alerted(caplog: Any, since: int = 0) -> list[str]:
    """The texts of the alerts in `caplog`'s records from its record `since` on (the alerts
    log each one they queue, "alert <kind>: " first): a lock is told by an ERROR or
    RECONCILE_MISMATCH one (`LOCK_ALERTS`), and no alert of a continuation, as no line of
    it, may call a stop confirmed that the broker does not hold (`crash_sweep_protect`)."""
    records = caplog.records[since:]
    return [r.getMessage() for r in records if r.getMessage().startswith("alert ")]


__all__ = [
    "CANNOT_TELL",
    "CNC",
    "CNC_ONLY",
    "JOURNAL_WRITES",
    "NRML",
    "SCENARIOS",
    "FALL_WHILE_DOWN",
    "FIRE_POINTS",
    "GAP_WHILE_DOWN",
    "VENUE_CALLS",
    "CrashPoints",
    "GttCalls",
    "Leg",
    "Scenario",
    "Sweep",
    "alerted",
    "build",
    "cancel_stop_gtts",
    "cancel_working",
    "check",
    "continue_cancelled_child_sold",
    "continue_closed_by_hand_next_day",
    "continue_closed_by_hand_same_day",
    "continue_fired_next_day",
    "continue_fired_same_day",
    "continue_gapped_next_day",
    "continue_next_day",
    "continue_next_day_sold_by_hand",
    "continue_same_day",
    "continue_sold_by_hand",
    "crashed_at",
    "fall_while_down",
    "fire_points",
    "run_first",
    "sell_by_hand",
    "strategy_of",
    "units_held",
]
