"""Whether an MIS run leaves its strategy any bar to enter on and hold a position from
(the lead's ruling N5e-4; review round 1 of unit N5e, findings 1, 5 and 6).

An MIS entry is placed only when it is decided inside its session's entry window, from
`entry_from` up to before `entry_until` (the kernel's `EntryWindow`: the decision instant at
submission and the fill bar's open at the fill, SPEC-04 and SPEC-32), and a strategy decides
at the close of each of its bars. The bars of an interval open at the exchange's regular
open plus whole multiples of the interval, and a session's last bar closes at the session's
close (`Calendar.union_grid`). So an interval whose bars all close at or after
`entry_until` (6h on NFO: 15:15 and 15:30, with entries until 15:00; any daily bar, which
closes at the session close), or a window that holds no bar close (`entry_until="09:30"`
on hourly bars, whose first bar closes at 10:15), leaves no bar on which an entry can be
placed: the run makes no trades whatever its signals (`NO_ENTRY`).

An MIS position is squared off at `square_off`, and an entry decided at a bar close inside
the session fills at that instant, the next bar's open; one that fills at or after
`square_off` is squared off as it fills. So a `square_off` at or before every bar close
inside the window leaves no bar from which a position can be held: each trade is a round
trip of no length that pays its charges (`NO_HOLD`). A close that ends its session fills at
the next session's open, before that session's square-off, so it is never judged so.

Under `delay_entries` (review round 2 of unit N5e, finding 3) an entry decided at a bar close
waits for that many more bar closes (the kernel's `engine::delay`): it fills at the close
it waits for, which the kernel judges again against the window (the fill bar's open) and
refuses when it is the session's close or later (`delay_past_close`). So the square-off is
judged at that close. A run whose every entry is refused so is not judged: the run's
count of the orders it did not place, by reason, already says so.

When either holds in every session of the run, the run says so once (`no_entry_bar` gives
the line, `announce_no_entry_bar` issues it as an `EntryWindowWarning`), naming the
interval, the window and why. A timer (`self.at`, `self.every`) decides at its own time,
not at a bar close, so the line is kept only by a run whose strategy registered none
(`entry_bar_warnings`, once `init` has run). Only an MIS run has an entry window.

The line advises only the ways out that work for the run's interval and times (the lead's
ruling N5f-3): a shorter interval when one-minute bars, the shortest of OpenAlgo's history,
would leave a bar to enter on and hold from (`SHORTEST`) in a regular session, when the run
has any (review round 1 of unit N5f, finding 2); another entry window when some bar of the
interval closes before the square-off in a session (a daily bar or a 6h NFO bar never
does); and the overnight product always. It states the window in a bounded form, whatever
the run's length: over the regular sessions, a time that changes on a dated row by its
periods, and the special sessions counted, not listed (`_stated`).

The check reads the whole run's grid at once, after the first session alone, which settles
almost every run that can enter; so a run that cannot (any daily MIS run) pays for one
grid of the run, not one per session.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._calendar_convert import to_day, to_seconds
from ._calendar_types import REGULAR_SESSION
from ._intraday_assumptions import TIMES, intraday_times
from ._layout import NANOS_PER_SECOND, parse_interval
from ._market import PACKAGE_DIR
from ._messages import counted, spoken_list
from ._products import CNC, MIS, NRML
from ._run_plan import RunPlan
from ._series import ist_time
from ._settings import DERIVATIVE_EXCHANGES
from .data._sessions import day_start_ns
from .errors import EntryWindowWarning

#: How the line of a run that can place no MIS entry starts.
NO_ENTRY = "No MIS entry can be placed"
#: How the line of a run whose every MIS entry is squared off as it fills starts.
NO_HOLD = "No MIS position can be held"
#: The grid of a daily interval: each of its bars closes at a session's close.
DAILY = "D"
#: A session's bar closes are named in full up to this many: an hourly NSE or NFO session
#: has 7 bars, so every close of an hourly or longer interval is named.
CLOSES_NAMED = 8
#: A longer session is named by this many first closes, "...", its last and its count.
FIRST_CLOSES = 3
#: The interval a shorter one is judged on: one minute, the shortest bar of OpenAlgo's
#: history.
SHORTEST = "1m"
#: The times a `NO_ENTRY` line states; a `NO_HOLD` line states the square-off too.
WINDOW_TIMES = ("entry_from", "entry_until")


@dataclass(frozen=True)
class _Grid:
    """The strategy bars of the sessions from `first_day` on, in time order: each bar's
    close and the entry window of its session (UTC nanoseconds: `entry_from`,
    `entry_until`, `square_off`), whether the bar ends its session, its session's number
    among them (0 for `first_day`) and whether that session is a regular one."""

    first_day: dt.date
    closes: np.ndarray
    entry_from: np.ndarray
    entry_until: np.ndarray
    square_off: np.ndarray
    ends_session: np.ndarray
    session: np.ndarray
    regular: np.ndarray

    def first_session(self) -> _Grid:
        """The bars of the first session alone."""
        first = self.session == 0
        columns = ("closes", "entry_from", "entry_until", "square_off", "ends_session", "regular")
        kept = {name: getattr(self, name)[first] for name in (*columns, "session")}
        return dataclasses.replace(self, **kept)

    def can_enter(self) -> np.ndarray:
        """Per bar: an entry decided at its close passes the window's check at submission
        (and is placed, when it is not held)."""
        return (self.entry_from <= self.closes) & (self.closes < self.entry_until)

    def fills(self, delay: int) -> tuple[np.ndarray, np.ndarray]:
        """Per bar, for an entry decided at its close and held for `delay` bars (module
        docstring): (it is placed, it is placed and fills before the square-off)."""
        if not delay:
            placed = self.can_enter()
            return placed, placed & ((self.closes < self.square_off) | self.ends_session)
        # The bar whose close an entry waits for, and whether the run has it.
        waited = np.arange(len(self.closes)) + delay
        in_run = waited < len(self.closes)
        waited = np.where(in_run, waited, 0)
        fill_at = self.closes[waited]
        placed = (
            self.can_enter()
            & in_run
            & (self.session[waited] == self.session)
            & ~self.ends_session[waited]
            & (self.entry_from[waited] <= fill_at)
            & (fill_at < self.entry_until[waited])
        )
        return placed, placed & (fill_at < self.square_off[waited])


def _clock_ns(clock: str, what: str) -> int:
    """An IST clock time "HH:MM" as nanoseconds after IST midnight."""
    return to_seconds(clock, what=what) * NANOS_PER_SECOND


def _session_times(
    calendar: Any, plan: RunPlan, sessions: pd.DataFrame, midnights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(entry_from, entry_until, square_off) of each of `sessions` (`Calendar.sessions`,
    whose IST midnights are `midnights`) as the kernel sets them: a time given to the run,
    on that day, else the session's open and the calendar's dated defaults. None when a
    session has no default (the kernel refuses that run)."""
    given = {
        name: None if clock is None else midnights + _clock_ns(clock, name)
        for name, clock in (
            ("entry_from", plan.entry_from),
            ("entry_until", plan.entry_until),
            ("square_off", plan.square_off),
        )
    }
    until, square_off = given["entry_until"], given["square_off"]
    if until is None or square_off is None:
        defaults = [calendar.intraday_times(plan.exchange, day) for day in sessions["date"]]
        if any(default is None for default in defaults):
            return None
        if until is None:
            until = np.array([default.entry_until for default in defaults], dtype=np.int64)
        if square_off is None:
            square_off = np.array([default.square_off for default in defaults], dtype=np.int64)
    opens = sessions["open"].to_numpy(np.int64)
    starts = opens if given["entry_from"] is None else given["entry_from"]
    return starts, until, square_off


def _grid_of(calendar: Any, plan: RunPlan, first: dt.date, last: dt.date) -> _Grid | None:
    """The strategy bars of the sessions from `first` to `last` with their windows; None
    without a session or without a window to judge."""
    sessions = calendar.sessions(plan.exchange, first, last)
    if sessions.empty:
        return None
    day_numbers = np.array([to_day(day) for day in sessions["date"]], dtype=np.int64)
    times = _session_times(calendar, plan, sessions, day_start_ns(day_numbers))
    if times is None:
        return None
    base = DAILY if parse_interval(plan.interval)[0] != "intraday" else plan.interval
    frame = calendar.union_grid(plan.exchange, first, last, base=base)
    closes = frame[f"close_{frame.attrs['exchanges'][0]}"].to_numpy(np.int64)
    bar_days = frame["date"].to_numpy("datetime64[D]").astype(np.int64)
    of_bar = np.searchsorted(day_numbers, bar_days)
    ends = closes == sessions["close"].to_numpy(np.int64)[of_bar]
    entry_from, entry_until, square_off = (column[of_bar] for column in times)
    regular = (sessions["kind"] == REGULAR_SESSION).to_numpy()[of_bar]
    first_day = sessions["date"].iloc[0]
    return _Grid(first_day, closes, entry_from, entry_until, square_off, ends, of_bar, regular)


def _judged(calendar: Any, plan: RunPlan) -> tuple[str, _Grid] | None:
    """(`NO_ENTRY` or `NO_HOLD`, the bars of the whole run) for an MIS run of `plan`
    that leaves no bar to enter on and hold from in any session, else None. The first
    session alone settles almost every run that can (module docstring)."""
    if plan.product != MIS:
        return None
    delay = plan.delay_entries
    opening = _grid_of(calendar, plan, plan.start, plan.start)
    if opening is not None and opening.fills(delay)[1].any():
        return None
    whole = _grid_of(calendar, plan, plan.start, plan.end)
    if whole is None:
        return None
    placed, held = whole.fills(delay)
    if held.any():
        return None
    if placed.any():
        return NO_HOLD, whole
    # Bars close inside the window but the delay refuses every fill (module docstring).
    return None if whole.can_enter().any() else (NO_ENTRY, whole)


def _shorter_holds(calendar: Any, plan: RunPlan) -> bool:
    """Whether a shorter interval is a way out of the run of `plan`: its interval is longer
    than `SHORTEST`, and on `SHORTEST` bars some entry would be placed and held past its
    fill, with the run's times and delay, in a regular session when the run has any (one
    that would trade only in a Muhurat or a weekend session is no way out)."""
    kind, seconds = parse_interval(plan.interval)
    if kind == "intraday" and seconds <= parse_interval(SHORTEST)[1]:
        return False
    shorter = dataclasses.replace(plan, interval=SHORTEST)
    # The first session settles almost every run.
    opening = _grid_of(calendar, shorter, plan.start, plan.start)
    if opening is not None and (opening.fills(plan.delay_entries)[1] & opening.regular).any():
        return True
    whole = _grid_of(calendar, shorter, plan.start, plan.end)
    if whole is None:
        return False
    held = whole.fills(plan.delay_entries)[1]
    if whole.regular.any():
        held &= whole.regular
    return bool(held.any())


def _choices(ways: list[str]) -> str:
    """The ways out as the line's last sentence: "Use a shorter interval, give ..., or
    trade product="CNC".", "Use a shorter interval or trade ...", or one alone."""
    *others, last = ways
    # Three or more take a comma before the "or", as the lines always have.
    joined = ", ".join(others) + "," if len(others) > 1 else ", ".join(others)
    text = f"{joined} or {last}" if others else last
    return f"{text[0].upper()}{text[1:]}."


def _stated(plan: RunPlan, calendar: Any, names: tuple[str, ...]) -> tuple[dict[str, Any], str]:
    """(the run's intraday times as the line states them, what it adds after the window)
    in a bounded form for a run of any length (module docstring): over the regular sessions,
    with " in regular sessions and its own times in N special sessions", when the run has
    regular and special sessions and one of the times `names` the line states is not given
    (a given time is the same clock time in every session); over every session, with
    nothing added, otherwise."""
    given = {name: getattr(plan, name) for name in TIMES}
    sessions = calendar.sessions(plan.exchange, plan.start, plan.end)
    specials = int((sessions["kind"] != REGULAR_SESSION).sum())
    followed = any(given[name] is None for name in names)
    if not followed or specials in (0, len(sessions)):
        return intraday_times(calendar, plan.exchange, plan.start, plan.end, given), ""
    stated = intraday_times(calendar, plan.exchange, plan.start, plan.end, given, regular_only=True)
    return (
        stated,
        f" in regular sessions and its own times in {counted(specials, 'special session')}",
    )


def _closes_named(grid: _Grid) -> str:
    """The bar closes of the first session as the line names them: "10:15, 11:15 and
    15:30 IST on 2024-09-02", or with more than `CLOSES_NAMED` bars "09:16, 09:17, 09:18,
    ... and 15:30 IST on 2024-09-02, 375 bars"."""
    clocks = [ist_time(int(close)).strftime("%H:%M") for close in grid.closes]
    day = grid.first_day
    if len(clocks) <= CLOSES_NAMED:
        return f"{spoken_list(clocks)} IST on {day}"
    named = ", ".join(clocks[:FIRST_CLOSES])
    return f"{named}, ... and {clocks[-1]} IST on {day}, {len(clocks)} bars"


def no_entry_bar(plan: RunPlan, calendar: Any) -> str | None:
    """The line of an MIS run of `plan` on `calendar` (a `Calendar`) in which no bar of the
    strategy's interval closes inside the entry window in any session (`NO_ENTRY`), or every
    one that does is at or after the square-off (`NO_HOLD`; under `delay_entries`, every
    entry placed fills at or after it); None when the run is not MIS, has no session, has a
    bar to enter on and hold from, or refuses every entry for its delay (module docstring).
    For example "No MIS entry can be placed: no 6h bar closes inside the MIS entry window,
    09:15 to 15:00 (entry_from to entry_until), in any session of the run. ...". Timers are
    not judged here (`entry_bar_warnings`)."""
    judged = _judged(calendar, plan)
    if judged is None:
        return None
    kind, whole = judged
    stated, specials = _stated(plan, calendar, WINDOW_TIMES if kind == NO_ENTRY else TIMES)
    window = (
        f"{stated['entry_from']} to {stated['entry_until']} (entry_from to entry_until){specials}"
    )
    closes = _closes_named(whole.first_session())
    overnight = f'trade product="{NRML if plan.exchange in DERIVATIVE_EXCHANGES else CNC}"'
    shorter = ["use a shorter interval"] if _shorter_holds(calendar, plan) else []
    if kind == NO_ENTRY:
        # Another window works only around a bar that closes before the square-off.
        window_way = "give entry_from and entry_until a window that holds a bar close"
        other_window = [window_way] if (whole.closes < whole.square_off).any() else []
        return (
            f"{NO_ENTRY}: no {plan.interval} bar closes inside the MIS entry window, {window}, "
            "in any session of the run. The strategy decides at the close of each of its bars "
            f"({closes}), and an MIS entry is placed only when it is decided from entry_from "
            f"up to before entry_until. {_choices([*shorter, *other_window, overnight])}"
        )
    if plan.delay_entries:
        ways = ["give square_off a later time", "lower delay_entries", *shorter, overnight]
        return _delayed_no_hold(plan, window, stated["square_off"], closes, _choices(ways))
    ways = ["give square_off a time after a bar close inside the window", *shorter, overnight]
    return (
        f"{NO_HOLD}: every {plan.interval} bar close inside the MIS entry window, {window}, is "
        f"at or after square_off {stated['square_off']}, in every session of the run. The "
        f"strategy decides at the close of each of its bars ({closes}), and an entry decided "
        "at a bar close fills at that instant, so each MIS entry is squared off as it fills: "
        f"every trade is a round trip of no length that pays its charges. {_choices(ways)}"
    )


def _delayed_no_hold(plan: RunPlan, window: str, square_off: str, closes: str, ways: str) -> str:
    """The `NO_HOLD` line of a run whose entries are held for `delay_entries` bars (module
    docstring); `window` and `closes` as `no_entry_bar` words them, `ways` its advice."""
    waits = counted(plan.delay_entries, "more bar has", "more bars have")
    return (
        f"{NO_HOLD}: with delay_entries={plan.delay_entries}, every MIS entry decided at a "
        f"{plan.interval} bar close inside the MIS entry window, {window}, fills at or after "
        f"square_off {square_off} or is not placed, in every session of the run. The strategy "
        f"decides at the close of each of its bars ({closes}), and delay_entries holds each "
        f"entry until {waits} closed, so each MIS entry is squared off as it fills: every "
        f"trade is a round trip of no length that pays its charges. {ways}"
    )


def entry_bar_warnings(line: str | None, timers: Any) -> tuple[str, ...]:
    """The line of `no_entry_bar` as a finished run keeps it among its warnings: kept by a
    run whose strategy registered no timer (`timers`, the run's `_timers.Timers`), which
    can decide only at its bar closes (module docstring); none otherwise."""
    return () if line is None or len(timers) else (line,)


def announce_no_entry_bar(result: Any, strategy: str | None = None) -> None:
    """Issue the line a finished run kept (`entry_bar_warnings`) as one
    EntryWindowWarning attributed to the caller's line, or nothing when it kept none.
    `result` is the run's `Result` (its own warnings are read: `result.warnings` would
    compute the quick overfitting checks); `strategy`, when given, is the name the warning
    starts with (a strategy of a portfolio run)."""
    for line in result._warnings:
        if line.startswith((NO_ENTRY, NO_HOLD)):
            told = line if strategy is None else f"{strategy}: {line}"
            warnings.warn(told, EntryWindowWarning, skip_file_prefixes=(PACKAGE_DIR,))


__all__ = ["NO_ENTRY", "NO_HOLD", "announce_no_entry_bar", "entry_bar_warnings", "no_entry_bar"]
