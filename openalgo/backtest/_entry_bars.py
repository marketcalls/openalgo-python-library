"""Whether an MIS run leaves its strategy any bar to enter on (the lead's ruling N5e-4).

An MIS entry is placed only when it is decided inside its session's entry window, from
`entry_from` up to before `entry_until` (the kernel's `EntryWindow`: the decision instant at
submission and the fill bar's open at the fill, SPEC-04 and SPEC-32), and a strategy decides
at the close of each of its bars. The bars of an interval open at the exchange's regular
open plus whole multiples of the interval, and a session's last bar closes at the session's
close (`Calendar.union_grid`). So an interval whose bars all close at or after
`entry_until` (6h on NFO: 15:15 and 15:30, with entries until 15:00; any daily bar, which
closes at the session close), or a window that holds no bar close (`entry_until="09:30"`
on hourly bars, whose first bar closes at 10:15), leaves no bar on which an entry can be
placed: the run makes no trades whatever its signals. When that holds in every session of
the run, the run says so once (`no_entry_bar` gives the line of `result.warnings`,
`announce_no_entry_bar` issues it as an `EntryWindowWarning`), naming the interval, the
window and why.

Only an MIS run has an entry window. An entry decided by a timer (`self.at`, `self.every`)
is not decided at a bar close and is not judged here.
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Iterable
from typing import Any

from ._calendar_convert import to_seconds
from ._intraday_assumptions import intraday_times
from ._layout import NANOS_PER_SECOND, parse_interval
from ._market import PACKAGE_DIR
from ._messages import spoken_list
from ._products import CNC, MIS, NRML
from ._run_plan import RunPlan
from ._series import ist_time
from ._settings import DERIVATIVE_EXCHANGES
from .data._sessions import day_start_ns
from .errors import EntryWindowWarning

#: How the line starts, which `announce_no_entry_bar` finds it by.
NO_ENTRY = "No MIS entry can be placed"
#: The grid of a daily or longer interval: each of its bars closes at a session's close.
DAILY = "D"


def _bar_closes(calendar: Any, exchange: str, interval: str, day: dt.date) -> list[int]:
    """The closes (UTC nanoseconds) of the strategy bars of the session on `day`."""
    grid = DAILY if parse_interval(interval)[0] != "intraday" else interval
    frame = calendar.union_grid(exchange, day, day, base=grid)
    return [int(close) for close in frame[f"close_{frame.attrs['exchanges'][0]}"]]


def _on(day: dt.date, clock: str, what: str) -> int:
    """The IST clock time `clock` ("HH:MM") on `day`, as UTC nanoseconds."""
    return int(day_start_ns(day)) + to_seconds(clock, what=what) * NANOS_PER_SECOND


def _window(calendar: Any, plan: RunPlan, day: dt.date) -> tuple[int, int] | None:
    """The MIS entry window of the session on `day` (UTC nanoseconds, `entry_from` up to
    before `entry_until`) as the kernel sets it: a time given to the run, on that day, else
    the session's open and the calendar's dated default. None without a default."""
    opens = calendar.session(plan.exchange, day)[0]
    start = opens if plan.entry_from is None else _on(day, plan.entry_from, "entry_from")
    if plan.entry_until is not None:
        return start, _on(day, plan.entry_until, "entry_until")
    defaults = calendar.intraday_times(plan.exchange, day)
    return None if defaults is None else (start, defaults.entry_until)


def _can_enter(calendar: Any, plan: RunPlan, day: dt.date) -> bool:
    """Whether a bar of the session on `day` closes inside its entry window."""
    window = _window(calendar, plan, day)
    if window is None:
        return True  # no window to judge: the kernel refuses the run for it
    start, until = window
    closes = _bar_closes(calendar, plan.exchange, plan.interval, day)
    return any(start <= close < until for close in closes)


def no_entry_bar(plan: RunPlan, calendar: Any) -> str | None:
    """The line of an MIS run of `plan` on `calendar` (a `Calendar`) in which no bar of the
    strategy's interval closes inside the entry window in any session, or None when the
    run is not MIS, has no session, or has a bar to enter on (module docstring). For
    example "No MIS entry can be placed: no 6h bar closes inside the MIS entry window,
    09:15 to 15:00 (entry_from to entry_until), in any session of the run. ..."."""
    if plan.product != MIS:
        return None
    days = list(calendar.sessions(plan.exchange, plan.start, plan.end)["date"])
    if not days or any(_can_enter(calendar, plan, day) for day in days):
        return None
    given = {"entry_from": plan.entry_from, "entry_until": plan.entry_until, "square_off": None}
    stated = intraday_times(calendar, plan.exchange, plan.start, plan.end, given)
    first = days[0]
    closes = _bar_closes(calendar, plan.exchange, plan.interval, first)
    clocks = [ist_time(close).strftime("%H:%M") for close in closes]
    overnight = NRML if plan.exchange in DERIVATIVE_EXCHANGES else CNC
    return (
        f"{NO_ENTRY}: no {plan.interval} bar closes inside the MIS entry window, "
        f"{stated['entry_from']} to {stated['entry_until']} (entry_from to entry_until), in "
        "any session of the run. The strategy decides at the close of each of its bars "
        f"({spoken_list(clocks)} IST on {first}), and an MIS entry is placed only when it is "
        "decided from entry_from up to before entry_until. Use a shorter interval, give "
        "entry_from and entry_until a window that holds a bar close, or trade "
        f'product="{overnight}".'
    )


def announce_no_entry_bar(run_warnings: Iterable[str], strategy: str | None = None) -> None:
    """Issue the line of a finished run (`no_entry_bar`) as one EntryWindowWarning
    attributed to the caller's line, or nothing when the run had a bar to enter on.
    `run_warnings` are the warnings the run was prepared with (`PreparedRun.warnings`,
    which `result.warnings` holds; reading `result.warnings` would compute the quick
    overfitting checks); `strategy`, when given, is the name the warning starts with (a
    strategy of a portfolio run)."""
    for line in run_warnings:
        if line.startswith(NO_ENTRY):
            told = line if strategy is None else f"{strategy}: {line}"
            warnings.warn(told, EntryWindowWarning, skip_file_prefixes=(PACKAGE_DIR,))


__all__ = ["NO_ENTRY", "announce_no_entry_bar", "no_entry_bar"]
