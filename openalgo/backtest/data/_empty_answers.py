"""The sessions a source answered with no rows: which the cache records as fetched, and
which a load names as missing.

A session the calendar has but the source does not (a holiday the calendar does not
know, such as 2018-12-25 in years before its holiday lists begin) would otherwise be
unsettled for ever and asked for again on every load, as a range of its own. Recording
it as fetched with no rows settles it like any other session (`cache.is_settled`).

A broker's empty answer is recorded only for a session in a year the calendar has no
holiday list for ("template" coverage), where it may be such a holiday. A session in a
year with a holiday list is a trading day: the exchange traded, so the bars are missing,
not the session (the lead's ruling N5e-2). It is not recorded, so the next load asks for
it again, and the load names it (`missing_days_warning`); recording it would keep the gap
in every later run.

Two kinds of empty answer are neither recorded nor named, so they are asked for again:

- Any answer from Historify ("db"). It is filled by downloads, so a day it lacks now
  may be there after the next download.
- A session before the oldest session with rows (cached or fetched now). That is
  where the source's history starts; asking again costs one request per load and keeps
  the short-history warning saying why.
"""

import datetime as dt
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from .._calendar_convert import to_day
from .._messages import counted, spoken_list

#: The runs of days a warning names before it counts the rest (a few years of an
#: illiquid contract can leave hundreds of separate days without bars).
RUNS_NAMED = 10


@dataclass(frozen=True)
class EmptySessions:
    """The sessions a broker answered with no rows, in date order: `recorded`, in years
    without a holiday list, recorded as fetched; `missing`, trading days by the calendar's
    holiday list, not recorded and named by the load."""

    recorded: list[dt.date]
    missing: list[dt.date]


def empty_sessions(
    source: str,
    answered: Sequence[tuple[str, str]],
    sessions: Iterable[dt.date],
    days_with_rows: set[int],
    has_holiday_list: Callable[[dt.date], bool],
) -> EmptySessions:
    """The `sessions` that were answered with no rows (module docstring).

    source: "api" (a broker) or "db" (Historify). answered: the (first, last) IST dates,
    as ISO strings, of the windows the source answered (`FetchReport.answered`).
    sessions: the IST session dates the load fetched. days_with_rows: day numbers (days
    since 1970-01-01) of every date that has rows, in the cache or in this fetch.
    has_holiday_list: whether the calendar's holiday list covers a date
    (`_sessions.Sessions.has_holiday_list`).
    """
    if source != "api" or not days_with_rows:
        return EmptySessions([], [])
    oldest_with_rows = min(days_with_rows)
    windows = [
        (dt.date.fromisoformat(first), dt.date.fromisoformat(last)) for first, last in answered
    ]
    empty = [
        day
        for day in sessions
        if oldest_with_rows < to_day(day)
        and to_day(day) not in days_with_rows
        and any(first <= day <= last for first, last in windows)
    ]
    found = EmptySessions([], [])
    for day in empty:
        (found.missing if has_holiday_list(day) else found.recorded).append(day)
    return found


def _runs(days: list[dt.date], sessions: list[dt.date]) -> list[str]:
    """`days` as runs of sessions that follow each other in `sessions`: "2024-01-10",
    "2024-01-12 to 2024-01-15"."""
    position = {day: index for index, day in enumerate(sessions)}
    runs: list[list[dt.date]] = []
    for day in days:
        if runs and position[day] == position[runs[-1][-1]] + 1:
            runs[-1].append(day)
        else:
            runs.append([day])
    return [f"{run[0]}" if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs]


def missing_days_warning(tag: str, missing: list[dt.date], sessions: list[dt.date]) -> str | None:
    """The load's line for the trading days a broker answered with no bars, or None when
    there are none: "NSE:SBIN 5m: the broker returned no bars for 1 trading day,
    2024-01-10; it is not recorded in the cache and is asked for again on the next load".
    `tag` names the series (`LoadRequest.tag`); `sessions` are the load's session dates,
    in order, which `missing` is among."""
    if not missing:
        return None
    runs = _runs(missing, sessions)
    named = runs[:RUNS_NAMED]
    if len(runs) > RUNS_NAMED:
        named.append(f"{counted(len(runs) - RUNS_NAMED, 'more run')} of days")
    pronoun, verb = ("it", "is") if len(missing) == 1 else ("they", "are")
    return (
        f"{tag}: the broker returned no bars for {counted(len(missing), 'trading day')}, "
        f"{spoken_list(named)}; {pronoun} {verb} not recorded in the cache and {verb} asked "
        "for again on the next load"
    )


__all__ = ["RUNS_NAMED", "EmptySessions", "empty_sessions", "missing_days_warning"]
