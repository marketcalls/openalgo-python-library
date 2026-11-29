"""The sessions a source answered with no rows: which the cache records as fetched, which
a load names as missing, and how a load asks for them again.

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

Three kinds of empty answer are neither recorded nor named, so they are asked for again:

- Any answer from Historify ("db"). It is filled by downloads, so a day it lacks now
  may be there after the next download.
- A session before the oldest session with rows (cached or fetched now). That is
  where the source's history starts; asking again costs one request per load and keeps
  the short-history warning saying why.
- A session that has not settled: its close plus the cache's settle margin
  (`cache.SETTLE_MARGIN_NANOS`) is after the load time. Its bars may simply not be
  served yet (today's during market hours, or a daily candle a broker serves after the
  close), so they are not missing (review round 1 of unit N5e, finding 4).

Asked for again on every load, the scattered no-trade days of an illiquid instrument (a
far out-of-the-money option, say) would cost one request each, every load. So a load
asks for its unsettled sessions as one range from the first to the last of them when
that takes fewer requests than their runs (`ranges_to_ask`, finding 2): at most the
source's windows of their span. Two rules keep that range from changing what a load
returns (review round 2 of unit N5e, findings 1 and 2):

- The settled sessions between the runs are asked for again, but only the runs' rows are
  stored, so a settled session keeps its cached rows even where the broker has revised
  its candles since (after a split, say).
- An empty window inside the range is not taken for the start of the broker's history
  when the cache holds rows as old (`HistoryFetcher.collect`), so the older sessions of
  the range are still asked for.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._calendar_convert import to_day
from .._messages import counted, spoken_list
from .cache import SETTLE_MARGIN_NANOS, DateRange
from .fetching import plan_chunks

if TYPE_CHECKING:
    from ._finish import LoadMetadata, LoadRequest
    from ._sessions import Sessions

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
    calendar: Sessions,
    now_ns: int,
) -> EmptySessions:
    """The `sessions` that were answered with no rows (module docstring).

    source: "api" (a broker) or "db" (Historify). answered: the (first, last) IST dates,
    as ISO strings, of the windows the source answered (`FetchReport.answered`).
    sessions: the IST session dates the load fetched. days_with_rows: day numbers (days
    since 1970-01-01) of every date that has rows, in the cache or in this fetch.
    calendar: the load's sessions, which say when a session closes and whether a holiday
    list covers its date. now_ns: the load time, UTC nanoseconds.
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
        and _settled(calendar, day, now_ns)
    ]
    found = EmptySessions([], [])
    for day in empty:
        (found.missing if calendar.has_holiday_list(day) else found.recorded).append(day)
    return found


def _settled(calendar: Sessions, day: dt.date, now_ns: int) -> bool:
    """Whether the session on `day` had settled at `now_ns` (module docstring)."""
    bounds = calendar.session(day)
    return bounds is not None and bounds[1] + SETTLE_MARGIN_NANOS <= now_ns


def record_empty_answers(
    request: LoadRequest,
    meta: LoadMetadata,
    unsettled: Sequence[dt.date],
    wanted: list[dt.date],
    days_with_rows: set[int],
) -> list[dt.date]:
    """The sessions of `unsettled` (the ones the load fetched) that the source answered
    with no rows and the cache records as fetched (`empty_sessions`). The line naming the
    trading days among them that it does not record (`missing_days_warning`) is added to
    `meta.warnings`. `wanted` are the load's session dates in order; `days_with_rows` as
    for `empty_sessions`."""
    answered = meta.fetch.answered if meta.fetch else []
    empty = empty_sessions(
        meta.source, answered, unsettled, days_with_rows, request.sessions, request.now_ns
    )
    line = missing_days_warning(request.tag, empty.missing, wanted)
    if line is not None:
        meta.warnings.append(line)
    return empty.recorded


def ranges_to_ask(runs: Sequence[DateRange], window_days: int) -> list[DateRange]:
    """The inclusive IST date ranges a load asks its source for, given the runs of its
    unsettled sessions `runs` (oldest first) and the longest range one request asks for,
    `window_days`: the runs, or the one range from the first run's first day to the last
    run's last day when that takes fewer requests (module docstring). The sessions
    between the runs are then fetched again, and the load stores the rows of the runs
    alone (`RawCache.write` ignores rows outside the ranges it is given), so those
    sessions keep their cached rows."""
    span = [(runs[0][0], runs[-1][1])] if runs else []
    return span if _requests(span, window_days) < _requests(runs, window_days) else list(runs)


def _requests(ranges: Sequence[DateRange], window_days: int) -> int:
    """The requests that ask for `ranges` (`fetching.plan_chunks`)."""
    return sum(len(plan_chunks(first, last, window_days)) for first, last in ranges)


def runs_of(days: Sequence[dt.date], among: Sequence[dt.date]) -> list[DateRange]:
    """`days` (in date order, each among `among`, the load's session dates in order) as
    the inclusive (first, last) ranges of days that follow each other in `among`."""
    position = {day: index for index, day in enumerate(among)}
    runs: list[DateRange] = []
    for day in days:
        if runs and position[day] == position[runs[-1][1]] + 1:
            runs[-1] = (runs[-1][0], day)
        else:
            runs.append((day, day))
    return runs


def _runs(days: list[dt.date], sessions: list[dt.date]) -> list[str]:
    """`days` as runs of sessions that follow each other in `sessions`: "2024-01-10",
    "2024-01-12 to 2024-01-15"."""
    return [
        f"{first}" if first == last else f"{first} to {last}"
        for first, last in runs_of(days, sessions)
    ]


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


__all__ = [
    "RUNS_NAMED",
    "EmptySessions",
    "empty_sessions",
    "missing_days_warning",
    "ranges_to_ask",
    "record_empty_answers",
    "runs_of",
]
