"""`load_bars`: the one entry point the run functions use to get bars.

A load checks its arguments, obtains the rows of the base interval from own data, a
registered provider or an OpenAlgo server, then ends with the steps every load shares
(`_finish`). Its parts, one job each: which provider it reads from (`_source_choice`),
the rows that source gives (`_source_rows`) and, for a server source, the local cache of
raw rows and the fetch of the sessions it lacks or has not settled (`_cache_walk`).

W, M, Q and Y bars of a server source are always built from daily bars; the server's
own aggregation of those periods is never used, because it aggregates whatever days
a request happens to cover.
"""

import os
from collections.abc import Iterable, Mapping

from .._calendar_convert import DateLike
from .._layout import parse_interval
from .._protocols import SessionCalendar
from ..errors import ConfigError
from ._finish import PERIOD_UNITS, BarsResult, LoadMetadata, LoadRequest, finish
from ._sessions import NowLike, Sessions, resolve_now, to_date
from ._source_choice import OWN_DATA_DEFAULTS, choose_provider, own_reader
from ._source_rows import provider_rows, server_rows
from .corporate_actions import CorporateAction, declared
from .openalgo_provider import OpenAlgoProvider
from .providers import DataProvider
from .splits import require_share


def load_bars(
    symbol: str,
    exchange: str,
    interval: str,
    start: DateLike,
    end: DateLike,
    *,
    source: str | DataProvider | None = "auto",
    client: object = None,
    data: object = None,
    calendar: SessionCalendar | None = None,
    cache: bool = True,
    cache_dir: str | os.PathLike | None = None,
    refresh: bool = False,
    now: NowLike = None,
    base: str | None = None,
    strict: bool = True,
    tz: str | None = None,
    columns: Mapping[str, object] | list[str] | None = None,
    label: str = "open",
    unit: str | None = None,
    timestamp_format: str | None = None,
    broker: str | None = None,
    provider_options: Mapping[str, object] | None = None,
    corporate_actions: Iterable[CorporateAction] | None = None,
) -> BarsResult:
    """Load bars for one instrument in the canonical layout.

    symbol, exchange, interval: OpenAlgo strings ("SBIN", "NSE", "5m" or "D").
    start, end: inclusive IST dates (ISO strings, dates or datetimes). A bar is
        returned when it opens on or after `start` and closes on or before `end`.
    source: "auto" (Historify if it covers the whole range, else the broker; never
        both), "db", "api", the name of a registered provider, or a provider object.
    client: an `openalgo.api` instance; needed for "auto", "db" and "api".
    data: own data instead of a server: a pandas or polars DataFrame, a dict of
        columns, NumPy arrays, a file path (CSV; Parquet and Feather with pyarrow)
        or a provider object. `tz`, `columns`, `label`, `unit` and
        `timestamp_format` describe it (see `Frame`). Naive timestamps need `tz`.
    calendar: a SessionCalendar. None uses the package default calendar.
    cache, cache_dir, refresh: the raw rows of an OpenAlgo source are kept in the
        local cache (see `cache`). Later calls read it and fetch only the sessions
        that are missing or not settled. `refresh=True` fetches the range again.
    now: the current time, injectable for tests (see `resolve_now`). Bars that have
        not closed by then are dropped (the partial candle of today).
    base: the interval to obtain and resample from. The default is `interval`,
        except that W, M, Q and Y bars of a server source are built from "D".
    strict: stop when a quality check of error severity fails. With strict=False
        the bars are returned and `meta.quality` carries the errors.
    broker: broker name for the chunk window table. None asks the server.
    provider_options: keyword arguments for the provider (for OpenAlgo: pacing,
        chunk_days, max_retries, backoff_base, backoff_max, intraday_shift_seconds,
        regular_session_only, sleep, clock).
    corporate_actions: the splits, bonuses and checked dates declared for a share on
        NSE or BSE (a list of `CorporateAction`). A gap that looks like an unadjusted
        split or bonus is an error unless declared (see `splits`).

    Returns a `BarsResult` with `.bars` (the DataFrame) and `.meta` (`LoadMetadata`).

    Raises ConfigError for arguments that do not fit together (corporate actions that
    are not CorporateAction objects, conflict, or are given for an index or a
    derivative contract among them), NoDataError when the
    source has nothing for the range, TimestampError when bars do not fit the
    session calendar, CalendarError for a calendar that cannot answer,
    DataQualityError (with strict) for failed quality checks, ServerError (a
    DataError) for a request the OpenAlgo server could not answer, and DataError for a
    cache that cannot be repaired.
    """
    start, end = to_date(start, "start"), to_date(end, "end")
    if start > end:
        raise ConfigError(f"start {start} is after end {end}")
    actions = declared(corporate_actions)
    require_share(exchange, actions)
    own = dict(zip(OWN_DATA_DEFAULTS, (tz, columns, label, unit, timestamp_format), strict=True))
    options = dict(provider_options or {})
    now_ns = resolve_now(now)
    try:
        provider = choose_provider(
            source or "auto", client, data, own, options, broker, calendar, now_ns
        )
    except TypeError as exc:
        raise ConfigError(
            f"provider_options {sorted(options)} do not fit the provider: {exc}"
        ) from exc
    server = isinstance(provider, OpenAlgoProvider)
    kind = parse_interval(interval)[0]
    if base is not None:
        parse_interval(base)
    request = LoadRequest(
        symbol=symbol,
        exchange=exchange,
        interval=interval,
        base=base or ("D" if server and kind in PERIOD_UNITS else interval),
        start=start,
        end=end,
        now_ns=now_ns,
        sessions=Sessions(calendar, exchange, start, end),
        corporate_actions=actions,
    )
    if server:
        stamped, meta = server_rows(request, provider, cache, cache_dir, refresh)
    else:
        stamped, meta = provider_rows(request, provider)
    return finish(request, stamped, meta, strict)


__all__ = ["BarsResult", "LoadMetadata", "load_bars", "own_reader"]
