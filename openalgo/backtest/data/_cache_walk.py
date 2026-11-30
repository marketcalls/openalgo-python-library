"""The raw rows of an OpenAlgo source through the local cache (`load_bars`): the cached
rows of the requested dates, after fetching every session the cache is missing or has
not settled, and only those.

A settled session asked for again inside a range (`ranges_to_ask`) keeps its cached rows,
and so does a cached session the source now answers with no rows (said in the load's
warnings). A date the source answered with no rows is recorded (`_empty_answers`).
"""

import datetime as dt

import numpy as np

from .._calendar_convert import from_day, to_day
from .._layout import NANOS_PER_SECOND
from .._messages import counted
from ..errors import DataError, ServerError
from ._empty_answers import ranges_to_ask, record_empty_answers, runs_of
from ._finish import LoadMetadata, LoadRequest
from ._sessions import ist_days
from .cache import CachedRows, RawCache, SeriesKey, is_settled
from .fetching import DateRange, bucket_days
from .openalgo_provider import OpenAlgoProvider


def through_cache(
    request: LoadRequest,
    provider: OpenAlgoProvider,
    meta: LoadMetadata,
    store: RawCache,
    refresh: bool,
) -> np.ndarray:
    """The raw rows of the requested dates from the cache, after fetching every
    session that is missing from it or not settled (all of them with `refresh`). Only
    those sessions' rows are stored: a settled session asked for again inside a range
    (`ranges_to_ask`) keeps its cached rows. Raises what `_fetch` raises."""
    sessions, now_ns, source = request.sessions, request.now_ns, meta.source
    namespace = f"openalgo-{source}" + (f"-{meta.broker}" if source == "api" else "")
    key = SeriesKey(namespace, request.exchange, request.symbol, request.base)
    cached = store.read(key, request.start, request.end)
    meta.cache, meta.cache_dir = "hit", str(store.root)
    meta.warnings.extend(cached.notes)
    today = from_day(int(ist_days(now_ns)))
    wanted = [
        day
        for day in sessions.days(request.start, min(request.end, today))
        if sessions.session(day)[0] < now_ns  # a session that has not opened has no bars
    ]
    unsettled = [
        day
        for day in wanted
        if refresh
        or not is_settled(day, cached.fetched_at.get(day), sessions.session(day)[1], source)
    ]
    runs = runs_of(unsettled, wanted)
    ranges = ranges_to_ask(runs, provider.window_days(source, request.base))
    if not ranges:
        return cached.records
    meta.cache = "refresh" if refresh else ("top-up" if len(cached.records) else "miss")
    cached_days = set(bucket_days(cached.records).tolist())
    held = from_day(min(cached_days)) if cached_days else None
    records = _fetch(request, provider, meta, cached, ranges, held)
    served = set(bucket_days(records).tolist())
    kept = [day for day in unsettled if to_day(day) in cached_days and to_day(day) not in served]
    if kept:
        meta.warnings.append(
            "the source returned no rows for "
            f"{counted(len(kept), 'session that is', 'sessions that are')} in the cache "
            f"({kept[0]} to {kept[-1]}); the cached rows were kept"
        )
    empty = record_empty_answers(request, meta, unsettled, wanted, served | cached_days)
    fetched_at_s = now_ns // NANOS_PER_SECOND
    store.write(
        key, records, runs, fetched_at_s, source=source, broker=meta.broker, empty_days=empty
    )
    return store.read(key, request.start, request.end).records


def _fetch(
    request: LoadRequest,
    provider: OpenAlgoProvider,
    meta: LoadMetadata,
    cached: CachedRows,
    ranges: list[DateRange],
    oldest_held: dt.date | None,
) -> np.ndarray:
    """The raw rows of `ranges` from the load's source, its report in `meta.fetch`. A
    broker's walk is told `oldest_held`, the oldest IST date the cache holds rows for (None
    when it holds none), so an empty window as new is a gap, not the start of the history
    (`HistoryFetcher.collect`). Raises the fetch's DataError, or ServerError, with the
    cache's notes first when it had files to fetch again (`cached.notes`)."""
    try:
        records, meta.fetch = provider.collect(
            request.series, ranges, meta.source, request.sessions, request.now_ns, oldest_held
        )
    except DataError as exc:
        if not cached.notes:
            raise
        message = f"{' '.join(cached.notes)}. Fetching them again failed: {exc}"
        if isinstance(exc, ServerError):
            # A server that cannot answer stays a ServerError, so a caller can tell it apart.
            raise ServerError(message, rate_limited=exc.rate_limited) from exc
        raise DataError(message) from exc
    return records


__all__ = ["through_cache"]
