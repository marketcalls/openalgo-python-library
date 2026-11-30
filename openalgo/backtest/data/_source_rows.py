"""The rows a load's source gives (`load_bars`), stamped, with what is known about the
source in the load's `LoadMetadata`: own data or a plugin's frame (`provider_rows`), or
the raw rows of an OpenAlgo server (`server_rows`), through the local cache when it
applies (`_cache_walk`).

W, M, Q and Y bars of a server source are always built from daily bars (the request's
`base`); the server's own aggregation of those periods is never used, because it
aggregates whatever days a request happens to cover.
"""

import os

import numpy as np
import pandas as pd

from .._calendar_convert import from_day
from .._layout import NANOS_PER_SECOND, parse_interval
from ..errors import NoDataError
from ._cache_walk import through_cache
from ._finish import LoadMetadata, LoadRequest
from ._sessions import ist_days
from .cache import RawCache
from .normalise import VALUE_COLUMNS, Stamped
from .openalgo_provider import OpenAlgoProvider, Probe
from .own import Frame
from .providers import DataProvider, validate_layout

_PROBE_LIMIT = (
    "source='auto' chose Historify from its daily bars and the intraday bars of the first "
    "and the last session; the probe does not check the intraday bars of the days in "
    "between (see the missing_bars count of the quality report)"
)
_NO_DATA_ADVICE = {
    "db": "Download the series in Historify first, or use source='api' for recent data.",
    "api": (
        "A broker serves only instruments in today's master contract, so expired contracts "
        "and very old ranges need Historify (source='db')."
    ),
}


def provider_rows(request: LoadRequest, provider: DataProvider) -> tuple[Stamped, LoadMetadata]:
    """The rows of own data or of a plugin, with what is known about their source.
    Raises the provider's errors, and DataError for a plugin frame not in the canonical
    layout."""
    name = provider.name
    if isinstance(provider, Frame):
        stamped = provider.stamped(*request.series, request.start, request.end)
    else:
        raw = provider.bars(*request.series, request.start, request.end)
        if not isinstance(raw, pd.DataFrame) and hasattr(raw, "to_pandas"):
            raw = raw.to_pandas()  # an Arrow table from a provider that has pyarrow
        validate_layout(raw, what=f"bars from data provider {name!r}")
        # A plugin's frame goes through the same calendar validation as every other
        # source; its ts_open values are the stamps.
        stamped = Stamped(
            raw["ts_open"].to_numpy(),
            {column: raw[column] for column in VALUE_COLUMNS},
            canonical=True,
            origin=f"the data provider {name!r}",
            convention=provider.timestamp_convention,
        )
    meta = request.meta(name, name, name, timestamp_convention=stamped.convention)
    return stamped, meta


def server_rows(
    request: LoadRequest,
    provider: OpenAlgoProvider,
    use_cache: bool,
    cache_dir: str | os.PathLike | None,
    refresh: bool,
) -> tuple[Stamped, LoadMetadata]:
    """The raw rows of an OpenAlgo source, through the local cache when it applies.
    Raises NoDataError for a range that starts after today or that the source has no
    rows for, and the fetch's DataError or ServerError."""
    sessions, now_ns = request.sessions, request.now_ns
    today = from_day(int(ist_days(now_ns)))
    if request.start > today:
        raise NoDataError(
            f"{request.tag}: the requested range {request.start} to {request.end} starts "
            f"after today ({today}); there is no history to load yet"
        )
    source, probe = provider.choose_source(
        request.series, request.start, request.end, sessions, now_ns
    )
    broker = provider.broker_name() if source == "api" else None
    shift = provider.shift_seconds(source, request.base)
    meta = request.meta(
        provider.name,
        source,
        provider.source,
        broker=broker,
        timestamp_convention=provider.timestamp_convention,
        auto_probe=probe,
        warnings=_probe_notes(probe, request.base) + provider.notes(source),
    )
    whole = [(request.start, min(request.end, today))]
    if use_cache and shift:
        meta.warnings.append(
            f"a timestamp shift of {shift} s is declared for this source: the local cache, "
            "whose day partitions follow the stamps as delivered, was not used"
        )
    if use_cache and not shift and (source == "db" or broker):
        records = through_cache(request, provider, meta, RawCache(cache_dir), refresh)
    else:
        meta.cache = "bypassed" if use_cache else "off"
        records, meta.fetch = provider.collect(request.series, whole, source, sessions, now_ns)
    if len(records) == 0:
        chosen = f" source='auto' chose {source!r} because {probe.reason}." if probe else ""
        raise NoDataError(
            f"{request.tag}: source={source!r} returned no bars for {request.start} to "
            f"{whole[0][1]}.{chosen} {_NO_DATA_ADVICE[source]}"
        )
    present = {name: records[name] for name in VALUE_COLUMNS if not np.isnan(records[name]).all()}
    stamped = Stamped(
        (records["timestamp"] - shift) * NANOS_PER_SECOND,
        present,
        regular_session_only=provider.regular_session_only,
        shift_seconds=shift,
        hints=provider.hints(source, shift),
        origin=f"the broker ({broker or 'unknown'}, source='api')"
        if source == "api"
        else "Historify (source='db')",
        convention=provider.timestamp_convention,
    )
    return stamped, meta


def _probe_notes(probe: Probe | None, interval: str) -> list[str]:
    """What a load says about how `auto` chose its source."""
    if probe is None:
        return []
    if probe.failed:
        return [
            f"source='auto' could not check Historify ({probe.reason}); the broker was used "
            "for the whole range"
        ]
    if probe.decision == "db" and parse_interval(interval)[0] == "intraday":
        return [_PROBE_LIMIT]
    return []


__all__ = ["provider_rows", "server_rows"]
