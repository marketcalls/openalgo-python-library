"""Which provider a load reads from (`load_bars`): own data, an OpenAlgo server or a
plugin, from the `source=`, `client=`, `data=` and own-data arguments of the load.

Own data is a table (`Frame`) or a file path (`Files`); `data=` given as an object with a
`bars` method is a provider. The own-data arguments (`OWN_DATA_DEFAULTS`) describe own
data only, so they are refused with any other source. `source="openalgo"` is the registry
name of the server sources, whose own arguments may come in `provider_options`.
"""

import os

import pandas as pd

from .._protocols import SessionCalendar
from ..errors import ConfigError
from .files import Files
from .openalgo_provider import SOURCES, OpenAlgoProvider
from .own import Frame
from .providers import DataProvider, get_provider, validate_provider

#: The arguments of load_bars that describe own data, with the value that means "not
#: given".
OWN_DATA_DEFAULTS = {
    "tz": None,
    "columns": None,
    "label": "open",
    "unit": None,
    "timestamp_format": None,
}


def _is_provider(data: object) -> bool:
    """True for `data=` given as a provider object (anything but a pandas DataFrame with
    a `bars` method), False for a table of own data."""
    return not isinstance(data, pd.DataFrame) and callable(getattr(data, "bars", None))


def own_reader(data: object, tz: str | None) -> Frame | None:
    """The own data of one `data=` entry as `load_bars` reads it, for what needs it
    before a load (a run's dates when `start=` or `end=` is omitted): `Files` for a file
    path, `Frame` for a table, both with naive timestamps in `tz`, the object itself for
    a `Frame` or `Files`, and None for a provider that is not own data."""
    if isinstance(data, Frame):
        return data
    if isinstance(data, str | os.PathLike):
        return Files(data, tz=tz)
    return None if _is_provider(data) else Frame(data, tz=tz)


def choose_provider(
    source: str | DataProvider,
    client: object,
    data: object,
    own: dict,
    options: dict,
    broker: str | None,
    calendar: SessionCalendar | None,
    now_ns: int,
) -> DataProvider:
    """The provider a load reads from: own data, an OpenAlgo server or a plugin. `own`
    holds the own-data arguments of the load by name (`OWN_DATA_DEFAULTS`), `options`
    its `provider_options`. Raises ConfigError for arguments that do not fit together,
    and the provider's TypeError for options it does not take."""
    own_given = sorted(name for name, value in own.items() if value != OWN_DATA_DEFAULTS[name])
    if data is not None:
        if source != "auto":
            raise ConfigError(
                f"data= and source={source!r} are alternatives: own data needs no source"
            )
        if isinstance(data, str | os.PathLike):
            return Files(data, **own, **options)
        if not _is_provider(data):
            return Frame(data, **own, **options)
        source = data
    if own_given:
        raise ConfigError(
            f"{', '.join(own_given)} describe own data (data=...) and have no meaning for "
            f"{getattr(source, 'name', source)!r}"
        )
    if not isinstance(source, str):
        if options:
            raise ConfigError(
                f"provider_options {sorted(options)} cannot be given with a provider object; "
                "give them to the provider"
            )
        return validate_provider(source)
    if source == "openalgo":
        # The registry name of the server sources: the provider's own arguments may
        # then come in provider_options. The calendar and the time of the load win.
        client, source = options.pop("client", client), options.pop("source", "auto")
        options = {
            name: value for name, value in options.items() if name not in ("calendar", "now")
        }
    if source not in SOURCES:
        return get_provider(source, **options)
    if client is None:
        raise ConfigError(
            f"source={source!r} reads from an OpenAlgo server: pass "
            "client=openalgo.api(api_key=..., host=...), or pass data= to use your own data"
        )
    return OpenAlgoProvider(
        client, source=source, broker=broker, calendar=calendar, now=now_ns, **options
    )


__all__ = ["OWN_DATA_DEFAULTS", "choose_provider", "own_reader"]
