"""`positional_stops` as `bt.live` takes it as a dict by strategy class name (20-positional-live
6; the lead's ruling N5d-8 (c)), split from `_plan_args` so each module keeps one job.

An MIS position is squared off the same day and has no overnight stop to choose, so a dict
need name only the session's CNC and NRML strategies: an MIS strategy it leaves out is
given the default ("gtt"), which has no effect on it, as a value given for an MIS strategy
has none either. A CNC or NRML strategy the dict leaves out is still refused, as any
per-strategy setting is (`_strategy_args.by_name`). A strategy's product is the one its
run resolves (`_settings`): its class's, else MIS for an intraday interval.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .._products import MIS
from .._risk_settings import GTT_STOPS
from .._settings import _product as product_of
from ..strategy import Strategy


def mis_left_out(stops: Any, strategies: Sequence[type[Strategy]]) -> Any:
    """`stops` (a `positional_stops` argument) with each MIS strategy of `strategies` a dict
    leaves out given the default (module docstring); anything but a dict unchanged."""
    if not isinstance(stops, Mapping):
        return stops
    left_out = {
        strategy.__name__: GTT_STOPS
        for strategy in strategies
        if strategy.__name__ not in stops
        and product_of(strategy, None, strategy.interval, strategy.exchange) == MIS
    }
    return {**stops, **left_out}


__all__ = ["mis_left_out"]
