"""The reports of a `Result`: the metrics package's `Performance` over the run's equity
and trades, and the HTML tearsheet.

The kernel's tables are turned into the inputs `metrics.analyse` documents:

    equity   the equity series in rupees, indexed by the IST close of each slice. Its
             first point, the close of the first slice, can already hold P&L (an order
             a timer places at the first open fills there), so every point is a mark
             and the run's capital is passed as the opening wealth, with the open of
             the first slice as the opening time
    trades   one row per round trip: closed trades from the kernel's trades table, and
             each position still open at the end as an open trade (exit_time NaT) priced
             at its average price, so that exposure and turnover count it. Side is the
             side of the entry ("BUY" long, "SELL" short), quantity the units bought (or
             sold) to build it, net_pnl = gross_pnl - costs. The charges of each closed
             trade are broken down into the cost components and the DP charge, its
             R-multiple is in `r_multiple` (`_result_r`; NaN for an open trade) and in
             `bars_held` the bars of the strategy's interval that closed while it was
             open (`strategy_bars_held`), not the base bars. `multiplier` is the
             instrument's contract multiplier; a closed trade carries its MAE and MFE
             in rupees (`mae`, `mfe`) and in percent of its largest capital at work
             (`mae_pct`, `mfe_pct`; `_result_excursion`) and what slippage cost its
             fills (`slippage`, NaN when none was modelled); an open trade has none of
             them yet (NaN).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._calendar_convert import interval_nanos
from ._fill_times import exit_times
from ._result_costs import open_charges, trade_charges
from ._result_excursion import excursion_columns, trade_multipliers
from ._result_r import r_values
from ._series import IST
from .errors import BacktestError
from .report._performance import Performance
from .report.tearsheet import write_tearsheet

_SIDES = {"long": "BUY", "short": "SELL"}
#: The columns of a closed trade an open trade has no value for yet (NaN).
OPEN_TRADE_UNKNOWN = ("mae", "mfe", "mae_pct", "mfe_pct", "slippage")


def _times(values: Any) -> pd.Series:
    nanos = pd.Series(values, dtype="int64")
    return pd.to_datetime(nanos, utc=True).dt.tz_convert(IST)


def strategy_bars_held(raw: pd.DataFrame, strategy_closes: list[np.ndarray]) -> pd.Series:
    """For each of the kernel's trades, the bars of the strategy's interval that closed
    while it was open: those of its instrument whose close is after its `entry_ts` and
    at or before its `exit_ts` (UTC nanoseconds, its fills' times, `_fill_times`), so a
    5-minute strategy on 1-minute base bars that holds from 09:40 to 15:00 holds 64 bars,
    and a trade opened and closed inside one bar holds 0. A trade closed at a bar's close
    (an exit at the session's last close, an expiry settlement) holds the bar that close
    ends: a daily trade bought at the open and closed at the close holds 1. A run has one
    strategy interval for every instrument, a futures contract
    included. `strategy_closes` holds the UTC nanosecond closes of each instrument's
    strategy bars, sorted, by the kernel's instrument index."""
    instruments = raw["instrument"].to_numpy()
    entries, exits = raw["entry_ts"].to_numpy(), raw["exit_ts"].to_numpy()
    held = np.zeros(len(raw), dtype=np.int64)
    for instrument in np.unique(instruments):
        rows = instruments == instrument
        closes = strategy_closes[instrument]
        after_exit = np.searchsorted(closes, exits[rows], side="right")
        held[rows] = after_exit - np.searchsorted(closes, entries[rows], side="right")
    return pd.Series(held, index=raw.index, dtype="Int64")


def closed_trades(
    output: dict[str, Any],
    symbols: list[str],
    strategy_closes: list[np.ndarray],
    multipliers: list[float],
) -> pd.DataFrame:
    """The kernel's closed trades in the metrics layout, with their cost breakdown, the
    strategy bars each was held (`strategy_bars_held`), their excursions and slippage;
    `multipliers` are the instruments' contract multipliers by kernel index."""
    raw = pd.DataFrame(output["trades"])
    if not len(raw):
        return pd.DataFrame()
    raw["exit_ts"] = exit_times(output)
    excursions = excursion_columns(raw, multipliers)
    frame = pd.DataFrame(
        {
            "trade_id": raw["trade_id"],
            "symbol": [symbols[i] for i in raw["instrument"]],
            "product": raw["product"],
            "entry_time": _times(raw["entry_ts"]),
            "exit_time": _times(raw["exit_ts"]),
            "entry_price": raw["entry_price_rupees"],
            "exit_price": raw["exit_price_rupees"],
            "quantity": raw["entry_units"],
            "side": raw["direction"].map(_SIDES),
            "gross_pnl": raw["gross_pnl_rupees"],
            "costs": raw["costs_rupees"],
            "net_pnl": raw["net_pnl_rupees"],
            "exit_reason": raw["exit_reason"],
            "r_multiple": r_values(raw["net_pnl_rupees"], raw["initial_risk_rupees"]),
            "bars_held": strategy_bars_held(raw, strategy_closes),
            "multiplier": trade_multipliers(raw["instrument"], multipliers),
            "mae": raw["mae_rupees"].astype(float),
            "mfe": raw["mfe_rupees"].astype(float),
            "mae_pct": excursions["mae_pct"],
            "mfe_pct": excursions["mfe_pct"],
            "slippage": raw["slippage_rupees"].astype(float),
        }
    )
    charges = trade_charges(output)
    if len(charges):
        frame = frame.join(charges, on="trade_id")
    return frame


def _entry_time(output: dict[str, Any], instrument: int, product: str) -> int:
    """UTC nanoseconds of the fill that opened the position still held at the end."""
    levels = pd.DataFrame(output["levels"])
    rows = levels[(levels["instrument"] == instrument) & (levels["product"] == product)]
    flat = np.flatnonzero(rows["quantity_units"].to_numpy() == 0.0)
    start = flat[-1] + 1 if len(flat) else 0
    return int(rows["slice_ts"].iloc[start])


def open_trades(
    output: dict[str, Any], symbols: list[str], multipliers: list[float]
) -> pd.DataFrame:
    """Positions still open at the end, as open trades in the metrics layout."""
    rows = []
    for position in output["final_positions"]:
        units = position["quantity_units"]
        if units == 0.0:
            continue
        instrument, product = position["instrument"], position["product"]
        costs = open_charges(output, instrument, product)
        gross = position["unrealized_rupees"]
        rows.append(
            {
                "symbol": symbols[instrument],
                "product": product,
                "entry_time": _times([_entry_time(output, instrument, product)]).iloc[0],
                "exit_time": pd.NaT,
                "entry_price": position["average_price_rupees"],
                "exit_price": np.nan,
                "quantity": abs(units),
                "side": "BUY" if units > 0 else "SELL",
                "gross_pnl": gross,
                "costs": costs,
                "net_pnl": gross - costs,
                "exit_reason": None,
                "multiplier": multipliers[instrument],
                # A trade still open has no excursion or slippage of a closed trade yet.
                **dict.fromkeys(OPEN_TRADE_UNKNOWN, np.nan),
            }
        )
    return pd.DataFrame(rows)


def trades_table(
    output: dict[str, Any],
    symbols: list[str],
    strategy_closes: list[np.ndarray],
    multipliers: list[float],
) -> pd.DataFrame | None:
    """Closed and open trades in the metrics layout, or None when there are none."""
    closed = closed_trades(output, symbols, strategy_closes, multipliers)
    still_open = open_trades(output, symbols, multipliers)
    parts = [part for part in (closed, still_open) if len(part)]
    if not parts:
        return None
    frame = pd.concat(parts, ignore_index=True)
    frame["exit_time"] = pd.to_datetime(frame["exit_time"], utc=True).dt.tz_convert(IST)
    return frame


def equity_series(equity: pd.DataFrame) -> pd.Series:
    """The equity column of `Result.equity`, named for the metrics package."""
    return equity["equity_rupees"].rename("equity")


def slice_returns(equity: pd.Series, capital: float) -> pd.Series:
    """Simple returns of an equity series slice to slice, the first slice measured
    from the capital (the equity before it)."""
    before = equity.shift(1).fillna(capital)
    return (equity / before - 1.0).rename("returns")


def opening_time(first_close_ns: int, base: str, exchange: str, calendar: Any) -> int | None:
    """UTC nanoseconds of the open of the run's first slice, the instant the run opened
    with its capital; None without the run's calendar.

    A slice is one base bar on the session grid: with the "D" base the whole session,
    so it opens at the session's open; with an intraday base of step `s` it is the bar
    whose slot holds its close, so it opens at `open + floor((close - 1 - open) / s) s`
    (a session's last bar may be shorter than a step). Raises BacktestError when the
    first close is not in a session of the calendar, which a run never produces.
    """
    if calendar is None:
        return None
    day = pd.Timestamp(first_close_ns, tz="UTC").tz_convert(IST).date()
    session = calendar.session(exchange, day)
    if session is None:
        raise BacktestError(
            f"the run's first slice closes on {day}, which is not a {exchange} session of "
            "its calendar: the result does not match the calendar it was run on"
        )
    session_open = int(session[0])
    step = interval_nanos(base)
    if step is None:
        return session_open
    return session_open + ((first_close_ns - 1 - session_open) // step) * step


@dataclass(frozen=True)
class Report:
    """What the tearsheet reads: the performance, a title, the assumption lines, the
    name of the benchmark (None without one) and the quick overfitting checks the run
    already computed (`_robust._quick.QuickChecks`; None computes them)."""

    performance: Performance
    name: str
    assumptions: list[str]
    benchmark_name: str | None = None
    overfitting: Any = None


#: The name a benchmark given as closes (a Series or DataFrame) is shown under.
GIVEN_BENCHMARK = "Benchmark"


def benchmark_name(manifest: dict[str, Any]) -> str | None:
    """The run's benchmark as the tearsheet names it: the index symbol ("NIFTY"), or
    `GIVEN_BENCHMARK` for closes given as a Series; None without a benchmark."""
    record = manifest["arguments"].get("benchmark")
    if record is None:
        return None
    return record["symbol"] or GIVEN_BENCHMARK


def tearsheet(
    report: Report,
    path: str | None,
    mode: str,
    log_scale: bool,
    *,
    layout: Any = None,
    subject: object = None,
) -> str:
    """The HTML tearsheet of a run in `mode`, or of a custom `layout` whose blocks'
    callables receive `subject` (the run's `Result`); returned, or written to `path`."""
    return write_tearsheet(
        report, path, subject=subject, mode=mode, log_scale=log_scale, layout=layout
    )


__all__ = [
    "GIVEN_BENCHMARK",
    "Report",
    "benchmark_name",
    "closed_trades",
    "equity_series",
    "open_trades",
    "opening_time",
    "slice_returns",
    "strategy_bars_held",
    "tearsheet",
    "trades_table",
]
