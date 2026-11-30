"""Each fill is timed when it happened, and each trade's times are its fills' times (the lead's
ruling N5f-5).

The docs run of 30 November saw a daily MIS backtest whose trades entered and exited at 09:15
with exit reason eod, while their fills were at the open and at the close: the kernel stamps
every fill with the open of the slice it filled in, and on daily bars a slice is a whole
session. A fill at a bar's open, or at a level inside it, keeps that open; a fill at the bar's
close (an exit at the session's last close, flagged filled_at_last_close, or a settlement at
expiry) is timed at that close, the instant its price is from. On one-minute bars the two
differ by a minute, on daily bars by the session.

The runs: SBIN on NSE, daily bars of the sessions of 2026-11-02, 03 and 04 (09:15 to 15:30
IST). An MIS strategy buys 10 shares from a timer at each session's open, so the order fills
at that open, and holds them: on daily bars there is no bar at the 15:00 square-off, so each
position is closed at the session's last close (reason eod).
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

import openalgo.backtest as bt

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DAYS = (dt.date(2026, 11, 2), dt.date(2026, 11, 3), dt.date(2026, 11, 4))
#: Each session's open and close, rupees.
OPENS = (806.65, 803.00, 805.00)
CLOSES = (801.40, 805.10, 806.00)
#: Hours from 09:15 to 15:30, in days.
SESSION_DAYS = 6.25 / 24


def at(day: dt.date, hour: int, minute: int) -> pd.Timestamp:
    return pd.Timestamp(dt.datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST))


def daily_bars() -> pd.DataFrame:
    index = pd.DatetimeIndex([at(day, 9, 15) for day in DAYS])
    return pd.DataFrame(
        {
            "open": OPENS,
            "high": [max(o, c) + 5.0 for o, c in zip(OPENS, CLOSES, strict=True)],
            "low": [min(o, c) - 5.0 for o, c in zip(OPENS, CLOSES, strict=True)],
            "close": CLOSES,
            "volume": 1_000.0,
        },
        index=index,
    )


class BuysAtEachOpen(bt.Strategy):
    """Buys 10 shares at each session's open, from a timer, while flat."""

    symbol, exchange, interval, product = "SBIN", "NSE", "D", "MIS"

    def init(self):
        self.at("09:15", self.enter)

    def enter(self):
        if self.position.is_flat:
            self.buy(qty=10)

    def on_bar(self, bar):
        pass


def run(**settings) -> bt.Result:
    arguments = {"capital": 100_000, "costs": None, "slippage": 0, **settings}
    return bt.backtest(BuysAtEachOpen, data=daily_bars(), **arguments)


def test_a_fill_at_a_daily_bars_close_is_timed_at_the_sessions_close():
    fills = run().fills

    assert list(fills["time"]) == [
        moment for day in DAYS for moment in (at(day, 9, 15), at(day, 15, 30))
    ]
    assert list(fills["fill_at"]) == ["open", "close"] * 3
    assert list(fills["price_rupees"]) == [
        p for pair in zip(OPENS, CLOSES, strict=True) for p in pair
    ]


def test_a_daily_trade_closed_at_the_last_close_ends_at_the_close():
    trades = run().trades

    assert list(trades["entry_time"]) == [at(day, 9, 15) for day in DAYS]
    assert list(trades["exit_time"]) == [at(day, 15, 30) for day in DAYS]
    assert list(trades["exit_ts"]) == [at(day, 15, 30).value for day in DAYS]
    assert list(trades["exit_reason"]) == ["eod"] * 3


def test_each_trades_times_are_its_opening_and_closing_fills_times():
    result = run()
    fills = result.fills

    assert list(result.trades["entry_time"]) == list(fills["time"].iloc[0::2])
    assert list(result.trades["exit_time"]) == list(fills["time"].iloc[1::2])


def test_the_trade_list_holds_each_trade_through_its_session():
    listed = run().trade_list()

    assert list(listed["exit_time"]) == [at(day, 15, 30) for day in DAYS]
    assert list(listed["days_held"]) == [SESSION_DAYS] * 3
    assert list(listed["bars_held"]) == [1, 1, 1]


def test_the_charges_of_a_fill_at_the_close_are_timed_with_it():
    costs = run(costs="standard").costs

    assert list(costs["time"]) == [
        moment for day in DAYS for moment in (at(day, 9, 15), at(day, 15, 30))
    ]


def minute_bars(price: float) -> pd.DataFrame:
    """Flat one-minute bars at `price` over each session of DAYS, 09:15 to 15:30."""
    sessions = [pd.date_range(at(day, 9, 15), at(day, 15, 29), freq="1min") for day in DAYS]
    index = sessions[0].append(sessions[1:])
    prices = {name: price for name in ("open", "high", "low", "close")}
    return pd.DataFrame({**prices, "volume": 1_000.0}, index=index)


class HourlyRoundTrips(bt.Strategy):
    """Buys one INFY share at an hourly close while flat and sells it at the next, CNC."""

    symbol, exchange, interval, product = "INFY", "NSE", "1h", "CNC"

    def on_bar(self, bar):
        if self.position.is_flat:
            self.buy(qty=1)
        else:
            self.sell(qty=1)


def test_a_portfolios_fills_are_in_the_order_of_their_times():
    # Review round 1 of unit N5f, finding 3: the daily strategy's exit at 15:30 comes after
    # the hourly strategy's fills of that session, though it filled in a slice opened at
    # 09:15. The hourly orders decided at 15:30 could fill only the next session, and are
    # refused.
    pf = bt.backtest(
        [BuysAtEachOpen, HourlyRoundTrips],
        data={"SBIN": daily_bars(), "INFY": minute_bars(1_500.0)},
        capital=1_000_000,
        costs=None,
        slippage=0,
    )
    fills = pf.fills

    first_session = fills[fills["time"].dt.date == DAYS[0]]
    assert list(zip(first_session["strategy"], first_session["time"], strict=True)) == [
        ("BuysAtEachOpen", at(DAYS[0], 9, 15)),
        *[("HourlyRoundTrips", at(DAYS[0], hour, 15)) for hour in range(10, 16)],
        ("BuysAtEachOpen", at(DAYS[0], 15, 30)),
    ]
    assert fills["time"].is_monotonic_increasing
