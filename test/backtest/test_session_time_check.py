"""An entry_from, entry_until or square_off outside the exchange's regular session is refused
(the lead's ruling N5f-5).

The docs run of 30 November gave a daily MIS backtest entry_until="15:35", after NSE's 15:30
close, and it was taken silently: the strategy entered at each close and filled at the next
session's open. No rule of the engine gives a time outside the session a meaning, so a run
refuses one before it loads any data, with the session's hours and the times every regular
session of the run takes. A time at the open or at the close is inside. A special session
(a Muhurat or a weekend session) has hours of its own; a given time applies to it as it
falls, as before.

NSE's regular session runs 09:15 to 15:30 IST. NFO's closed at 15:30 until 2026-08-02 and
at 15:40 from 2026-08-03 (NSE/FAOP/74467).
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

import openalgo.backtest as bt
from openalgo.backtest._session_time_check import check_session_times
from openalgo.backtest.calendar import default_calendar
from openalgo.backtest.errors import ConfigError

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def daily_bars(exchange: str, start: str, end: str) -> pd.DataFrame:
    """Flat daily bars over every session of `exchange` from `start` to `end`."""
    days = default_calendar().sessions(exchange, start, end)["date"]
    index = pd.DatetimeIndex([pd.Timestamp(day, tz="Asia/Kolkata") for day in days])
    prices = {name: 800.0 for name in ("open", "high", "low", "close")}
    return pd.DataFrame({**prices, "volume": 1_000.0}, index=index)


class DailyBuy(bt.Strategy):
    """Buys one share at every daily close while flat."""

    symbol, exchange, interval, product = "SBIN", "NSE", "D", "MIS"

    def on_bar(self, bar):
        if self.position.is_flat:
            self.buy(qty=1)


def run(strategy: type = DailyBuy, **settings) -> bt.Result:
    bars = daily_bars("NSE", "2026-11-02", "2026-11-06")
    arguments = {"capital": 100_000, "costs": None, "slippage": 0, **settings}
    return bt.backtest(strategy, data=bars, **arguments)


def refusal(name: str, value: str, where: str, day: str, hours: str, inside: str) -> str:
    """The words of the refusal of `name`=`value`, `where` ("before the open" or "after the
    close") of the regular session on `day` with `hours`; `inside` is the times every
    regular session of the run takes."""
    return (
        f"{name}={value!r} is {where} of NSE's regular session on {day} ({hours} IST). "
        "entry_from, entry_until and square_off are times of day inside each session: give "
        f"a time from {inside} IST, inside every regular session of the run, or leave "
        f"{name} out for the calendar's default."
    )


@pytest.mark.parametrize(
    ("name", "value", "where"),
    [
        ("entry_until", "15:35", "after the close"),
        ("entry_from", "09:00", "before the open"),
        ("square_off", "15:45", "after the close"),
    ],
)
def test_a_time_outside_the_regular_session_is_refused_with_its_hours(name, value, where):
    with pytest.raises(ConfigError) as refused:
        run(**{name: value})

    assert str(refused.value) == refusal(
        name, value, where, "2026-11-02", "09:15 to 15:30", "09:15 to 15:30"
    )


def test_a_class_attribute_outside_the_session_is_refused_as_the_argument_is():
    late = type("LateEntries", (DailyBuy,), {"entry_until": "15:35"})

    with pytest.raises(ConfigError, match=r"^entry_until='15:35' is after the close"):
        run(late)


def test_a_time_outside_the_session_is_refused_whatever_the_product():
    with pytest.raises(ConfigError, match=r"^square_off='16:00' is after the close"):
        run(product="CNC", square_off="16:00")


def test_times_at_the_open_and_at_the_close_are_inside_the_session():
    result = run(entry_from="09:15", entry_until="15:30", square_off="15:30")

    assert (result.assumptions["entry_from"], result.assumptions["square_off"]) == (
        "09:15",
        "15:30",
    )


class NiftyFuture(bt.Strategy):
    """A daily MIS strategy on the September 2026 NIFTY future."""

    symbol, exchange, interval, product = "NIFTY29SEP26FUT", "NFO", "D", "MIS"

    def on_bar(self, bar):
        pass


def test_a_time_inside_some_sessions_only_is_refused_with_the_run_wide_hours():
    # 15:35 is inside NFO's sessions from 2026-08-03 (to 15:40), not before (to 15:30).
    bars = daily_bars("NFO", "2026-07-27", "2026-08-07")

    with pytest.raises(ConfigError) as refused:
        bt.backtest(NiftyFuture, data=bars, capital=1_000_000, square_off="15:35")

    assert str(refused.value) == (
        "square_off='15:35' is after the close of NFO's regular session on 2026-07-27 (09:15 "
        "to 15:30 IST). entry_from, entry_until and square_off are times of day inside each "
        "session: give a time from 09:15 to 15:30 IST, inside every regular session of the "
        "run, or leave square_off out for the calendar's default."
    )


def test_a_special_session_with_hours_of_its_own_does_not_refuse_a_time():
    # The Muhurat session of 2024-11-01 runs in the evening, after entry_until 15:00.
    bars = daily_bars("NSE", "2024-10-28", "2024-11-05")

    result = bt.backtest(
        DailyBuy, data=bars, capital=100_000, costs=None, slippage=0, entry_until="15:00"
    )

    assert result.assumptions["entry_until"] == "15:00"


class NoSessionsAsked:
    """A calendar that fails the test when asked for its sessions."""

    def sessions(self, *_):
        pytest.fail("the calendar's sessions were read for a run that gives no time")


def test_a_run_that_gives_no_time_does_not_read_the_calendar():
    # Review round 1 of unit N5f, finding 7: every run is checked, and most give no time.
    times = dict.fromkeys(("entry_from", "entry_until", "square_off"))
    span = {"exchange": "NSE", "start": dt.date(2026, 11, 2), "end": dt.date(2026, 11, 6)}
    plan = type("Plan", (), {**times, **span})

    check_session_times(plan, NoSessionsAsked())
