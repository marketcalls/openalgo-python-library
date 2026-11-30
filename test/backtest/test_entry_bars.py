"""Hourly NFO futures backtests, and a strategy whose interval leaves it no bar to enter on
(the lead's ruling N5e-4).

The investigation: a 1h NIFTY futures backtest (Supertrend, target lots) made no trades
where 15m made 55. The engine was right. On hourly NFO bars an MIS strategy enters as the
rule says (`test_hourly_*`); the hourly run made no decision because its indicator's
warm-up was longer than the contract's hourly bars: Supertrend(10, 3) needs 512 bars,
and a monthly contract trades about 60 sessions of 7 hourly bars with none before it is
listed, while 15m bars are 25 a session. That run said so with a WarmUpWarning; the
test here pins the rule with a 10-bar EMA, whose warm-up is 128 bars
(`strategy_samples.wave_with_history`).

What the ruling adds: a run in which no bar of the strategy's interval closes inside the
MIS entry window in any session says so once, naming the interval, the window and why
(`EntryWindowWarning`, and the same line in `result.warnings`). Review round 1 of unit
N5e adds: a run that enters from a timer is not judged (finding 1); a long session's bar
closes are named by the first few and the last (finding 5); and a square_off at or before
every bar close inside the window, which squares off each entry as it fills, is said in a
line of its own (finding 6). The lead's ruling N5f-3 adds: the line advises only the ways
out that work for the run's interval and times (a shorter interval when one-minute bars
would leave a bar to enter on and hold from, another entry window when some bar of the
interval closes before the square-off), and states the window in a bounded form over a
run of any length (the regular sessions' times with their dates, the special sessions
counted).

The bars are 1-minute NIFTY November 2024 futures bars of NFO's 09:15 to 15:30 sessions, so
each session has 7 hourly bars, closing at 10:15, 11:15, 12:15, 13:15, 14:15, 15:15 and
15:30 (the last one 15 minutes long). MIS entries on NFO are placed when decided from the
session's open up to before 15:00 (entry_until), and MIS positions are squared off at 15:10.
"""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest

import openalgo.backtest as bt
from openalgo import ta
from openalgo.backtest.calendar import default_calendar
from openalgo.backtest.errors import EntryWindowWarning, WarmUpWarning

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CONTRACT = "NIFTY28NOV24FUT"
#: The 18 NFO sessions from Monday 2024-09-02 to Wednesday 2024-09-25.
SESSIONS = list(default_calendar().sessions("NFO", "2024-09-02", "2024-09-25")["date"])
WEEK = SESSIONS[:5]
SESSION_MINUTES = 375


def minute_bars(days: list[dt.date]) -> pd.DataFrame:
    """1-minute bars of `days`, 09:15 to 15:30, on a slow sine around 24,000."""
    frames = []
    for number, day in enumerate(days):
        k = np.arange(SESSION_MINUTES) + number * SESSION_MINUTES
        price = np.round((24_000 + 200 * np.sin(2 * np.pi * k / 900)) / 0.05) * 0.05
        first = dt.datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST)
        index = pd.DatetimeIndex([first + dt.timedelta(minutes=int(m)) for m in range(len(k))])
        frames.append(
            pd.DataFrame(
                {"open": price, "high": price + 2, "low": price - 2, "close": price + 0.5},
                index=index,
            )
        )
    frame = pd.concat(frames)
    frame["volume"] = 1_000.0
    return frame


class BuyWhenFlat(bt.Strategy):
    """Buys one lot at every bar close while flat."""

    symbol, exchange = CONTRACT, "NFO"

    def on_bar(self, bar):
        if self.position.is_flat:
            self.buy(qty=25)


def run(strategy, interval: str, product: str, days=WEEK, **settings):
    """A backtest of `strategy` on `interval` bars in `product` over `days`, with the
    warnings it issued."""
    klass = type(strategy.__name__, (strategy,), {"interval": interval, "product": product})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = bt.backtest(
            klass,
            data=minute_bars(days),
            capital=5_000_000,
            start=days[0].isoformat(),
            end=days[-1].isoformat(),
            costs=None,
            slippage=0,
            **settings,
        )
    return result, caught


def clock(times) -> list[str]:
    return [pd.Timestamp(time).strftime("%H:%M") for time in times]


def told(caught, category) -> list[str]:
    return [str(w.message) for w in caught if w.category is category]


# --- the rule on hourly bars --------------------------------------------------------------


def test_hourly_mis_entries_are_placed_when_decided_before_entry_until():
    # Each session: bought at the 10:15 close (filled at the 10:15 open), squared off at
    # 15:10; the 15:15 and 15:30 closes decide again, at or after entry_until 15:00.
    result, _ = run(BuyWhenFlat, "1h", "MIS")

    assert clock(result.trades["entry_time"]) == ["10:15"] * 5
    assert clock(result.trades["exit_time"]) == ["15:10"] * 5
    refused = result.orders[result.orders["reject_code"] == "entry_window"]
    assert sorted(set(clock(refused["decided_at"]))) == ["15:15", "15:30"]


def test_hourly_mis_entries_follow_a_given_entry_until():
    # entry_until 11:00: the 10:15 close is the only one before it.
    result, _ = run(BuyWhenFlat, "1h", "MIS", entry_until="11:00")

    assert clock(result.trades["entry_time"]) == ["10:15"] * 5
    refused = result.orders[result.orders["reject_code"] == "entry_window"]
    assert sorted(set(clock(refused["decided_at"]))) == ["15:15", "15:30"]


def test_hourly_nrml_enters_at_the_first_bar_close_and_holds():
    result, _ = run(BuyWhenFlat, "1h", "NRML")

    filled = result.orders[result.orders["status"] == "Filled"]
    assert clock(filled["decided_at"]) == ["10:15"]
    assert len(result.trades) == 0  # still open at the end of the run


class EmaTrend(bt.Strategy):
    """Long while the close is above its 10-bar EMA (warm-up 128 bars)."""

    symbol, exchange = CONTRACT, "NFO"

    def init(self):
        self.average = self.I(ta.ema, self.close, 10)

    def on_bar(self, bar):
        if self.position.is_flat and self.close[-1] > self.average[-1]:
            self.buy(qty=25)


def test_an_hourly_warm_up_longer_than_the_contracts_bars_makes_no_decision_and_says_so():
    # 18 sessions of 7 hourly bars are 126 bars, two short of the EMA's 128.
    result, caught = run(EmaTrend, "1h", "MIS", days=SESSIONS)

    assert len(result.orders) == 0
    assert told(caught, WarmUpWarning) == [
        "The strategy made no decision: its indicators did not finish their warm-up within "
        f"the run's bars ({CONTRACT} waited 126 strategy bars). See result.warnings for why."
    ]


def test_the_same_warm_up_on_15m_bars_is_done_in_the_sixth_session():
    # 25 bars a session: the 128th bar is the third of the sixth session, closing at 10:00.
    result, caught = run(EmaTrend, "15m", "MIS", days=SESSIONS)

    assert told(caught, WarmUpWarning) == [
        "The strategy waited inside the run for its indicators to warm up and made its first "
        f"decision at {SESSIONS[5]} 10:00 IST ({CONTRACT} waited 127 strategy bars): signals "
        "before then were not taken. See result.warnings for why."
    ]


# --- no bar to enter on -------------------------------------------------------------------


#: The ways out of a run with no bar to enter on, by which of them work (N5f-3).
EVERY_WAY = (
    "Use a shorter interval, give entry_from and entry_until a window that holds a bar "
    'close, or trade product="{product}".'
)
NO_WINDOW = 'Use a shorter interval or trade product="{product}".'
NO_SHORTER = (
    'Give entry_from and entry_until a window that holds a bar close or trade product="{product}".'
)
ONLY_OVERNIGHT = 'Trade product="{product}".'


def no_entry(
    interval: str, window: str, closes: str, ways: str = EVERY_WAY, product: str = "NRML"
) -> str:
    """The line of a run on `interval` bars that can place no MIS entry; `window` states
    the entry window up to "(entry_from to entry_until)", `closes` names the bar closes of
    the first session, and `ways` is the advice, for `product`."""
    return (
        f"No MIS entry can be placed: no {interval} bar closes inside the MIS entry window, "
        f"{window}, in any session of the run. The strategy decides at the close of each of "
        f"its bars ({closes}), and an MIS entry is placed only when it is decided from "
        f"entry_from up to before entry_until. {ways.format(product=product)}"
    )


#: The default window of the NSE and NFO sessions of September 2024, stated.
NFO_WINDOW = "09:15 to 15:00 (entry_from to entry_until)"


HOURLY_CLOSES = "10:15, 11:15, 12:15, 13:15, 14:15, 15:15 and 15:30 IST on 2024-09-02"


def test_an_interval_whose_bars_all_close_at_or_after_entry_until_is_warned_once():
    # 6h bars: 09:15 to 15:15 and 15:15 to 15:30. Both close after the 15:10 square-off,
    # so no entry window would help (N5f-3); a 1h bar closes at 10:15.
    result, caught = run(BuyWhenFlat, "6h", "MIS")

    line = no_entry("6h", NFO_WINDOW, "15:15 and 15:30 IST on 2024-09-02", NO_WINDOW)
    assert told(caught, EntryWindowWarning) == [line]
    assert line in result.warnings
    assert len(result.trades) == 0


def test_a_window_that_holds_no_bar_close_is_warned():
    # Every way out works: a 5m bar closes at 09:20, and the 10:15 bar close is before the
    # 15:10 square-off.
    _, caught = run(BuyWhenFlat, "1h", "MIS", entry_until="09:30")

    window = "09:15 to 09:30 (entry_from to entry_until)"
    assert told(caught, EntryWindowWarning) == [no_entry("1h", window, HOURLY_CLOSES)]


def test_an_entry_from_after_entry_until_is_warned_without_a_shorter_interval():
    # No bar of any interval closes from 15:20 up to before 15:00.
    _, caught = run(BuyWhenFlat, "1h", "MIS", entry_from="15:20")

    window = "15:20 to 15:00 (entry_from to entry_until)"
    line = no_entry("1h", window, HOURLY_CLOSES, NO_SHORTER)
    assert told(caught, EntryWindowWarning) == [line]


def test_a_long_session_is_named_by_its_first_bar_closes_and_its_last():
    # 375 one-minute bars a session, closing from 09:16 to 15:30.
    _, caught = run(BuyWhenFlat, "1m", "MIS", entry_from="15:20")

    closes = "09:16, 09:17, 09:18, ... and 15:30 IST on 2024-09-02, 375 bars"
    window = "15:20 to 15:00 (entry_from to entry_until)"
    assert told(caught, EntryWindowWarning) == [no_entry("1m", window, closes, NO_SHORTER)]


class BuyAtTen(bt.Strategy):
    """Buys one lot at 10:00 each session while flat, from a timer."""

    symbol, exchange = CONTRACT, "NFO"

    def init(self):
        self.at("10:00", self.enter)

    def enter(self):
        if self.position.is_flat:
            self.buy(qty=25)

    def on_bar(self, bar):
        pass


def test_a_run_that_enters_from_a_timer_is_not_warned():
    # Review round 1 of unit N5e, finding 1: 6h bars leave no bar close to enter on, but
    # a timer decides at its own time, here inside the window.
    result, caught = run(BuyAtTen, "6h", "MIS")

    assert clock(result.trades["entry_time"]) == ["10:00"] * 5
    assert told(caught, EntryWindowWarning) == []
    assert not any(line.startswith("No MIS") for line in result.warnings)


def test_a_square_off_before_every_bar_close_in_the_window_is_warned_once():
    # Review round 1 of unit N5e, finding 6: each entry fills at a bar close after 10:00,
    # so it is squared off at the instant it fills.
    result, caught = run(BuyWhenFlat, "1h", "MIS", square_off="10:00")

    line = (
        "No MIS position can be held: every 1h bar close inside the MIS entry window, 09:15 "
        "to 15:00 (entry_from to entry_until), is at or after square_off 10:00, in every "
        "session of the run. The strategy decides at the close of each of its bars "
        f"({HOURLY_CLOSES}), and an entry decided at a bar close fills at that instant, so "
        "each MIS entry is squared off as it fills: every trade is a round trip of no length "
        "that pays its charges. Give square_off a time after a bar close inside the window, "
        'use a shorter interval, or trade product="NRML".'
    )
    assert clock(result.trades["entry_time"]) == clock(result.trades["exit_time"])
    assert told(caught, EntryWindowWarning) == [line]
    assert line in result.warnings


def test_a_square_off_no_shorter_interval_can_hold_from_is_warned_without_one():
    # The lead's ruling N5f-3: the first one-minute bar closes at 09:16, at the square-off,
    # so a shorter interval would square off each entry as it fills too.
    _, caught = run(BuyWhenFlat, "1h", "MIS", square_off="09:16")

    assert told(caught, EntryWindowWarning) == [
        "No MIS position can be held: every 1h bar close inside the MIS entry window, 09:15 "
        "to 15:00 (entry_from to entry_until), is at or after square_off 09:16, in every "
        "session of the run. The strategy decides at the close of each of its bars "
        f"({HOURLY_CLOSES}), and an entry decided at a bar close fills at that instant, so "
        "each MIS entry is squared off as it fills: every trade is a round trip of no length "
        "that pays its charges. Give square_off a time after a bar close inside the window or "
        'trade product="NRML".'
    ]


def test_a_delay_that_fills_every_entry_at_or_after_the_square_off_is_warned_once():
    # Review round 2 of unit N5e, finding 3: held one bar, the entry decided at the 10:15
    # close fills at the 11:15 close, after square_off 11:00, and so on through the session.
    result, caught = run(BuyWhenFlat, "1h", "MIS", delay_entries=1, square_off="11:00")

    line = (
        "No MIS position can be held: with delay_entries=1, every MIS entry decided at a 1h "
        "bar close inside the MIS entry window, 09:15 to 15:00 (entry_from to entry_until), "
        "fills at or after square_off 11:00 or is not placed, in every session of the run. "
        f"The strategy decides at the close of each of its bars ({HOURLY_CLOSES}), and "
        "delay_entries holds each entry until 1 more bar has closed, so each MIS entry is "
        "squared off as it fills: every trade is a round trip of no length that pays its "
        "charges. Give square_off a later time, lower delay_entries, use a shorter interval, "
        'or trade product="NRML".'
    )
    assert len(result.trades) > 0
    assert clock(result.trades["entry_time"]) == clock(result.trades["exit_time"])
    assert told(caught, EntryWindowWarning) == [line]
    assert line in result.warnings


def test_a_delay_that_takes_every_fill_past_entry_until_is_said_by_the_count_of_orders():
    # Held one bar, the entry decided at the 10:15 close would fill at the 11:15 close,
    # after entry_until 10:30, so no order is placed; the run's count of orders outside the
    # window says so, and no line about holding is added.
    result, caught = run(BuyWhenFlat, "1h", "MIS", delay_entries=1, entry_until="10:30")

    assert len(result.trades) == 0
    assert told(caught, EntryWindowWarning) == []
    assert any(line.startswith("35 of 35 orders were outside") for line in result.warnings)


@pytest.mark.parametrize(
    ("interval", "product", "settings"),
    [
        ("1h", "MIS", {}),
        ("4h", "MIS", {}),
        ("6h", "NRML", {}),
        ("1h", "MIS", {"square_off": "10:16"}),
        ("1h", "MIS", {"delay_entries": 1}),
        ("1h", "MIS", {"delay_entries": 1, "square_off": "11:16"}),
    ],
    ids=[
        "hourly",
        "four-hourly",
        "not MIS",
        "square-off after the first bar close",
        "a delay that fills before the square-off",
        "a delay whose first fill is before the square-off",
    ],
)
def test_a_run_with_a_bar_to_enter_on_is_not_warned(interval, product, settings):
    result, caught = run(BuyWhenFlat, interval, product, **settings)

    assert told(caught, EntryWindowWarning) == []
    assert not any(line.startswith("No MIS") for line in result.warnings)


#: The 22 NSE sessions of September 2024.
SEPTEMBER = list(default_calendar().sessions("NSE", "2024-09-01", "2024-09-30")["date"])


class DailyBuy(bt.Strategy):
    """Buys one share at every daily close while flat."""

    symbol, exchange, interval, product = "SBIN", "NSE", "D", "MIS"

    def on_bar(self, bar):
        if self.position.is_flat:
            self.buy(qty=1)


def test_a_daily_mis_run_is_warned_with_the_close_of_its_first_session():
    days = pd.DatetimeIndex([pd.Timestamp(day, tz="Asia/Kolkata") for day in SEPTEMBER])
    bars = pd.DataFrame(
        {"open": 800.0, "high": 801.0, "low": 799.0, "close": 800.0, "volume": 1000.0}, index=days
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bt.backtest(DailyBuy, data=bars, capital=100_000, costs=None, slippage=0)

    # A daily bar closes at the session's close, after the square-off: no entry window
    # would help (N5f-3).
    line = no_entry("D", NFO_WINDOW, "15:30 IST on 2024-09-02", NO_WINDOW, product="CNC")
    assert told(caught, EntryWindowWarning) == [line]


#: The NSE sessions of the five years from 2021-11-01 to 2026-10-30: 1,240, ten of them
#: special (Muhurat sessions, weekend sessions).
FIVE_YEARS = list(default_calendar().sessions("NSE", "2021-11-01", "2026-10-30")["date"])
#: Their window as the line states it: the regular sessions' default times by date (entry
#: until 15:00, and 14:50 from 2026-08-03, decision TIMES-1), the special sessions
#: counted.
FIVE_YEAR_WINDOW = (
    "09:15 to 15:00 from 2021-11-01 to 2026-07-31; 14:50 from 2026-08-03 to 2026-10-30 "
    "(entry_from to entry_until) in regular sessions and its own times in 10 special sessions"
)
#: The most a stated window may take, whatever the run's length (N5f-3).
WINDOW_CHARACTERS = 300


def test_a_daily_mis_run_over_five_years_states_its_window_in_a_bounded_form():
    days = pd.DatetimeIndex([pd.Timestamp(day, tz="Asia/Kolkata") for day in FIVE_YEARS])
    bars = pd.DataFrame(
        {"open": 800.0, "high": 801.0, "low": 799.0, "close": 800.0, "volume": 1000.0}, index=days
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bt.backtest(DailyBuy, data=bars, capital=100_000, costs=None, slippage=0)

    line = no_entry("D", FIVE_YEAR_WINDOW, "15:30 IST on 2021-11-01", NO_WINDOW, product="CNC")
    assert told(caught, EntryWindowWarning) == [line]
    assert len(FIVE_YEAR_WINDOW) < WINDOW_CHARACTERS


#: The NSE sessions from 2024-10-28 to 2024-11-05: six regular ones and the Muhurat session
#: of 2024-11-01, 18:00 to 19:00 IST, whose MIS entries run until 18:30.
MUHURAT_WEEK = list(default_calendar().sessions("NSE", "2024-10-28", "2024-11-05")["date"])


def test_a_shorter_interval_that_would_enter_only_in_a_special_session_is_not_advised():
    # Review round 1 of unit N5f, finding 2: one-minute bars close from entry_from 15:20 up
    # to before entry_until only in the Muhurat session, so they leave no entry in any
    # regular session, and the overnight product is the one way out.
    days = pd.DatetimeIndex([pd.Timestamp(day, tz="Asia/Kolkata") for day in MUHURAT_WEEK])
    bars = pd.DataFrame(
        {"open": 800.0, "high": 801.0, "low": 799.0, "close": 800.0, "volume": 1000.0}, index=days
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bt.backtest(
            DailyBuy, data=bars, capital=100_000, costs=None, slippage=0, entry_from="15:20"
        )

    window = (
        "15:20 to 15:00 (entry_from to entry_until) in regular sessions and its own times in "
        "1 special session"
    )
    line = no_entry("D", window, "15:30 IST on 2024-10-28", ONLY_OVERNIGHT, product="CNC")
    assert told(caught, EntryWindowWarning) == [line]


class SixHourly(BuyWhenFlat):
    """`BuyWhenFlat` on 6h MIS bars."""

    interval, product = "6h", "MIS"


class Hourly(BuyWhenFlat):
    """`BuyWhenFlat` on 1h MIS bars."""

    interval, product = "1h", "MIS"


def test_a_strategy_of_several_with_no_bar_to_enter_on_is_named_in_its_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bt.backtest(
            [SixHourly, Hourly],
            data=minute_bars(WEEK),
            capital=5_000_000,
            start=WEEK[0].isoformat(),
            end=WEEK[-1].isoformat(),
            costs=None,
            slippage=0,
        )

    line = no_entry("6h", NFO_WINDOW, "15:15 and 15:30 IST on 2024-09-02", NO_WINDOW)
    assert told(caught, EntryWindowWarning) == [f"SixHourly: {line}"]
