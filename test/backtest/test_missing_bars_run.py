"""A backtest on broker bars that lack a trading day says so in `result.warnings`, on every
run until the broker serves the day (the lead's ruling N5e-2; review round 1 of unit N5e,
finding 9). The data layer's side of the rule is in `test_data_cache`.

The bars are the quick start's daily SBIN bars, served by the fake OpenAlgo as the broker
(`source="api"`), with one trading day of the built-in NSE calendar left out.
"""

import pytest
from data_fixtures.fakes import FakeClient
from test_quickstart import QUICKSTART, historify_rows

import openalgo.backtest as bt
from openalgo.backtest.calendar import default_calendar

#: The 50th NSE session from the quick start's START: a trading day by the holiday list.
LEFT_OUT = list(default_calendar().sessions("NSE", QUICKSTART.START, QUICKSTART.END)["date"])[49]
LINE = (
    f"NSE:SBIN D: the broker returned no bars for 1 trading day, {LEFT_OUT}; it is not "
    "recorded in the cache and is asked for again on the next load"
)


class Idle(bt.Strategy):
    """The quick start's instrument with no indicator, so the run needs no history."""

    symbol, exchange, interval = QUICKSTART.EmaCross.symbol, "NSE", "D"

    def on_bar(self, bar):
        pass


@pytest.fixture
def broker(tmp_path, monkeypatch):
    """The fake OpenAlgo serving the bars without `LEFT_OUT` as the broker, with the local
    bars cache in a temporary folder."""
    monkeypatch.setenv("OPENALGO_BT_CACHE", str(tmp_path))
    bars = QUICKSTART.daily_bars()
    kept = bars[[stamp.date() != LEFT_OUT for stamp in bars.index]]
    return FakeClient(api={("SBIN", "NSE", "D"): historify_rows(kept)})


def run(client) -> bt.Result:
    return bt.backtest(
        Idle,
        client,
        start=QUICKSTART.START,
        end=QUICKSTART.END,
        capital=QUICKSTART.CAPITAL,
        source="api",
    )


def test_a_run_names_the_trading_day_the_broker_returned_no_bars_for(broker):
    assert LINE in run(broker).warnings


def test_the_next_run_asks_for_the_day_again_and_names_it_again(broker):
    run(broker)
    broker.calls.clear()

    again = run(broker)

    assert ("api", "D", str(LEFT_OUT), str(LEFT_OUT)) in broker.history_calls("api")
    assert LINE in again.warnings
