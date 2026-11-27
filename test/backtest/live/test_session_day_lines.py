"""What a trader read wrongly in the sandbox on 2026-11-27, said plainly, on the fake OpenAlgo
(the lead's ruling N5d-4): the start's rearm_daily warning names the strategies it is about,
the daily summary gives the realized gross P&L beside the closed trades and the open
positions' marked P&L on its own line, and a restart's line says how the start before it
ended. In sandbox and broker modes.

The market is `positional_samples`': on Monday 2026-11-16 SBIN (and INFY where a test trades
it) trades every 10 s at the script's price, 500.00 unless a test moves it, from the start
at 14:40:05 IST. A strategy's first decision comes at 14:42:01 and each later one a minute
after; a MARKET order fills at once at the last trade's price.

Expected values are worked by hand from the scenario's prices, never from the session's
code.
"""

from __future__ import annotations

import logging

import pytest
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import MODES, CncHold, gtt_world
from rearm_samples import SENTENCE
from restart_samples import crash_at, crashing, restart, run_to_crash
from session_samples import ist
from stops_samples import at_price
from test_session_positional_restart import CncKept

import openalgo.backtest as bt
from openalgo.backtest._live._alerts_summary import summary_text
from openalgo.backtest._live._types import LOGGER_NAME

#: The restart's line after a first start the process ended, and after one Ctrl+C stopped.
ENDED_UNSTOPPED = (
    "Restarted: start 2 of the day; start 1 ended without its safe stop: no stop or close was "
    "recorded (the process ended, or the start was refused before it traded)"
)
STOPPED_BY_CTRL_C = "Restarted: start 2 of the day; start 1 was stopped by Ctrl+C"


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


class InfyHold(CncHold):
    """CncHold on INFY."""

    symbol = "INFY"


class InAndOut(bt.Strategy):
    """10 SBIN CNC: bought at its first decision, sold at its third, bought again at its
    fourth and held."""

    symbol, exchange, interval, product = "SBIN", "NSE", "1m", "CNC"

    def init(self):
        self.calls = 0

    def on_bar(self, bar):
        self.calls += 1
        if self.calls in (1, 4):
            self.buy(10)
        elif self.calls == 3:
            self.exit()


def world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, **options):
    world = gtt_world(
        make_fake_openalgo,
        monkeypatch,
        tmp_path,
        analyzer=analyzer,
        trades_until=(15, 32),
        **options,
    )
    world.trace.waive("protected", "a restart: the earlier start's windows are its own")
    world.trace.waive("books agree", "a restart: the earlier start's reads are its own")
    return world


@MODES
def test_the_rearm_daily_warning_names_its_strategies_and_not_those_held_by_a_stop_gtt(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer, symbols=("SBIN", "INFY"))
    world.stop_at(ist(14, 44))
    stops = {"CncHold": "gtt", "InfyHold": "rearm_daily"}

    outcome = world.run([CncHold, InfyHold], positional_stops=stops)

    named = f'InfyHold (INFY NSE CNC), positional_stops="rearm_daily": {SENTENCE}'
    assert f"Warning: {named}" in world.lines
    assert named in outcome.warnings
    # The start's warning and the close's WARN alert name InfyHold only.
    warned = [line for line in world.lines if SENTENCE in line]
    assert len(warned) == 2
    assert all("InfyHold" in line and "CncHold" not in line for line in warned)


@MODES
def test_the_summary_gives_the_realized_pnl_by_the_trades_and_the_open_pnl_on_its_own_line(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    # Bought 10 at 500.00 (14:42:01); SBIN at 499.87 from 14:43:30, sold there (14:44:01)
    # and bought again there (14:45:01); SBIN at 510.00 from 14:45:30, the stop at 14:47.
    # Realized: (499.87 - 500.00) x 10 = -1.30. Open, marked at 510.00:
    # (510.00 - 499.87) x 10 = 101.30. The engine's gross P&L is their sum, 100.00.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer)
    at_price(world, ist(14, 43, 30), 499.87)
    at_price(world, ist(14, 45, 30), 510.0)
    world.stop_at(ist(14, 47))

    outcome = world.run(InAndOut)

    summary = outcome.summary
    assert summary.closed_trades == 1
    assert summary.realized_pnl == pytest.approx(-1.30)
    assert summary.open_pnl == pytest.approx(101.30)
    assert summary.gross_pnl == pytest.approx(100.00)
    lines = summary_text(summary).splitlines()
    assert "Trades      : 1 closed, realized gross P&L Rs -1.30" in lines
    assert "Open P&L    : Rs 101.30, the positions still open, marked at their last price" in lines
    net = f"Rs {summary.gross_pnl - summary.charges:,.2f}"
    assert f"Net P&L     : {net} (realized and open, less the charges)" in lines


@MODES
def test_a_restart_after_a_ctrl_c_says_the_start_before_it_was_stopped_by_ctrl_c(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer)
    world.stop_at(ist(14, 44))
    world.run(CncKept)

    restart(world, CncKept, stop_ns=ist(14, 47))

    assert STOPPED_BY_CTRL_C in world.lines
    assert ENDED_UNSTOPPED not in world.lines


@MODES
def test_a_restart_after_the_process_ended_says_the_start_before_it_had_no_safe_stop(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer)
    crashing(monkeypatch)
    crash_at(world, ist(14, 44))
    run_to_crash(world, CncKept)

    restart(world, CncKept, stop_ns=ist(14, 47))

    assert ENDED_UNSTOPPED in world.lines
    assert STOPPED_BY_CTRL_C not in world.lines
