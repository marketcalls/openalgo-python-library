"""A same-day restart that passes a strategy another capital than its earlier start of the
day, on the fake OpenAlgo (the lead's ruling N5d-7): refused before anything is opened or
sent, as a carry's capital is, naming the strategy, the capital its earlier start used and
the one to pass (its entry of the dict when `capital=` is a dict), in sandbox and broker
modes.

The market is `positional_samples`': on Monday 2026-11-16 SBIN trades every 10 s at 500.00.
The first start runs with capital=100000 (the rig's) from 14:40:05 IST and is stopped
(Ctrl+C) at 14:46; the restart comes at 14:47.

Expected values come from the scenario, never from the session's code.
"""

from __future__ import annotations

import pytest
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import MODES, gtt_world
from restart_samples import restart
from session_samples import NS, ist
from test_session_positional_restart import CncKept

import openalgo.backtest as bt
from openalgo.backtest.errors import PreflightError

RESTART_AT = ist(14, 47)
#: Every call a start makes once it opens the order worker: none may come.
OPENED = (
    "placeorder",
    "placegttorder",
    "positionbook",
    "orderbook",
    "tradebook",
    "holdings",
    "gttorderbook",
)


class Idle(bt.Strategy):
    """An MIS strategy on SBIN that never trades: flat all day."""

    symbol, exchange, interval = "SBIN", "NSE", "1m"

    def on_bar(self, bar):
        return None


def stopped_at_14_46(make_fake_openalgo, monkeypatch, tmp_path, analyzer, strategy):
    world = gtt_world(
        make_fake_openalgo, monkeypatch, tmp_path, analyzer=analyzer, trades_until=(15, 32)
    )
    world.trace.waive("protected", "a restart: the earlier start's windows are its own")
    world.trace.waive("books agree", "a restart: the earlier start's reads are its own")
    world.stop_at(ist(14, 46))
    world.run(strategy)
    world.script.sleep((RESTART_AT - world.fake.clock.now()) / NS)
    return world


def calls_since_restart(world):
    return [e.what for e in world.fake.log.calls() if e.ts_ns >= RESTART_AT and e.what in OPENED]


@MODES
def test_a_restart_with_another_capital_is_refused_before_anything_is_opened(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    world = stopped_at_14_46(make_fake_openalgo, monkeypatch, tmp_path, analyzer, CncKept)

    with pytest.raises(PreflightError) as refused:
        restart(world, CncKept, capital=300_000)

    assert refused.value.failures == (
        "CncKept: its earlier start today (2026-11-16) used capital=100000, and this start "
        "passes capital=300000: a restart continues a strategy's day only with the capital it "
        "started the day with, so start it with capital=100000",
    )
    assert calls_since_restart(world) == []


@MODES
def test_a_flat_strategy_restarted_with_another_capital_by_name_is_told_its_entry_to_pass(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    world = stopped_at_14_46(make_fake_openalgo, monkeypatch, tmp_path, analyzer, Idle)

    with pytest.raises(PreflightError) as refused:
        restart(world, Idle, capital={"Idle": 300_000})

    assert refused.value.failures == (
        "Idle: its earlier start today (2026-11-16) used capital=100000, and this start "
        "passes capital=300000: a restart continues a strategy's day only with the capital it "
        'started the day with, so start it with "Idle": 100000 in the capital= dict',
    )
    assert calls_since_restart(world) == []


@MODES
def test_a_restart_with_the_same_capital_is_not_refused(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    world = stopped_at_14_46(make_fake_openalgo, monkeypatch, tmp_path, analyzer, Idle)

    outcome = restart(world, Idle, capital={"Idle": 100_000}, stop_ns=ist(14, 48))

    assert outcome.stopped_by == "ctrl_c"
