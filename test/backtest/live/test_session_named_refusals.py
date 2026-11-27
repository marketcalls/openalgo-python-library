"""What the sandbox stress session of 2026-11-27 showed a trader too little of, on the fake
OpenAlgo (the lead's ruling N5d-8): an entry refused for margin is a WARN alert the first time
in a start, a Ctrl+C names each resting GTT entry it cancels, and `positional_stops` as a dict
need not name an MIS strategy. In sandbox and broker modes.

The market is `positional_samples`': on Monday 2026-11-16 SBIN trades every 10 s at 500.00
from the start at 14:40:05 IST; a strategy's first decision comes at 14:42:01 and each later
one a minute after.

Expected values come from the scenario, never from the session's code.
"""

from __future__ import annotations

import logging

import pytest
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import MODES, CncHold, MisHold, gtt_world, gtts
from session_samples import alerts, ist
from test_session_crash_points import GttEntry

import openalgo.backtest as bt
from openalgo.backtest._live._plan_args import live_arguments
from openalgo.backtest._live._types import LOGGER_NAME
from openalgo.backtest.errors import ConfigError

#: The margin refusal's alert after its "MODE (strategy): " prefix.
MARGIN_WARNING = (
    "CncWhenFlat: its BUY order o{order} of 10 SBIN NSE was refused before it was sent: the "
    "margin the order needed was more than the free cash of its capital of Rs 1,000.00; "
    "raise capital, lower the size, or set size_caps, for example size_caps = "
    "bt.size.caps(leverage=1) for a position of at most 1x the equity. Later refusals of "
    "this start are logged only"
)


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


class CncWhenFlat(bt.Strategy):
    """Buys 10 SBIN CNC (5,000.00 rupees at 500.00) at every decision while flat."""

    symbol, exchange, interval, product = "SBIN", "NSE", "1m", "CNC"

    def on_bar(self, bar):
        if not self.position.qty:
            self.buy(10)


def world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer):
    return gtt_world(
        make_fake_openalgo, monkeypatch, tmp_path, analyzer=analyzer, trades_until=(15, 32)
    )


@MODES
def test_the_first_entry_refused_for_margin_is_a_warn_alert_and_later_ones_are_logged_only(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, analyzer
):
    # Capital 1,000.00 cannot hold 10 SBIN CNC at 500.00: each decision's buy, at 14:42:01,
    # 14:43:01 and 14:44:01, is refused for margin before it is sent.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer)
    world.stop_at(ist(14, 44, 30))

    world.run(CncWhenFlat, capital=1_000, max_daily_loss=500)

    mode = "SANDBOX" if analyzer else "LIVE"
    assert alerts(caplog, "warn") == [f"{mode} (CncWhenFlat): {MARGIN_WARNING.format(order=1)}"]
    refused = [
        record
        for record in caplog.records
        if "rejected at submission" in record.getMessage() and "margin" in record.getMessage()
    ]
    assert len(refused) == 3
    assert world.orders() == []


@MODES
def test_a_ctrl_c_names_each_resting_gtt_entry_it_cancels(
    make_fake_openalgo, monkeypatch, tmp_path, analyzer
):
    # GttEntry rests a GTT buy of 10 SBIN at 499.00 at 14:42:01; SBIN stays at 500.00, so it
    # still rests when Ctrl+C comes at 14:44: the stop cancels it, as it cancels every entry,
    # and the closing lines and the result's warnings name it.
    world = world_of(make_fake_openalgo, monkeypatch, tmp_path, analyzer)
    world.stop_at(ist(14, 44))

    outcome = world.run(GttEntry)

    ((status, units, trigger, action),) = gtts(world)
    assert (status, units, trigger, action) == ("cancelled", 10, 499.0, "BUY")
    (trigger_id,) = [gtt.trigger_id for gtt in world.fake.gtts(world.fake.mode)]
    named = (
        f"GttEntry: the stop cancels its GTT order {trigger_id} (BUY 10 SBIN NSE, trigger "
        "499.00), which rested at the broker as an entry"
    )
    assert f"Warning: {named}" in world.lines
    assert named in outcome.warnings


LIMITS = {"capital": 100_000, "max_daily_loss": 5_000}


def test_positional_stops_as_a_dict_may_leave_out_an_mis_strategy():
    arguments = live_arguments(
        [MisHold, CncHold], **LIMITS, positional_stops={"CncHold": "rearm_daily"}
    )

    assert arguments.risk["CncHold"]["positional_stops"] == "rearm_daily"
    # Given the default, which an MIS position, held no overnight, never uses.
    assert arguments.risk["MisHold"]["positional_stops"] == "gtt"


def test_positional_stops_as_a_dict_must_still_name_every_cnc_and_nrml_strategy():
    with pytest.raises(ConfigError, match=r"the dict gives none for \['CncHold'\]"):
        live_arguments([MisHold, CncHold], **LIMITS, positional_stops={"MisHold": "gtt"})
