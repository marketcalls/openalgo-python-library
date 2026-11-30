"""A CNC leg sold by hand whose stop GTT the broker removed with the position, on the fake
OpenAlgo (the lead's ruling N5d-8 (d), seen in the sandbox on 2026-11-27 at 14:23): the
session takes the sale as the leg's exit and asks the stop GTT's cancel, which the broker
refuses (the GTT is gone), and the follower then finds the GTT ended outside the session.
The leg is flat, so nothing is placed and nothing exited, and the words say so: the GTT
ended with the position, never "the engine places it again".

The market and the strategy are `positional_samples`': `CncHold` buys 10 SBIN CNC at 500.00
at 14:42:01 IST with its stop GTT at 497.00 (the child's limit 492.00); at 14:43 another
client sells the 10 at market in two orders of 5 (neither is for the GTT's units, so a
book of active GTTs never takes one for its child: the follower judges the GTT gone by the
leg's units); the broker removes the GTT as the session's cancel reaches it; Ctrl+C at
14:46. In sandbox and broker modes, on both GTT book shapes.
"""

from __future__ import annotations

import logging

import pytest
from fake_openalgo import rest as rest_module
from fake_openalgo.fixtures import *  # noqa: F403
from positional_samples import BOOKS, MODES, STOP_AT, CncHold, calls, gtt_world, gtts
from session_samples import alerts, ist

from openalgo.backtest._live._types import LOGGER_NAME

#: One of the two sales by hand of 5 of the leg's 10 units.
SALE = {
    "strategy": "manual",
    "symbol": "SBIN",
    "action": "SELL",
    "exchange": "NSE",
    "price_type": "MARKET",
    "product": "CNC",
    "quantity": 5,
}


@pytest.fixture(autouse=True)
def _logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def removed_at_the_cancel(world, monkeypatch):
    """The broker removes the GTT as the session's cancel reaches it, so the cancel finds
    no active GTT and is refused."""
    cancel = rest_module.ROUTES["cancelgttorder"]

    def removed_first(venue, payload):
        world.fake.set_gtt_status(str(payload["trigger_id"]), "cancelled")
        return cancel(venue, payload)

    monkeypatch.setitem(rest_module.ROUTES, "cancelgttorder", removed_first)


def sold_by_hand(world):
    other = world.fake.client()
    other.placeorder(**SALE)
    other.placeorder(**SALE)


@BOOKS
@MODES
def test_a_stop_gtt_removed_with_a_position_sold_by_hand_is_named_ended_with_it(
    make_fake_openalgo, monkeypatch, tmp_path, caplog, history, analyzer
):
    world = gtt_world(make_fake_openalgo, monkeypatch, tmp_path, history=history, analyzer=analyzer)
    if not history:
        world.fake.sandbox_gtt_book_active_only()
    world.script.at(ist(14, 43), lambda: sold_by_hand(world))
    removed_at_the_cancel(world, monkeypatch)
    world.stop_at(STOP_AT)

    outcome = world.run(CncHold)

    (trigger_id,) = [gtt.trigger_id for gtt in world.fake.gtts(world.fake.mode)]
    assert [c.what for c in calls(world, "placegttorder", "cancelgttorder")] == [
        "placegttorder",
        "cancelgttorder",
    ]
    assert gtts(world) == [("cancelled", 10, 497.0, "SELL")]
    assert (outcome.open_positions, world.fake.position("SBIN", "NSE")) == ((), 0)
    assert [o.quantity for o in world.orders() if o.action == "SELL"] == [5, 5]
    rejects = [a.split(": ", 1)[1] for a in alerts(caplog, "reject") if trigger_id in a]
    assert rejects == [
        f"CncHold: stop GTT {trigger_id} of SBIN NSE ended at the broker with no request from "
        "the session (ended_outside): its position was closed already, so the GTT ended with "
        "it and nothing is placed"
    ]
