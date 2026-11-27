"""The exit guard's rules for a CNC or NRML leg's GTT calls while the leg awaits a read and
is not guarded (`_reconcile_guard_gtt.gtt_holds`; the review of unit N5d, round 2): a
restart that cannot tell yet whether the account holds the units the engine takes on (a
fill applied after the start's read, a GTT entry found fired or gone) holds a stop GTT's
place, and a modify for more units than rest, until the read compares the leg; a trail or a
cut of a resting stop GTT goes. Guarded, the room decides (the broker's units, as before).

The stand-in leg is long `ENGINE_UNITS` SBIN in CNC; its stop GTT (kernel GTT `GTT_ID`)
rests for `RESTING_UNITS`. Expected values come from the rules.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from openalgo.backtest._live._gtt_types import Direction, GttAction, GttRequest
from openalgo.backtest._live._reconcile_guard_gtt import gtt_holds
from openalgo.backtest._live._types import Purpose
from openalgo.backtest._live._venue_requests import Priority

ENGINE_UNITS = 10
RESTING_UNITS = 10
GTT_ID = 1


class Leg:
    """A strategy's engine as `gtt_holds` reads it: its units and its stop GTT's view."""

    name = "S"

    def __init__(self) -> None:
        view = {"state": "Active", "quantity_units": float(RESTING_UNITS)}
        self.engine = SimpleNamespace(gtt=lambda gtt_id: view)

    def open_units(self) -> float:
        return float(ENGINE_UNITS)


#: The journal's GTT a modify or cancel of the stop GTT is of.
SEQ = 7


def stop_gtt(action: GttAction, units: int, trigger: float = 497.0) -> GttRequest:
    """A call of the leg's stop GTT: SELL `units` triggered at `trigger` rupees (a modify or
    cancel of journal GTT `SEQ`)."""
    return GttRequest(
        1,
        action,
        Purpose.STOP,
        "S",
        GTT_ID,
        "SBIN",
        "NSE",
        "CNC",
        "SELL",
        trigger,
        trigger - 5.0,
        units,
        Direction.BELOW,
        Priority.PROTECT,
        seq=None if action is GttAction.PLACE else SEQ,
    )


@pytest.mark.parametrize(
    ("request_", "held"),
    [
        (stop_gtt(GttAction.PLACE, ENGINE_UNITS), True),
        (stop_gtt(GttAction.MODIFY, ENGINE_UNITS + 5), True),
        (stop_gtt(GttAction.MODIFY, ENGINE_UNITS, trigger=499.0), False),
        (stop_gtt(GttAction.MODIFY, ENGINE_UNITS - 5), False),
        (stop_gtt(GttAction.CANCEL, ENGINE_UNITS), True),
    ],
    ids=[
        "a place",
        "a modify for more units than rest",
        "a trail",
        "a cut",
        "the cancel while the engine holds the leg",
    ],
)
def test_while_a_leg_awaits_a_read_the_guard_holds_a_stop_gtt_place_or_raise(request_, held):
    assert gtt_holds(Leg(), request_, awaiting=True, broker=None, hold_all=False) is held


def test_a_leg_neither_guarded_nor_awaiting_holds_no_stop_gtt_call():
    request_ = stop_gtt(GttAction.PLACE, ENGINE_UNITS)
    assert gtt_holds(Leg(), request_, awaiting=False, broker=None, hold_all=False) is False


@pytest.mark.parametrize(("broker", "held"), [(ENGINE_UNITS, False), (0, True)])
def test_a_guarded_leg_holds_a_stop_gtt_place_only_beyond_the_brokers_units(broker, held):
    request_ = stop_gtt(GttAction.PLACE, ENGINE_UNITS)
    assert gtt_holds(Leg(), request_, awaiting=True, broker=broker, hold_all=False) is held
