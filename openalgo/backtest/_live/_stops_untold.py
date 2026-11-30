"""What a CNC or NRML leg whose stop GTT is not confirmed asks of the operator, by the units
the account held at the last read (the lead's ruling 10 of 2026-11-30; the sandbox run of
2026-11-30, item 2): the words of the safe stop's lines, the close's ERROR, the Carried line,
the alerts and the result's position notes (`_stops_report.left_open`, `_carry_close`,
`_session_carry`).

A stop GTT is asked for only for units the account holds: a GTT for more would sell beyond
them when it fires, and for an NRML leg open a position the other way. So:

- the last read agreed with the engine (`StopsSupervisor.broker_units` None): the leg's
  units, as before (`_stops_gtt.CHECK_THEN_PLACE`);
- the account held fewer units of the leg on its side: a stop GTT for those units only
  (`place_by_hand`);
- the account held none of it, or the other side: the leg is flat at the broker, so no stop
  is needed, and the operator checks the order book for what still works (`FLAT_NO_STOP`,
  for that leg's every note: `check_by_hand`).

An instrument several strategies of the session trade is read as their net, which is no one
leg's units: its words stay as they were. Quantities are signed whole units. Used by the
loop only.
"""

from __future__ import annotations

from typing import Any

from ._broker_units import strategy_units
from ._stops_gtt import CHECK_THEN_PLACE, PLACE_GTT_BY_HAND, stop_gtt

#: What a leg the account held none of at the last read asks of the operator.
FLAT_NO_STOP = (
    "the leg is flat at the broker, so no stop is needed: check the order book, cancelling "
    "what still works"
)
#: What a leg whose stop is not confirmed asks for, the operator to check the books first,
#: when the account held fewer units than the leg.
PLACE_FOR_HELD = (
    "check the order book and the position, then place a stop GTT in OpenAlgo by hand for "
    "the {held} units the account holds, never more, before the next open"
)


def account_units(stops: Any, trader: Any) -> int | None:
    """The units of `trader`'s leg the account held on the leg's side at the last read
    while they differed from the engine's, at most the leg's (`stops` is the
    `stops.StopsSupervisor`): None when the last read agreed with the engine or the
    instrument is shared (module docstring)."""
    broker = stops.broker_units(trader)
    if broker is None or stops.shared(trader):
        return None
    units = round(trader.open_units())
    held = strategy_units(trader.product, units, broker)
    if held is None or held * units <= 0:
        return 0
    return min(abs(held), abs(units))


def place_by_hand(stops: Any, trader: Any, *, check_first: bool = True) -> str:
    """What a leg whose stop GTT is not confirmed asks of the operator (module docstring):
    `CHECK_THEN_PLACE` (or `PLACE_GTT_BY_HAND` when the caller's words send the operator to
    the books already, `check_first` False) for the leg's units, a stop GTT for the units the
    account held, or `FLAT_NO_STOP`."""
    held = account_units(stops, trader)
    if held is None or held >= abs(round(trader.open_units())):
        return CHECK_THEN_PLACE if check_first else PLACE_GTT_BY_HAND
    if held == 0:
        return FLAT_NO_STOP
    return PLACE_FOR_HELD.format(held=held)


def check_by_hand(stops: Any, trader: Any, words: str) -> str:
    """`words`, the advice of a leg whose note sends the operator to the order book, but
    `FLAT_NO_STOP` for a leg whose stop is a GTT that the account held none of at the last
    read (module docstring)."""
    if stop_gtt(trader) and account_units(stops, trader) == 0:
        return FLAT_NO_STOP
    return words


__all__ = ["FLAT_NO_STOP", "PLACE_FOR_HELD", "account_units", "check_by_hand", "place_by_hand"]
