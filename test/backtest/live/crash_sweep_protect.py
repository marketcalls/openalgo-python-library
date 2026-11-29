"""The crash sweep's checks of what protects a leg after a continuation (`crash_sweep.check`;
the review of unit N5d, round 3, finding 4): the session invariant "protected" is waived
for the crashed first run only, whose windows end with the process, never for the
continuation, which these checks judge at its end over the fake's books.

- **One stop at the broker for the units held** (`one_stop_for_the_units`): when the account
  holds units of the leg (on the fake: its holdings and position for CNC), exactly one stop
  of the strategy rests at the broker for exactly those units: an active SELL GTT, or under
  `positional_stops="rearm_daily"` the day stop order (SELL, trigger pending). With the leg
  flat, none rests for it (`crash_sweep._one_stop_gtt` and the session invariants judge the
  rest).
- **No stop called confirmed that the broker does not hold** (`no_stop_falsely_confirmed`):
  a position of the outcome whose stop is confirmed has one resting at the broker for no
  more units than it holds; and no line the continuation printed, nor any alert it sent,
  calls a stop GTT confirmed at the broker that it names by no trigger ID (a place never
  answered), or by the trigger ID of a GTT the broker had ended before the continuation
  began.
- **The time without a stop counted** (`unprotected_counted`; the review of unit N5d, round 4,
  finding 2): when the account holds units of the leg at the continuation's end with no one
  stop at the broker for exactly them, the result's unprotected table has a window of the
  strategy that lasts to the end (open, or closed within `ENDS_WITH_RUN_S` of it), so the
  summary's Unprotected seconds count that time, whatever stop the session holds back on.

Quantities are whole units, times UTC nanoseconds on the fake's clock.
"""

from __future__ import annotations

import re
from typing import Any

#: The words a line calls a stop GTT confirmed by (`_stops_gtt.gtt_words`).
CONFIRMED = re.compile(r"stop GTT (?:(?!not )(\S+) )?confirmed at the broker")
#: Seconds before the continuation's end within which a window closed still lasts to it:
#: the safe stop and the close read the books after the run's last step.
ENDS_WITH_RUN_S = 10
#: Nanoseconds per second on the fake's clock.
_NS = 1_000_000_000


def one_stop_for_the_units(sweep: Any, held: int) -> list[str]:
    """One stop at the broker for the units held (module docstring), `held` the leg's units
    at the fake at the continuation's end."""
    if held <= 0:
        return []
    fake, name = sweep.world.fake, sweep.strategy.__name__
    if dict(sweep.scenario.options).get("positional_stops") == "rearm_daily":
        stops = [
            (order.order_id, order.quantity)
            for order in fake.orders(fake.mode)
            if order.strategy == name
            and order.action == "SELL"
            and order.status == "trigger pending"
        ]
    else:
        stops = [
            (gtt.trigger_id, gtt.quantity)
            for gtt in fake.gtts(fake.mode)
            if gtt.active and gtt.strategy == name and gtt.action == "SELL"
        ]
    if [units for _, units in stops] == [held]:
        return []
    return [f"the account holds {held} units and the stops at the broker are {stops}"]


def no_stop_falsely_confirmed(sweep: Any, outcome: Any, lines: list[str]) -> list[str]:
    """No stop called confirmed that the broker does not hold (module docstring); `lines`
    are those the continuation printed and the texts of the alerts it sent."""
    fake, name = sweep.world.fake, sweep.strategy.__name__
    gtts = {gtt.trigger_id: gtt for gtt in fake.gtts(fake.mode)}
    resting = [g.quantity for g in gtts.values() if g.active and g.strategy == name]
    resting += [
        order.quantity
        for order in fake.orders(fake.mode)
        if order.strategy == name and order.status == "trigger pending"
    ]
    broken = []
    for position in outcome.open_positions:
        units = round(abs(position.units))
        held = any(0 < each <= units for each in resting)
        if position.strategy == name and position.stop_confirmed and not held:
            broken.append(f"{position} has its stop confirmed, and none rests at the broker")
    began = sweep.continued_ns
    for line in lines:
        for found in CONFIRMED.finditer(line):
            trigger_id = found.group(1)
            gtt = gtts.get(trigger_id or "")
            if trigger_id is None:
                broken.append(f"a line calls a stop GTT with no trigger ID confirmed: {line}")
            elif gtt is not None and not gtt.active and (gtt.updated_ns or 0) < began:
                broken.append(f"a line calls GTT {trigger_id} confirmed, ended before: {line}")
    return broken


def unprotected_counted(sweep: Any, outcome: Any, held: int) -> list[str]:
    """The time without a stop counted (module docstring), `held` the leg's units at the
    fake at the continuation's end."""
    if held <= 0 or not one_stop_for_the_units(sweep, held):
        return []
    name, end_ns = sweep.strategy.__name__, sweep.world.fake.clock.now()
    windows = [w for w in outcome.unprotected if w.strategy == name]
    lasting = [w for w in windows if w.to_ns is None or end_ns - w.to_ns <= ENDS_WITH_RUN_S * _NS]
    if lasting:
        return []
    return [
        f"the account holds {held} units with no stop at the broker for them, and the "
        f"result's unprotected windows of {name} end before the run: {windows}"
    ]


__all__ = [
    "CONFIRMED",
    "ENDS_WITH_RUN_S",
    "no_stop_falsely_confirmed",
    "one_stop_for_the_units",
    "unprotected_counted",
]
