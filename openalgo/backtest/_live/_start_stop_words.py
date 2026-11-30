"""How a start line names a resumed or continued leg's stop (the banner's `_carry_lines` and
`_session_restore.restart_lines`; the lead's ruling 12 of 2026-11-30; the sandbox run of
2026-11-30, item 4), split from the stop's words of the alerts and notes
(`_stops_report.stop_words`), which these build on.

- **A stop GTT that fired before the start with its child working** (the start's read found
  it fired and the follower bound its child, which the kernel follows): the line names the
  fire and the child, "its stop GTT 261116000001 fired; its child order 261117000000003 is
  working and is followed", never "no stop at the broker".
- **A stop GTT whose terms the start's read found other than the session's** (the follower's
  OTHER_TERMS finding: the trader modified it by hand, say): the line never calls it
  confirmed at the broker, whose terms are not the ones it would name.
- Anything else: the stop's words as the alerts give them.

Quantities are whole units. Used by the loop only.
"""

from __future__ import annotations

from typing import Any

from ._gtt_types import GttEvent
from ._stops_gtt import stop_gtt, stop_gtts
from ._stops_report import stop_words

#: The kernel's state of a GTT that fired with its child working (the binding's
#: `GTT_STATES`).
_FIRED_CHILD_WORKING = "Triggered"


def start_stop_words(stops: Any, trader: Any) -> str:
    """The stop of `trader`'s leg in a start line's words (module docstring); `stops` is the
    `stops.StopsSupervisor`."""
    if not stop_gtt(trader) or trader.gtts is None:
        return stop_words(stops, trader)
    child_of = {kernel_order: order_id for order_id, kernel_order in trader.venue.bound().items()}
    working = set(trader.working())
    for gtt in reversed(stop_gtts(trader)):
        known = trader.gtts.gtt(int(gtt["gtt_id"]))
        if known is None:
            continue
        name = f"stop GTT {known.trigger_id}" if known.trigger_id else "stop GTT"
        child = known.child
        if gtt["state"] == _FIRED_CHILD_WORKING and child in working and child in child_of:
            return f"its {name} fired; its child order {child_of[child]} is working and is followed"
        if known.finding is GttEvent.OTHER_TERMS:
            return (
                f"{name} not confirmed at the broker: the start's read of the GTT book found "
                "other terms than the session's"
            )
    return stop_words(stops, trader)


__all__ = ["start_stop_words"]
