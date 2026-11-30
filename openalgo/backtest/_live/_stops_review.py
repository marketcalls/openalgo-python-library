"""Each leg's unprotected window, reviewed after the loop hands its commands over (16-session-
design 4.2; the stops supervisor's step E, `stops.StopsSupervisor.review`), split from the
supervisor so each module keeps one job.

A leg holding units is guarded when it has a stop rule the session follows: a stop order,
a stop GTT, a stop GTT the reconciler's exit guard holds back (`_stops_cover.gtt_held_back`),
or a `positional_stops="rearm_daily"` day stop not placed yet. A leg that is not is warned
of once (`_stops_cover.warn_once`). A guarded leg's units beyond what its confirmed stop
covers (`StopsSupervisor.covered`) are uncovered: that count leaves out a stop GTT no line
calls confirmed (`_stops_gtt.gtt_untold`: one a restart could not tell, or one the follower
last found gone; the review of unit N5d, round 4, and the lead's ruling 2 of 2026-11-30),
so its units are uncovered once, never twice (round 7, finding 4); the window is noted with
its untold reason (`_stops_cover.reason_of`). A leg of a stop GTT whose account held fewer
units at the last read than the engine counts has no more uncovered than the account holds
(`_stops_untold.account_units`; the lead's ruling 11 of 2026-11-30): units the account no
longer holds need no stop, and none is placed for them. A rearm_daily leg has no day stop
while the market is closed (`_session_rearm`). Times are UTC nanoseconds, quantities units.
Used by the loop only.
"""

from __future__ import annotations

from typing import Any

from ._session_rearm import market_closed, rearm_daily, rearm_guarded
from ._session_trader import Trader
from ._stops_alerts import instrument_held_by
from ._stops_cover import MARKET_CLOSED, gtt_held_back, reason_of, warn_once
from ._stops_gtt import gtt_guarded, gtt_untold, stop_gtt
from ._stops_untold import account_units


def review_leg(
    stops: Any,
    session: Any,
    trader: Trader,
    span: tuple[int, int],
    now_ns: int,
    warned: set[str],
) -> None:
    """Review `trader`'s window for `stops`, the `stops.StopsSupervisor` of `session` (the
    `_session_loop.Session`), after the news received from `span[0]` to `span[1]` (UTC
    ns), at `now_ns`; `warned` are the strategies warned once already of a leg with no stop
    (module docstring)."""
    leg = stops.leg(trader)
    units = round(abs(trader.open_units()))
    # An entry the order book cannot tell apart: its units count whatever the rules.
    unsure = abs(leg.ambiguous_entry_units())
    key = (trader.name, trader.symbol, trader.exchange)
    held_back = gtt_held_back(trader, session.reconcile.guard.guards(trader.name))
    guarded = (
        leg.guarded
        or (stop_gtt(trader) and gtt_guarded(trader))
        # Held back by the exit guard, or a rearm_daily leg's day stop not placed yet.
        or held_back
        or rearm_guarded(trader)
    )
    if units == 0 and not leg.unbound_add_units and not unsure:
        leg.flat()
        stops.windows.note(key, 0, "", span)
        return
    if not guarded and not unsure:
        warn_once(session, warned, trader, units, held_back=False)
        stops.windows.note(key, 0, "", span)
        return
    if held_back:
        warn_once(session, warned, trader, units, held_back=True)
    untold_reason = gtt_untold(trader)[1]
    uncovered = units + leg.unbound_add_units + unsure - stops.covered(trader)
    held = account_units(stops, trader) if stop_gtt(trader) else None
    if held is not None:
        uncovered = min(uncovered, held)
    stop = leg.orders.get(leg.stop) if leg.stop is not None else None
    reason = reason_of(
        leg,
        held_cancel=stop is not None and stops.held.held_cancel(trader, stop.kernel_order),
        retries=session.exits.owns(trader.name),
        held_by_other=instrument_held_by(session, stops, trader) is not None,
        closing_rejected=session.margin.unprotected_reason(trader),
        gtt_asked=stop_gtt(trader) and gtt_guarded(trader),
        gtt_held=held_back,
        gtt_untold=untold_reason,
    )
    if rearm_daily(trader) and market_closed(trader, now_ns):
        reason = MARKET_CLOSED
    opened = stops.windows.note(key, uncovered, reason, span)
    if opened is not None:
        session.event("unprotected", strategy=trader.name, units=opened.units, reason=opened.reason)


__all__ = ["review_leg"]
