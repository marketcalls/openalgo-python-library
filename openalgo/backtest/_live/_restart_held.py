"""A start's read of the books that shows a CNC or NRML leg holding exactly the units the
session holds on it, given to the GTT follower as the reference of the leg's GTTs that have
none (20-positional-live 3.1 "Unanswered calls", 3.3, 4.2 step 5; the lead's ruling N5d-9,
the review of unit N5d, round 3).

A GTT a restart takes back from the journal has no reference from before its place when
the process ended right after its place was sent (the entry's fill is always less than a
second old then, so no settled read of the leg came between), or when no settled read was
saved since it rested (a crash a few seconds after a fill). Without one, its place under
way is never placed again, and its going from a book of active GTTs only cannot be told
from a fire: entries locked, the leg left with no stop. The start's own read can tell it:
the leg's units at the broker are exactly the session's (its journal position, or what its
day-close record carries), so no GTT of the leg had sold or bought units by a fill of its
child when the read was made, and the leg's units from that read on say whether one fires
later, as a reference from before its place says it (`_gtt_units`).

`leg_held` gives the read (`_gtt_types.LegHeld`) for a strategy alone on its instrument
whose start resumes it in agreement (`_restart_books.LegStart`) with the broker's units
equal to its journal position, not one-sided: a CNC leg with units of the user's own beside
it, or a leg in any other state, gives none, and its GTTs are judged as before. The
follower takes it only while the session's own fills on the leg are still what they were
at the read (`GttFollower.held_at_start`).

Quantities are signed whole units, times UTC nanoseconds. Run by the main thread at the
start.
"""

from __future__ import annotations

from ._gtt_types import LegHeld
from ._reconcile_rules import Kind, RestartKind
from ._restart_books import LegStart
from ._session_trader import Trader
from ._stops_gtt import overnight


def leg_held(trader: Trader, leg: LegStart, read_ns: int) -> LegHeld | None:
    """The start's read of `trader`'s leg, begun at `read_ns` (UTC ns), when it shows the
    leg holding exactly the session's units (module docstring); None otherwise."""
    if not overnight(trader) or leg.group is not None or leg.books.units is None:
        return None
    if leg.restart is not RestartKind.RESUME or leg.kind is not Kind.AGREE:
        return None
    if leg.books.units != leg.journal_units:
        return None
    return LegHeld((trader.symbol, trader.exchange, trader.product), leg.journal_units, read_ns)


__all__ = ["leg_held"]
