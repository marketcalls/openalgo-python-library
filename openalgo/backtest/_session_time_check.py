"""An intraday time given to a run falls inside the exchange's regular sessions (the lead's
ruling N5f-5).

`entry_from`, `entry_until` and `square_off` are clock times that apply in every session
(`_intraday_assumptions`). Before a regular session's open or after its close no rule of the
engine gives one a meaning: an `entry_until` after the close let a daily MIS strategy enter
at each close, fill at the next session's open and be closed at that session's last close,
unannounced; a `square_off` after the close never fires, so each position waits for the exit
at the session's last close; an `entry_from` before the open acts as the open. So a run
refuses one before it loads any data, whatever its product (the times also govern MIS
orders a CNC or NRML strategy places), with the session's hours and the times every regular
session of the run takes. A time at the open or at the close is inside. A special session (a
Muhurat or a weekend session) has hours of its own, and a given time applies to it as it
falls, as before.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._calendar_convert import clock, to_day, to_seconds
from ._calendar_types import REGULAR_SESSION
from ._intraday_assumptions import TIMES
from ._layout import NANOS_PER_SECOND
from ._run_plan import RunPlan
from .data._sessions import day_start_ns
from .errors import ConfigError


def _seconds_of_day(sessions: pd.DataFrame, column: str) -> np.ndarray:
    """The `column` instant ("open" or "close") of each session, as seconds after its IST
    midnight (a close at midnight is 24:00, not 00:00)."""
    midnights = day_start_ns(np.array([to_day(day) for day in sessions["date"]], dtype=np.int64))
    return (sessions[column].to_numpy(np.int64) - midnights) // NANOS_PER_SECOND


def check_session_times(plan: RunPlan, calendar: Any) -> None:
    """Raise ConfigError for an `entry_from`, `entry_until` or `square_off` of `plan` (a
    given IST clock time) before the open or after the close of a regular session of the
    run on `calendar` (module docstring), naming the first such session, its hours and the
    times every regular session of the run takes."""
    given = {name: getattr(plan, name) for name in TIMES if getattr(plan, name) is not None}
    if not given:
        return
    sessions = calendar.sessions(plan.exchange, plan.start, plan.end)
    regular = sessions[sessions["kind"] == REGULAR_SESSION].reset_index(drop=True)
    if regular.empty:
        return
    opens, closes = _seconds_of_day(regular, "open"), _seconds_of_day(regular, "close")
    for name, value in given.items():
        at = to_seconds(value, what=name)
        outside = (at < opens) | (at > closes)
        if not outside.any():
            continue
        first = int(np.argmax(outside))
        where = "before the open" if at < opens[first] else "after the close"
        raise ConfigError(
            f"{name}={value!r} is {where} of {plan.exchange}'s regular session on "
            f"{regular['date'].iloc[first]} ({clock(int(opens[first]))} to "
            f"{clock(int(closes[first]))} IST). entry_from, entry_until and square_off are "
            "times of day inside each session: give a time from "
            f"{clock(int(opens.max()))} to {clock(int(closes.min()))} IST, inside every "
            f"regular session of the run, or leave {name} out for the calendar's default."
        )


__all__ = ["check_session_times"]
