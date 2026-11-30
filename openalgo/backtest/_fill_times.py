"""When each fill of a run happened, and so when each of its trades opened and closed (the
lead's ruling N5f-5).

The kernel stamps every fill, as every event, with the slice it happened in: `slice_ts`, the
open of the slice's base bar. A fill at that open, or at a level inside the bar, is timed so
(the bars cannot tell when inside the bar a level was reached). A fill at the bar's close
(`fill_at` "close": an exit at the session's last close, flagged filled_at_last_close, a risk
exit at the close of the day that breached on a daily base, an expiry exit, a settlement) is
timed at the slice's close, the instant its price is from: the `ts` of the run's equity row
of that slice (one row per slice, in slice order, at its close). On one-minute bars the two
differ by a minute; on daily bars a slice is a whole session, so a daily trade squared off
at the last close would otherwise read 09:15 to 09:15.

A trade never opens with a close fill (the engine fills at a close only to exit), so its
entry time is the kernel's. A close fill closes the whole position, last in its slice (step
8 of the slice), so the trade it closes is the last of its instrument and product to close
in that slice (the kernel numbers trades in the order they closed); that trade ends at the
slice's close. The events, and the fills a strategy's callbacks get, keep the slice's open.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

#: The `fill_at` of a fill at its bar's close (`oa_bt::exec::FillAt::Close`).
CLOSE = "close"


def _slice_closes(output: Mapping[str, Any]) -> np.ndarray:
    """The close of each slice of the run, UTC nanoseconds, by slice index."""
    return np.asarray(output["equity"]["ts"], dtype=np.int64)


def fill_times(output: Mapping[str, Any]) -> np.ndarray:
    """The UTC nanosecond instant of each fill of the kernel's result `output` (its
    `fills` and `equity` tables), in the fills table's order (module docstring)."""
    fills = output["fills"]
    times = np.array(fills["slice_ts"], dtype=np.int64)
    at_close = np.array([at == CLOSE for at in fills["fill_at"]], dtype=bool)
    if at_close.any():
        slices = np.asarray(fills["slice"], dtype=np.int64)
        times[at_close] = _slice_closes(output)[slices[at_close]]
    return times


def exit_times(output: Mapping[str, Any]) -> np.ndarray:
    """The UTC nanosecond instant each closed trade of the kernel's result `output` ended:
    its closing fill's (module docstring), in the trades table's order."""
    trades, fills = output["trades"], output["fills"]
    exits = np.array(trades["exit_ts"], dtype=np.int64)
    columns = (fills[name] for name in ("instrument", "product", "slice", "fill_at"))
    closed_at_close = {
        (instrument, product, index)
        for instrument, product, index, at in zip(*columns, strict=True)
        if at == CLOSE
    }
    if not closed_at_close:
        return exits
    last_in_slice: dict[tuple[Any, ...], int] = {}
    ends = zip(trades["instrument"], trades["product"], trades["exit_slice"], strict=True)
    for row, key in enumerate(ends):
        last_in_slice[key] = row
    closes = _slice_closes(output)
    for key, row in last_in_slice.items():
        if key in closed_at_close:
            exits[row] = closes[key[2]]
    return exits


__all__ = ["CLOSE", "exit_times", "fill_times"]
