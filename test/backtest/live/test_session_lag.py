"""The session loop's lag watch (`_session_lag`; 16-session-design 2.9): a message that waited
past `LOOP_LAG_ALERT_S` on the inbox is an ERROR alert once trading has begun, and only a
warning in the log before that, while the start phase takes what its own reads posted (the
lead's ruling 13 of 2026-11-30).

The session is a stand-in with a clock, its trading flag, and the alerts and events it was
given.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from openalgo.backtest._live._session_lag import LOOP_LAG_ALERT_S, LoopLag
from openalgo.backtest._live._types import AlertKind
from openalgo.backtest._live.inbox import Envelope

NS = 10**9
#: When the loop takes the message (UTC ns on the stand-in's clock).
NOW_NS = 1_000 * NS


@dataclass
class StandIn:
    """What the lag watch uses of a session: its clock, whether trading has begun, and
    the alerts and events it sent."""

    trading: bool
    sent: list[tuple[AlertKind, str]] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    def now(self) -> int:
        return NOW_NS

    def alert(self, kind: AlertKind, text: str) -> None:
        self.sent.append((kind, text))

    def event(self, name: str, **fields: object) -> None:
        self.events.append(name)


def taken_after(seconds: float, *, trading: bool) -> StandIn:
    """The stand-in after the loop took a message that waited `seconds` on the inbox."""
    session = StandIn(trading=trading)
    LoopLag(session).note(Envelope(NOW_NS - round(seconds * NS), message=None))
    return session


def test_a_lag_past_the_alert_bound_while_trading_is_an_error_alert():
    session = taken_after(LOOP_LAG_ALERT_S + 2, trading=True)
    assert [kind for kind, _ in session.sent] == [AlertKind.ERROR]


def test_a_lag_past_the_alert_bound_before_trading_begins_is_no_alert():
    session = taken_after(LOOP_LAG_ALERT_S + 30, trading=False)
    assert session.sent == []


@pytest.mark.parametrize("trading", [True, False], ids=["trading", "start phase"])
def test_a_lag_past_the_warning_bound_is_written_to_the_event_stream(trading):
    session = taken_after(LOOP_LAG_ALERT_S + 2, trading=trading)
    assert session.events == ["loop_lag"]
