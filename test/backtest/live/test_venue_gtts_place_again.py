"""A kernel GTT handed to the GTT map for placing a second time is the request the map sent
already (the lead's ruling N5d-9): nothing more is sent, the GTT keeps what its first place
made of it, and the session goes on with a warning in its log, never a session-ending error.

The kernel session is played by hand, as `test_kernel_gtts` plays it: 10 SBIN bought in CNC
at 500.00 with a stop 3 points below, whose GTT g1 (SELL 10 at a trigger of 497.00, the
child's limit 492.00) the kernel hands for placing.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

from test_kernel_gtts import G1, STOP_3, at, holding

from openalgo.backtest._live._gtt_types import GttAnswer, GttAnswerKind
from openalgo.backtest._live._types import LOGGER_NAME
from openalgo.backtest._live._venue_gtt_handled import GttApplied
from openalgo.backtest._live._venue_gtts import GttMap

STRATEGY = "CncHold"
#: The journal's number and the broker's trigger ID of the placed stop GTT.
SEQ, TRIGGER = 7, "261117000003"


def handed() -> tuple[GttMap, dict[str, Any]]:
    """The GTT map of a kernel session holding 10 SBIN, and the kernel's place of g1."""
    engine = holding(STOP_3)
    (command,) = engine.take_commands()
    gtts = GttMap(
        engine,
        strategy=STRATEGY,
        markets=[("SBIN", "NSE")],
        product="CNC",
        request_ids=itertools.count(1),
        now=lambda: at(1, 5),
    )
    return gtts, command


def test_a_place_handed_again_before_its_answer_sends_nothing_more(caplog):
    gtts, command = handed()
    (first,) = gtts.requests(command)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        again = gtts.requests(command)

    assert again == []
    assert (first.gtt_id, first.quantity, first.trigger_price) == (G1, 10, 497.0)
    (warned,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warned == (
        "CncHold: kernel GTT g1 was handed for placing again: it is the place sent already, "
        "so nothing more is sent"
    )


def test_a_place_handed_again_after_its_answer_keeps_the_placed_gtt():
    gtts, command = handed()
    (first,) = gtts.requests(command)
    placed = GttAnswer(first, GttAnswerKind.PLACED, seq=SEQ, trigger_id=TRIGGER)
    assert gtts.answered(placed).applied is GttApplied.PLACED

    again = gtts.requests(command)

    assert again == []
    known = gtts.gtt(G1)
    assert (known.seq, known.trigger_id) == (SEQ, TRIGGER)
