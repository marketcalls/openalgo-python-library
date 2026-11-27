"""When a same-day restart resumes a CNC or NRML leg awaiting a read
(`_restart_fired.unseen_entry`; the review of unit N5d, round 2): a GTT entry of the save
that the start found fired or gone may have filled units the account no longer holds (sold
by hand before the restart), so unless the broker's units show its whole move the leg's
stop GTT waits for a comparison of a fresh read. An instrument several strategies share is
judged by the members' moves, their journal units' sum and the broker's net.

Quantities are signed units: a BUY entry's move is positive, a SELL entry's negative.
"""

from __future__ import annotations

import pytest

from openalgo.backtest._live._restart_fired import unseen_entry

ROWS = [
    ("no GTT entry fired or gone", 0, 0, (), False),
    ("a held leg with no GTT entry", 10, 0, (), False),
    ("the broker shows a buy's whole move", 0, 10, (10,), False),
    ("the broker shows none of it", 0, 0, (10,), True),
    ("the broker shows part of it", 0, 4, (10,), True),
    ("the broker shows a sell's whole move", 0, -65, (-65,), False),
    ("the broker shows none of a sell's move", 0, 0, (-65,), True),
    ("an add on a held leg shown in full", 10, 20, (10,), False),
    ("two entries of the same units, one shown", 0, 10, (10, 10), True),
    ("two entries of the same units, both shown", 0, 20, (10, 10), False),
]


@pytest.mark.parametrize(
    ("journal", "broker", "entries", "awaits"),
    [row[1:] for row in ROWS],
    ids=[row[0] for row in ROWS],
)
def test_a_leg_awaits_a_read_unless_the_broker_shows_every_fired_entry_in_full(
    journal, broker, entries, awaits
):
    assert unseen_entry(journal, broker, entries) is awaits
