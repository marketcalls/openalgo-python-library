"""A CNC or NRML leg whose GTT fired, or went from the GTT book, while no session of the day
ran, judged at a same-day restart (20-positional-live 3.3 and 7.3; the lead's ruling N5d-6),
split from `_restart_books` so each module keeps one job.

A stop GTT that fires while the process is down is a normal event: its child sells the
leg's units at the broker, and the restart finds the leg fallen by them. The start's read
of the GTT book (made by the order worker's GTT follower during the start's book reads, its
findings posted with them: `_restart_books.StartBooks.deferred`) shows each GTT of the
saved state that fired or went from the book (an `IN_FLIGHT` finding, `fired_seqs`): a fall
of the leg toward a GTT's move, by at most its units on its side (`fired_moves`), is the
GTT firing, and the leg resumes (`fired_verdict`). The GTT follower then decides it as it
does a GTT that fires during a session: its child found in the order book (or named by the
sandbox's book) is bound as the leg's exit and its fills applied at their prices; with no
child found, a fall by exactly the GTT's units from a settled reference is applied at the
trade book's price or the GTT's limit, flagged `price_unverified`
(`_gtt_follow`, `_session_gtts`); anything else is a mismatch that locks the strategy's
entries and exits nothing. The leg is in flight for the reconciler meanwhile.

Any other fall of a CNC or NRML leg is a reconciliation mismatch (7.3), never a refusal of
the start: the strategy's entries are locked from the start, an alert names the figures,
and nothing is exited (`Reconciler.differs_at_start`). The trade book's trades of the
child, an order the journal does not know yet, are never adopted as another order's: the
fired GTT explains the fall first.

Quantities are signed whole units. Run by the main thread at the start.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ._gtt_types import GttEvent, GttNews, GttOutcome
from ._reconcile_rules import Kind, RestartKind
from .inbox import Envelope


def fired_seqs(deferred: Iterable[Envelope]) -> frozenset[int]:
    """The journal's GTTs (their `seq`) the start's read of the GTT book found fired or
    gone, among what the order worker posted during the start's reads (`deferred`)."""
    return frozenset(
        envelope.message.news.seq
        for envelope in deferred
        if isinstance(envelope.message, GttNews)
        and isinstance(envelope.message.news, GttOutcome)
        and envelope.message.news.event is GttEvent.IN_FLIGHT
    )


def fired_moves(
    gtts: Sequence[Mapping[str, Any]], seqs: Mapping[int, int], fired: frozenset[int]
) -> frozenset[int]:
    """The signed moves the GTTs of a saved or carried state (`gtts`, the kernel's state
    rows) make in their leg's units by firing, of those bound (`seqs`: kernel id to the
    journal's GTT) to a GTT the start found fired or gone (`fired`): a SELL lowers the
    units, a BUY raises them."""
    moves = set()
    for gtt in gtts:
        if seqs.get(int(gtt["gtt"])) in fired:
            units = round(float(gtt["terms"]["units"]))
            moves.add(units if gtt["terms"]["side"] == "BUY" else -units)
    return frozenset(moves)


def saved_moves(saved: Any, deferred: Iterable[Envelope]) -> frozenset[int]:
    """The moves of `saved`'s GTTs (a `_session_saved.Saved` of today) by firing, of those
    the start found fired or gone (module docstring)."""
    gtts = saved.live_state.get("gtts") or []
    return fired_moves(gtts, saved.bindings, fired_seqs(deferred))


def fired_verdict(
    journal_units: int,
    broker_units: int,
    judged: tuple[RestartKind, Kind],
    moves: frozenset[int],
) -> tuple[RestartKind, Kind]:
    """How a CNC or NRML leg of a same-day restart resumes (module docstring): `judged` is
    what the restart rules found of its `journal_units` against the `broker_units`,
    `moves` its GTTs' moves by firing that the start found fired or gone (`saved_moves`).
    A difference toward a move, by at most its units, resumes the leg; an unexplained fall
    is a mismatch (`RestartKind.DIFFERS`), never a refusal."""
    verdict, kind = judged
    if verdict is RestartKind.RESUME:
        return judged
    difference = broker_units - journal_units
    if any(_toward(difference, move) for move in moves):
        return RestartKind.RESUME, Kind.AGREE
    if verdict is RestartKind.UNEXPLAINED_FLAT:
        return RestartKind.DIFFERS, kind
    return judged


def _toward(difference: int, move: int) -> bool:
    """Whether a leg's `difference` is part or all of a GTT's `move`, on its side."""
    return difference * move > 0 and abs(difference) <= abs(move)


__all__ = ["fired_moves", "fired_seqs", "fired_verdict", "saved_moves"]
