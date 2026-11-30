"""The order worker's GTT parts, built at its start-up on journal handle W and the order
path (20-positional-live 3; `worker` calls `gtt_parts`): the reads (`_gtt_reads`), the calls
(`_gtt_calls`, counted in the order rate's window), the follower (`_gtt_follow`), which
takes back the journal's GTTs and hears of every order the journal does not know, and the
sender (`_gtt_send`), which holds the follower.

Times are UTC nanoseconds. Used by the worker's thread only.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from contextlib import AbstractContextManager

from ._carry_start import carried_gtt_seqs, carried_references
from ._gtt_calls import GttCalls
from ._gtt_follow import GttFollower
from ._gtt_reads import GttReader
from ._gtt_send import GttSender
from ._order_rate import RateBudget
from ._restart_references import saved_references
from ._types import AlertsLike, GuardLike, Now, Sleep
from ._worker_news import NewsHandover
from ._worker_queue import WorkerQueue
from .inbox import Message
from .journal import Journal
from .orders import OrderPath


def gtt_parts(
    client: object,
    *,
    journal: Journal,
    path: OrderPath,
    guard: GuardLike,
    queue: WorkerQueue,
    budget: RateBudget,
    news: NewsHandover,
    post: Callable[[Message], None],
    alerts: AlertsLike,
    now: Now,
    sleep: Sleep,
    calling: Callable[[], AbstractContextManager[None]],
    market_open: Callable[[int], bool] | None,
    day: dt.date,
) -> GttSender:
    """The GTT sender of an order worker and the follower it holds (module docstring),
    through `client` (the orders client), for the session of trading `day`, whose GTTs
    carried from an earlier day take their references from the day-close records
    (`_carry_start.carried_references`; the GTTs those records carry, `carried_gtt_seqs`,
    are the ones a place under way of an earlier day is judged among), and whose GTTs of a
    same-day restart take theirs
    from the day's saves (`_restart_references.saved_references`, with `path`'s own fills,
    restored already). Raises JournalError when the journal's GTTs or records cannot be
    read."""
    reader = GttReader(
        client,
        guard=guard,
        note=path.note_answer,
        own=path.own_fills,
        now=now,
        calling=calling,
    )
    follower = GttFollower(
        reader,
        journal=journal,
        post=post,
        alerts=alerts,
        now=now,
        market_open=market_open,
        busy=lambda: path.silent_since_ns is not None,
    )
    follower.restore(
        [*carried_references(journal, day), *saved_references(journal, day, path.own_fills)],
        day,
        carried_gtt_seqs(journal, day),
    )
    news.unknown_order = follower.order_seen
    calls = GttCalls(client, path=path, guard=guard, budget=budget, sleep=sleep, now=now)
    return GttSender(
        calls,
        reader,
        follower,
        journal=journal,
        queue=queue,
        path=path,
        guard=guard,
        post=post,
        now=now,
    )


__all__ = ["gtt_parts"]
