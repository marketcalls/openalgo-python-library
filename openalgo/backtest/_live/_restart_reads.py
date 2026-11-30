"""The books read at every start (16-session-design 3.1 steps 9 and 10; unit 12), split from
`_restart_books`, which judges a restart against them, so each module keeps one job.

**Step 9** (`read_start`): while the journal holds unbound intents of the day (a restart),
the order worker resolves them against the order book before anything else is sent; an
ERROR alert names them after `UNBOUND_AT_START_ALERT_S`, and an intent the book cannot
tell from another order refuses the start (LiveError: the user checks the order book).
**Step 10**: the worker reads the position, order and trade books (`ReadBooks`; with the
holdings in a session with a CNC strategy), again every `START_BOOKS_RETRY_S` while one
cannot be read, for at most `START_BOOKS_WAIT_S` (then LiveError naming the books that
failed). The messages the worker posts meanwhile are kept for the loop
(`StartBooks.deferred`), but the resolutions, which the journal holds already.

Times are UTC nanoseconds. Run by the main thread at the start.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .._layout import NANOS_PER_SECOND
from ..errors import LiveError
from ._group_rules import and_join
from ._order_book import Resolved
from ._types import AlertKind
from ._worker_queue import ReadBooks
from .inbox import Books, Envelope, GuardLocked, NotSent, Resolutions, WorkerFailed

#: Seconds unbound intents may wait at a start before an ERROR alert names them (3.1 step 9).
UNBOUND_AT_START_ALERT_S = 60.0
#: Seconds the start waits for readable books, and between two reads (3.1 step 10).
START_BOOKS_WAIT_S = 30.0
START_BOOKS_RETRY_S = 2.0
#: Seconds the start waits between two looks at the worker under the test seam.
START_POLL_S = 0.5
#: The generation of the start's book reads (the reconciler numbers its own from 1).
_START_GENERATION = 0

_NS = NANOS_PER_SECOND


@dataclass(frozen=True)
class StartBooks:
    """The start's book read (`books`) and the worker's messages kept for the loop."""

    books: Books
    deferred: tuple[Envelope, ...] = ()


def read_start(
    worker: Any, inbox: Any, settings: Any, journal: Any, day: Any, alerts: Any
) -> StartBooks:
    """Steps 9 and 10 (module docstring). Raises LiveError for an ambiguous unbound
    intent, a mode change, or books that cannot be read in time; the worker's own failure
    as it failed."""
    deferred: list[Envelope] = []
    began_ns, alerted = settings.now(), False
    while unbound := journal.unbound(day=day):
        if not alerted and settings.now() - began_ns >= round(UNBOUND_AT_START_ALERT_S * _NS):
            alerted = True
            names = ", ".join(intent.intent_id for intent in unbound)
            alerts.send(
                AlertKind.ERROR,
                f"the start waits for the order book to show intents {names}: nothing is "
                "sent for their instruments until it does",
            )
        _turn(worker, inbox, settings, deferred)
    until_ns = settings.now() + round(START_BOOKS_WAIT_S * _NS)
    last: Books | None = None
    while True:
        worker.put(ReadBooks(_START_GENERATION))
        asked_ns = settings.now()
        while (books := _turn(worker, inbox, settings, deferred)) is None:
            if settings.now() >= until_ns:
                raise LiveError(unread_words(last))
        if not _failed(books):
            return StartBooks(books, tuple(deferred))
        last = books
        while settings.now() < asked_ns + round(START_BOOKS_RETRY_S * _NS):
            _turn(worker, inbox, settings, deferred)
        if settings.now() >= until_ns:
            raise LiveError(unread_words(last))


def unread_words(books: Books | None) -> str:
    """The refusal of a start whose books could not be read, naming those of the last read
    (`books`) that failed; with none failed or none read, every book the start judges by."""
    failed = [] if books is None else _failed(books)
    named = and_join(failed) or (
        "position, order and trade books (and the holdings, for a CNC strategy)"
    )
    return (
        f"OpenAlgo's {named} could not be read at the start, so the session cannot tell what "
        "the broker holds: check OpenAlgo and the broker's login, then start again"
    )


def _turn(worker: Any, inbox: Any, settings: Any, deferred: list[Envelope]) -> Books | None:
    """Let the worker work once (inline under the test seam) and take what it posted: the
    books when they came, else None. Raises as `read_start` does."""
    if settings.threads:
        envelope = inbox.take(wait_s=START_POLL_S)
        envelopes = [] if envelope is None else [envelope]
    else:
        worker.step()
        envelopes = []
        while (envelope := inbox.take()) is not None:
            envelopes.append(envelope)
        if not envelopes:
            settings.sleep(START_POLL_S)
    books = None
    for envelope in envelopes:
        message = envelope.message
        if isinstance(message, Books):
            books = message
        elif isinstance(message, WorkerFailed):
            raise message.error
        elif isinstance(message, GuardLocked):
            raise LiveError(
                "OpenAlgo's mode changed during the start: start again in the mode wanted"
            )
        elif isinstance(message, NotSent) and isinstance(message.request, ReadBooks):
            raise LiveError(f"the books were not read at the start: {message.error}")
        elif isinstance(message, Resolutions):
            _ambiguous(message)
        else:
            deferred.append(envelope)
    return books


def _ambiguous(message: Resolutions) -> None:
    for resolution in message.resolutions:
        if resolution.kind is Resolved.AMBIGUOUS:
            raise LiveError(
                f"intent {resolution.intent.intent_id} of {resolution.intent.symbol} cannot "
                f"be told apart in the order book from {', '.join(resolution.candidates)}: "
                "check the order book in OpenAlgo, then start again"
            )


def _failed(books: Books) -> list[str]:
    """The books the start judges by that a read failed, by name: of the position, order
    and trade books, and the holdings when the session reads them (a CNC strategy)."""
    answers = (
        ("position book", books.positionbook),
        ("holdings", books.holdings),
        ("order book", books.orderbook),
        ("trade book", books.tradebook),
    )
    read = [(name, answer) for name, answer in answers if answer is not None]
    return [name for name, answer in read if answer.get("status") != "success"]


__all__ = [
    "START_BOOKS_RETRY_S",
    "START_BOOKS_WAIT_S",
    "START_POLL_S",
    "UNBOUND_AT_START_ALERT_S",
    "StartBooks",
    "read_start",
    "unread_words",
]
