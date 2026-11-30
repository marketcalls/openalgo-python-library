"""One order update as the session loop applies it (16-session-design 2.5 A.1; units 8 and
10), split from `_session_news` so each module keeps one job: through the order's venue map
and fill ledger to the kernel, then the stops supervisor; ENTRY, EXIT and REJECT alerts
with the order IDs, an EXIT alert with the order's exit reason (`_exit_reasons`), an ENTRY
or EXIT alert of a session of several strategies with the strategy's name after its kind,
and the flags the kernel puts on the order's fills (`Engine.order_flags`: `late_decision`
for an order of a pre-open decision made after the open, `stop_crossed`, ...), read before
the fill ends the order;
a fill the kernel refuses is a reconciliation mismatch: the strategy's entries are locked
and a RECONCILE_MISMATCH alert sent.

A closing order rejected on an instrument several strategies trade, by its REJECTED word,
is taken by `_margin_reject` first (its word's fills before it): the venue map then takes
the word, whose own rejection the kernel refuses as the race of an order ended already.

A stop GTT's child cancelled at the broker, whoever cancelled it (the kernel itself after a
base bar unfilled, or the trader's hand, who may have sold the leg too), makes the leg's
exits wait for a comparison of a book read asked for now, before the kernel takes the word
(`read_before_exits`; the review of unit N5d, round 5, finding 1, and the lead's ruling 1 of
2026-11-30): the market exit the kernel then makes of what the child left
(`gtt_child_unfilled`) goes through the exit guard against the broker's units, and nothing
is sent for units the books show the account no longer holds; the comparisons then lock the
strategy's entries as a mismatch, as for any sale by hand. A child cancelled while the leg
is flat in the engine (a sale by hand adopted before the child was followed, which the
kernel cancels as it follows it: the lead's ruling 5 of 2026-11-30) is named in an ERROR
alert.
Times are UTC nanoseconds, prices rupees, quantities units. Used by the loop only.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from .._engine import call
from ._exit_reasons import alert_label, exit_reason, exit_words
from ._fill_ledger import FillOutcome, FillResult, Increment
from ._order_state import ENTRY_PURPOSES
from ._session_records import fill_record
from ._session_resolved import ResolutionNews, order_words
from ._session_trader import Trader
from ._types import AlertKind, OrderIntent, OrderStatus, OrderUpdate, Purpose

#: The entry lock a fill the kernel refused sets on its strategy (16-session-design 6.2,
#: decision 2: lock and alert, nothing sent to fix it).
RECONCILE_LOCK = "reconciliation"


class FillNews(ResolutionNews):
    """The handling of one order update (module docstring) of `_session_news.News`, which
    holds the session (`_session`)."""

    _session: Any

    def apply_update(
        self, trader: Trader, update: OrderUpdate, flags: tuple[str, ...] = ()
    ) -> FillResult:
        """Give one order update to the kernel through `trader`'s venue map, its fills with
        the venue's `flags` (a GTT child's fill missed, `_session_gtts`), then send the
        alerts it calls for and note it in the event stream."""
        session = self._session
        kernel_order = trader.venue.kernel_order_of(update.order_id)
        if update.status is OrderStatus.REJECTED and kernel_order is not None:
            self._closing_rejected(trader, kernel_order, update)
        if update.status is OrderStatus.CANCELLED and kernel_order is not None:
            self._child_cancelled(trader, kernel_order, update)
        before = trader.open_units()
        # Read before the fill: the kernel names an order's flags while it works only.
        order_flags = (
            () if kernel_order is None else tuple(call(trader.engine.order_flags, kernel_order))
        )
        result = trader.venue.news(update, flags)
        if result.increment is not None:
            trader.records.filled(before, trader.open_units())
        session.stops.updated(trader, update, result)
        intent = trader.venue.intent_of(result.kernel_order)
        session.event(
            "news",
            strategy=trader.name,
            order_id=update.order_id,
            kernel_order=kernel_order,
            status=update.status.value,
            filled=update.filled_quantity,
            average_price=update.average_price,
            source=update.source,
            outcome=result.outcome.value,
        )
        if result.increment is not None:
            session.reconcile.filled(trader, update.ts_recv_ns)
            reason = exit_reason(trader, result.kernel_order, intent.purpose)
            words = None if reason is None else exit_words(trader, result.kernel_order, reason)
            both = tuple(dict.fromkeys((*order_flags, *flags)))
            label = alert_label(intent.purpose, reason)
            self._fill_alert(intent, update, result.increment, (label, words), both)
        if result.ended is OrderStatus.REJECTED:
            why = update.rejection_reason or "no reason given"
            session.rejected += 1
            session.alert(
                AlertKind.REJECT, f"{order_words(intent)} order {update.order_id} rejected: {why}"
            )
            session.exits.rejected(trader, result.kernel_order, intent, why)
        if result.outcome is FillOutcome.REFUSED or result.mismatch:
            self._mismatch(trader, update)
        return result

    def _closing_rejected(self, trader: Trader, kernel_order: int, update: OrderUpdate) -> None:
        """A REJECTED word of `trader`'s working order: a closing order on a shared
        instrument is held (`_margin_reject`), the word's fills given first."""
        intent, margin = trader.venue.intent_of(kernel_order), self._session.margin
        if not margin.takes(trader, intent) or kernel_order not in trader.working():
            return
        if update.filled_quantity > trader.venue.filled(kernel_order):
            self.apply_update(trader, dataclasses.replace(update, status=OrderStatus.OPEN))
        margin.reject(trader, kernel_order, intent, update.rejection_reason or "no reason given")

    def _child_cancelled(self, trader: Trader, kernel_order: int, update: OrderUpdate) -> None:
        """A CANCELLED word of `trader`'s working order: for a stop GTT's child, whoever
        asked the cancel, the leg's exits wait for a fresh read (module docstring)."""
        known = None if trader.gtts is None else trader.gtts.gtt_of_child(kernel_order)
        if known is None or known.purpose is not Purpose.STOP:
            return
        if kernel_order not in trader.working():
            return
        session = self._session
        session.event(
            "child_cancelled",
            strategy=trader.name,
            kernel_order=kernel_order,
            order_id=update.order_id,
            asked=trader.venue.changing(kernel_order),
        )
        session.reconcile.read_before_exits([trader.name])
        if round(trader.open_units()) == 0:
            session.alert(
                AlertKind.ERROR,
                f"{trader.name}: order {update.order_id}, the child of the stop GTT of "
                f"{trader.symbol} {trader.exchange}, is cancelled: the strategy holds no "
                "units for it to sell (a sale by hand took them), so it cannot take the "
                "account short. Check the position in OpenAlgo",
            )

    def _fill_alert(
        self,
        intent: OrderIntent,
        update: OrderUpdate,
        increment: Increment,
        named_as: tuple[str, str | None],
        flags: tuple[str, ...],
    ) -> None:
        """The fill's record, its event and its ENTRY or EXIT alert, which names first the
        order's purpose or the exit reason its fills record (`named_as`, with the words of
        the exit reason of an order that closes a position: `_exit_reasons`), in a session
        of several strategies, first, the strategy whose order filled, and last the fill's
        `flags`: the kernel's flags of the order, then the venue's (`_session_gtts`)."""
        kind = AlertKind.ENTRY if intent.purpose in ENTRY_PURPOSES else AlertKind.EXIT
        why, words = named_as
        if words is not None:
            why = f"{why}: {words}"
        session = self._session
        # The alert's prefix lists every strategy of the session, so with several the line
        # says whose order it was (2.4.0 item P5-1); a session of one keeps its old line.
        named = f"{intent.strategy} " if len(session.traders) > 1 else ""
        estimated = session.stops.held.estimated(update.order_id, update.filled_quantity)
        record = fill_record(intent, update, increment, estimated=estimated, flags=flags)
        session.fills.append(record)
        session.event(
            "fill",
            strategy=intent.strategy,
            order_id=update.order_id,
            units=increment.units,
            price=increment.price,
            source=update.source,
            derived_from_average=increment.derived_from_average,
            estimated=record.estimated,
            flags=list(flags),
        )
        self._session.alert(
            kind,
            f"{named}{intent.action} {increment.units} {intent.symbol} {intent.exchange} at "
            f"{increment.price:.2f} ({why}, order {update.order_id}{_flagged(flags)})",
        )

    def _mismatch(self, trader: Trader, update: OrderUpdate) -> None:
        session = self._session
        session.mismatches += 1
        if trader.lock(RECONCILE_LOCK):
            session.event("lock", strategy=trader.name, reason=RECONCILE_LOCK)
        session.alert(
            AlertKind.RECONCILE_MISMATCH,
            f"{trader.name}: the engine and OpenAlgo differ on order {update.order_id} "
            f"({update.symbol} {update.exchange}, {update.filled_quantity} filled): entries "
            "of the strategy are locked for the rest of the session and nothing is sent to "
            "fix it. Check the position and the order in OpenAlgo",
        )


def _flagged(flags: tuple[str, ...]) -> str:
    """A fill's flags in its alert's words: ", flagged late_decision"; "" for none."""
    return f", flagged {', '.join(flags)}" if flags else ""


__all__ = ["RECONCILE_LOCK", "FillNews"]
