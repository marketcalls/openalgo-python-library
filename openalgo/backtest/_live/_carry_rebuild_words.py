"""The words of a rebuild of a session that stopped without its day-close record
(`_carry_rebuild`, `_carry_rebuild_gtts`; 20-positional-live 4.2 step 2), split from the
GTTs' rebuild so each module keeps one job: a GTT in the banner's words (`gtt_name`), a
stop GTT's cut under way carried on the terms before it (`cut_words`), a
strategy's GTT order that may have opened a position after the stop, which the books judge
as an opening order still working (`under_way_words`: its place under way; `unheard_words`:
its child bound with no word of what it filled; the lead's ruling N5d-5 and the review of
unit N5d, round 2), and the sink that keeps a fill ledger's refusals as words for the banner
(`NamedWords`).

Quantities are whole units. Run by the main thread at the start.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._journal_gtt_rows import GttBinding
from ._types import Purpose


def gtt_name(view: Mapping[str, Any], row: GttBinding | None) -> str:
    """A GTT (the kernel's `view`, its journal's `row`) in the banner's words: its kind and
    the broker's trigger ID (its kernel id when none)."""
    stop = view.get("purpose") == "stop" or (row is not None and row.purpose is Purpose.STOP)
    kind = "stop GTT" if stop else "GTT order"
    trigger = None if row is None else row.trigger_id
    return f"its {kind} {trigger or 'g' + str(view['gtt_id'])}"


def under_way_words(view: Mapping[str, Any], row: GttBinding) -> str | None:
    """A strategy's GTT order `view` whose place was under way when the session stopped
    (its journal's `row` requested and bound to no trigger ID), as an opening order still
    working: its place may have reached the broker, and it may have fired since. None for a
    stop GTT, or for a replace's place."""
    if row.purpose is Purpose.STOP or view["state"] != "Requested":
        return None
    terms = row.terms
    shape = f"{terms.side} {terms.quantity} {row.symbol}"
    return f"{gtt_name(view, row)} ({shape}, its place not answered)"


def unheard_words(view: Mapping[str, Any], row: GttBinding, order_id: str) -> str | None:
    """The bound child `order_id` of fired GTT `view` (journal GTT `row`) with no word of
    what it filled, as an opening order still working: a strategy's GTT order's child buys
    or sells to open. None for a stop GTT's, which the start's read of the books judges."""
    if row.purpose is Purpose.STOP:
        return None
    terms = row.terms
    shape = f"{terms.side} {terms.quantity} {row.symbol}"
    return f"{gtt_name(view, row)}'s child order {order_id} ({shape})"


def cut_words(view: Mapping[str, Any], row: GttBinding) -> str:
    """A stop GTT `view` (journal GTT `row`) whose cut of its units was under way when the
    session stopped, carried on the terms before it (`_carry_rebuild_gtts`), in the
    banner's words."""
    cut, units = round(float(view["pending"]["quantity_units"])), round(view["quantity_units"])
    return (
        f"{gtt_name(view, row)}: its cut to {cut} units, for an exit that waited for it, was "
        f"under way when the session stopped: the exit never went, so it is carried for the "
        f"leg's {units} units, and this start settles it by the GTT book"
    )


@dataclass
class NamedWords:
    """An alerts sink that keeps each text as a word for the banner (`FillLedger`'s
    refusals: the next start's reconciliation reads the books again)."""

    words: list[str]

    def send(self, kind: Any, text: str) -> None:
        """Keep `text` (an alert of `kind`)."""
        self.words.append(text)


__all__ = ["NamedWords", "cut_words", "gtt_name", "under_way_words", "unheard_words"]
