"""What one GTT answer or finding of the order worker did to a strategy's kernel session
(`_venue_gtts.GttMap`; 20-positional-live 2 and 3), split from the GTT map so each module
keeps one job: the kernel call it made (`GttApplied`), the requests it released and the
words of a result call the kernel refused (`GttHandled`, `refusal_words`).

Used by the loop only.
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass

from ..errors import VenueRefusalError
from ._gtt_types import BindGttChild, GttAnswerKind, GttRequest
from ._types import LOGGER_NAME

logger = logging.getLogger(LOGGER_NAME)


class GttApplied(enum.Enum):
    """What one GTT answer or finding did to the kernel (module docstring)."""

    NOTHING = "nothing"
    PLACED = "placed"
    REFUSED = "refused"
    MODIFIED = "modified"
    MODIFY_REFUSED = "modify_refused"
    CANCELLED = "cancelled"
    CANCEL_REFUSED = "cancel_refused"
    TRIGGERED = "triggered"
    CHILD_MISSED = "child_missed"
    ENDED = "ended"
    ENDED_OUTSIDE = "ended_outside"
    #: No kernel call: the session locks the strategy's entries and alerts.
    UNRESOLVED = "unresolved"


#: What each answer that is one kernel call alone applies (`_venue_gtts._CALLS`).
APPLIED = {
    GttAnswerKind.MODIFY_REFUSED: GttApplied.MODIFY_REFUSED,
    GttAnswerKind.CANCELLED: GttApplied.CANCELLED,
    GttAnswerKind.CANCEL_REFUSED: GttApplied.CANCEL_REFUSED,
}


@dataclass(frozen=True)
class GttHandled:
    """What a GTT answer or finding did (`applied`), the requests it released for the
    order worker (modifies and cancels that waited for a place's answer, a child's
    binding), the kernel order of a fired GTT's child (`child`), and the words of a
    result call the kernel refused (`refused`, "" for none)."""

    applied: GttApplied
    requests: tuple[GttRequest | BindGttChild, ...] = ()
    child: int | None = None
    refused: str = ""


def refusal_words(gtt_id: int, error: VenueRefusalError) -> str:
    """The words of a result call on kernel GTT `gtt_id` the kernel refused, logged as an
    ERROR (the session alerts and locks: `_session_gtts`)."""
    words = f"the engine refused a result of GTT g{gtt_id} ({error.kind}): {error}"
    logger.error(words)
    return words


__all__ = ["APPLIED", "GttApplied", "GttHandled", "refusal_words"]
