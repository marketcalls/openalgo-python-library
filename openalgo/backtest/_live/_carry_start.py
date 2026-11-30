"""What a live session continues from earlier trading days (20-positional-live 4.2 and 4.3;
the lead's rulings N5a-1 and N5a-3), read from the journal at the start, before the
preflight, so that every check and refusal of a carry comes before anything is sent.

- **The carry** (`read_carry`): each of the session's strategies whose latest day-close
  record in the ledger of the mode OpenAlgo is in is of an earlier day and carries a
  position, a GTT order or a GTT (a record of a strategy that ended flat carries none).
  With it, the latest day before today on which a session of the strategy started
  (`Journal.last_ran`): a session that ran after the record's day may have changed what
  it carries, so the record's reference of the broker's units then counts no more
  (`Carried.current`, the lead's ruling N5a-1 (3)). A record is never continued once a
  session of the strategy saved its risk state after it and ended without a record of its
  own (a crash, a power cut: `Journal.saved_after`): that save, not the record, holds what
  the strategy carries, so the record is set aside (`CarryAtStart.superseded`), the save
  is judged as one no record carries (`_carry_unrecorded`: one that holds no CNC or NRML
  position or order and no GTT starts the strategy flat), and the close writes the strategy's
  record of the day (`_carry_record`). The other ledger's latest records are read too:
  their positions are only named in the start banner, never restored
  (`CarryAtStart.other`, 4.2 step 1).
- **The capital** (`capital_refusals`): the engine continues a carried position only with
  the capital it was entered with (`restore_carried_state` refuses another), so a start
  passing another `capital=` is refused before the preflight, naming the figure to pass.
  A same-day restart is judged the same way against each strategy's save of the day
  (`restart_capital_refusals`, the lead's ruling N5d-7: `restore_live_state` refuses
  another capital too, flat or not).
- **Expired contracts**: a carried position on a contract whose last trading day is
  before today was settled by the exchange (section 9): `_carry_contracts` drops it from
  the carry before the preflight, so nothing looks it up in today's master contract.

Days are IST trading days, amounts rupees, quantities signed whole units.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._journal_carry import DayClose
from ._journal_gtt_rows import GttTerms
from ._preflight_carry import CarriedPosition, carried_positions, held_rupees
from ._types import Mode
from .journal import Journal

#: The keys of a day-close record the session adds beside the kernel's carried state
#: (`_session_carry`): each carried leg's reference of the broker's units read at the close,
#: each stop GTT the close did not confirm, each one it did (by kernel id), and the
#: journal's GTT (its `seq`) each carried kernel GTT is bound to; and, in a record rebuilt
#: after a session that stopped without its close, the terms the broker may hold for a
#: journal's GTT instead of the journal's (`_carry_rebuild_gtts`: a cut under way).
REFERENCES_KEY = "gtt_references"
UNCONFIRMED_KEY = "gtts_not_confirmed"
CONFIRMED_KEY = "gtts_confirmed"
BINDINGS_KEY = "gtt_bindings"
MAY_HOLD_KEY = "gtts_may_hold"
#: Half a paisa: two capitals closer than it are the same capital.
_PAISA = 0.005


@dataclass(frozen=True)
class Carried:
    """One strategy's carry (module docstring): its latest day-close `record` of an earlier
    day in the session's ledger, and `last_ran`, the latest day before today on which a
    session of it started (None for none)."""

    record: DayClose
    last_ran: dt.date | None

    @property
    def current(self) -> bool:
        """Whether no session of the strategy ran after the record's day: the record then
        holds what the strategy carries, and its reference of the broker's units counts."""
        return self.last_ran is None or self.last_ran <= self.record.day

    @property
    def positions(self) -> tuple[CarriedPosition, ...]:
        """The open positions the record carries. Raises LiveError for a carried state that
        cannot be read."""
        return carried_positions(self.record)


@dataclass(frozen=True)
class Superseded:
    """A strategy's latest day-close record that a later save outdates (module docstring):
    the `record_day` it was written on and the `saved_day` of the strategy's latest save
    after it."""

    record_day: dt.date
    saved_day: dt.date


@dataclass(frozen=True)
class CarryAtStart:
    """What a session of trading `day` in `mode` continues (module docstring): `carried`,
    by strategy name in call order, `other`, the other ledger's latest records of the
    session's strategies that carry a position, by name, `settled`, the banner's line
    of each strategy whose holdings of an earlier day no record carried were found closed
    at the broker, or whose outdated record it no longer continues (`_carry_unrecorded`),
    `expired`, the words of each strategy whose carried contract the exchange settled, by
    name (`_carry_contracts`): it starts flat, and `superseded`, each strategy's record a
    later save outdates, by name: never continued."""

    day: dt.date
    mode: Mode
    carried: Mapping[str, Carried]
    other: Mapping[str, DayClose]
    settled: tuple[str, ...] = ()
    expired: Mapping[str, str] = field(default_factory=dict)
    superseded: Mapping[str, Superseded] = field(default_factory=dict)

    @classmethod
    def none(cls, day: dt.date, mode: Mode) -> CarryAtStart:
        """A start that continues nothing."""
        return cls(day, mode, {}, {})

    def of(self, name: str) -> Carried | None:
        """Strategy `name`'s carry, or None."""
        return self.carried.get(name)


def read_carry(journal: Journal, names: Sequence[str], day: dt.date, mode: Mode) -> CarryAtStart:
    """The carry of a session of `day` in `mode` whose strategies are `names` (module
    docstring), read through `journal` (a handle of that mode). Raises JournalError when
    the journal cannot be read, and LiveError for a record whose carried state cannot be
    read."""
    records = journal.day_closes()
    others = journal.other_ledger_day_closes()
    carried = {}
    superseded = {}
    for name in names:
        record = records.get(name)
        if record is None or record.day >= day or not _carries(record):
            continue
        saved_day = journal.saved_after(record, day)
        if saved_day is not None:
            superseded[name] = Superseded(record.day, saved_day)
            continue
        carried[name] = Carried(record, journal.last_ran(name, day))
    other = {
        name: others[name] for name in names if name in others and carried_positions(others[name])
    }
    return CarryAtStart(day, mode, carried, other, superseded=superseded)


def capital_refusals(
    carry: CarryAtStart, capitals: Mapping[str, float], *, by_name: bool = False
) -> list[str]:
    """A refusal for each carried strategy whose `capitals` entry (rupees, by name) is not
    the capital its record was entered with (module docstring); `by_name` when the call
    gave `capital=` as a dict, whose advice then names the strategy."""
    refusals = []
    for name, carried in carry.carried.items():
        saved = float(carried.record.carried["account"]["capital_rupees"])
        given = capitals[name]
        if abs(saved - given) >= _PAISA:
            refusals.append(
                f"{name}: what it carries from {carried.record.day} was entered with "
                f"capital={_amount(saved)}, and this start passes capital={_amount(given)}: "
                "the engine continues a carried position only with the capital it was "
                f"entered with, so {_capital_advice(name, saved, by_name)}"
            )
    return refusals


def restart_capital_refusals(
    journal: Journal,
    day: dt.date,
    capitals: Mapping[str, float],
    *,
    by_name: bool = False,
    carried: Collection[str] = (),
) -> list[str]:
    """A refusal for each strategy of a same-day restart whose `capitals` entry (rupees, by
    name) is not the capital its save of trading `day` was made with (the lead's ruling
    N5d-7): the engine restores a strategy's day only into a session of the same capital,
    so the start is refused before anything is opened or sent, as for a carry. A strategy
    with no save of the day, or one of `carried` (judged by `capital_refusals`), is not
    judged here; `by_name` as for `capital_refusals`. Raises JournalError when the journal
    cannot be read."""
    refusals = []
    for name, given in capitals.items():
        if name in carried:
            continue
        saved = _saved_capital(journal.rms_state(name, day=day))
        if saved is not None and abs(saved - given) >= _PAISA:
            refusals.append(
                f"{name}: its earlier start today ({day}) used capital={_amount(saved)}, and "
                f"this start passes capital={_amount(given)}: a restart continues a "
                "strategy's day only with the capital it started the day with, so "
                f"{_capital_advice(name, saved, by_name)}"
            )
    return refusals


def _saved_capital(state: Mapping[str, Any] | None) -> float | None:
    """The capital (rupees) a strategy's save was made with, or None for no save or one
    that does not say (the kernel's restore then refuses it in its own words)."""
    if state is None:
        return None
    try:
        return float(state["live_state"]["account"]["capital_rupees"])
    except (KeyError, TypeError, ValueError):
        return None


def _capital_advice(name: str, rupees: float, by_name: bool) -> str:
    """What to start strategy `name` with: `capital=` one value, or its entry of a dict."""
    if by_name:
        return f'start it with "{name}": {_amount(rupees)} in the capital= dict'
    return f"start it with capital={_amount(rupees)}"


def preflight_terms(carry: CarryAtStart, spec: Any) -> dict[str, Any]:
    """The preflight's terms of a carry (`PreflightPlan.carried`): each carried position
    with the rupees of the account's cash it holds (`held_rupees`). Raises LiveError for a
    sold option carried, which this release does not hold overnight."""
    instruments = {each.name: each.instruments for each in spec.strategies}
    held = []
    for name, carried in carry.carried.items():
        by_pair = {(i.symbol, i.exchange): i for i in instruments.get(name, ())}
        for position in carried.positions:
            instrument = by_pair.get((position.symbol, position.exchange))
            if instrument is not None:
                held.append((position, held_rupees(position, instrument)))
    return {"carried": tuple(held)}


@dataclass(frozen=True)
class CarriedReference:
    """A carried GTT's reference from its strategy's day-close record (the lead's ruling
    N5a-1 (3)): the journal's GTT `seq`, its leg (symbol, exchange, product), the leg's
    signed `units` at the broker read at the close at `read_ns` (UTC ns), and whether the
    close's read confirmed the GTT resting (`confirmed`: else the first read of the GTT
    book today judges it). `own` is what the session's own orders had filled on the leg
    then, as the order path counts them now: 0 across days (it follows today's orders
    only); a same-day restart's reference from a save of the day gives its count
    (`_restart_references`). `also` are the terms the broker may hold for the GTT instead
    of the journal's, which a rebuilt record names (`MAY_HOLD_KEY`): its fall is judged by
    either (the lead's ruling 3 of 2026-11-30)."""

    seq: int
    leg: tuple[str, str, str]
    units: int
    read_ns: int
    confirmed: bool
    own: int = 0
    also: GttTerms | None = None


def gtt_seqs(record: DayClose) -> dict[int, int]:
    """The journal's GTT (`seq`) of each kernel GTT the record carries, by its kernel id at
    the close; one the record binds to none is left out."""
    return {int(row["gtt"]): int(row["seq"]) for row in record.carried.get(BINDINGS_KEY, [])}


def _current_records(journal: Journal, day: dt.date) -> list[DayClose]:
    """The latest day-close record, of a day before `day`, of each strategy of `journal`'s
    ledger that is `Carried.current` (no session of the strategy ran after it) and that no
    later save outdates. Raises JournalError when the journal cannot be read."""
    return [
        record
        for name, record in journal.day_closes().items()
        if record.day < day
        and Carried(record, journal.last_ran(name, day)).current
        and journal.saved_after(record, day) is None
    ]


def carried_gtt_seqs(journal: Journal, day: dt.date) -> frozenset[int]:
    """The journal's GTTs (`seq`) the current day-close records of days before `day` carry
    bound to a kernel GTT (`_current_records`, `gtt_seqs`): those today's start continues.
    Raises JournalError when the journal cannot be read."""
    return frozenset(
        seq for record in _current_records(journal, day) for seq in gtt_seqs(record).values()
    )


def carried_references(journal: Journal, day: dt.date) -> list[CarriedReference]:
    """Each carried GTT's reference (`CarriedReference`), from the latest day-close record,
    of a day before `day`, of every strategy of `journal`'s ledger: only from a record that
    is `Carried.current` (no session of the strategy ran after it) and that no later save
    outdates (`_current_records`), whose reference was settled, the lead's ruling N5a-1 (3);
    `confirmed` only for a GTT the record names as confirmed at the close
    (`CONFIRMED_KEY`), never inferred from one it does not name as unconfirmed. Raises
    JournalError when the journal cannot be read."""
    found = []
    for record in _current_records(journal, day):
        state = record.carried
        confirmed_ids = {int(gtt_id) for gtt_id in state.get(CONFIRMED_KEY, [])}
        legs = {int(gtt["gtt"]): _gtt_leg(state, gtt) for gtt in state.get("gtts", [])}
        others = may_hold(state)
        for reference in state.get(REFERENCES_KEY, []):
            leg = (reference["symbol"], reference["exchange"], reference["product"])
            if not reference["settled"]:
                continue
            units, read_ns = int(reference["units"]), int(reference["read_ns"])
            for gtt_id, seq in gtt_seqs(record).items():
                if legs.get(gtt_id) == leg:
                    confirmed = gtt_id in confirmed_ids
                    also = others.get(seq)
                    found.append(CarriedReference(seq, leg, units, read_ns, confirmed, also=also))
    return found


def may_hold_record(seq: int, terms: GttTerms) -> dict[str, Any]:
    """The `MAY_HOLD_KEY` row of journal GTT `seq`, whose broker may hold `terms`."""
    return {
        "seq": seq,
        "side": terms.side,
        "trigger_price": terms.trigger_price,
        "limit_price": terms.limit_price,
        "quantity": terms.quantity,
    }


def may_hold(state: Mapping[str, Any]) -> dict[int, GttTerms]:
    """The terms the broker may hold instead of the journal's, by journal GTT, that a
    carried `state` names (`MAY_HOLD_KEY`; none in a close's own record)."""
    return {
        int(row["seq"]): GttTerms(
            str(row["side"]),
            float(row["trigger_price"]),
            float(row["limit_price"]),
            int(row["quantity"]),
        )
        for row in state.get(MAY_HOLD_KEY) or []
    }


def _gtt_leg(state: Mapping[str, Any], gtt: Mapping[str, Any]) -> tuple[str, str, str]:
    """The leg (symbol, exchange, product) of a carried state's GTT."""
    terms = gtt["terms"]
    instrument = state["instruments"][int(terms["instrument"])]
    return str(instrument["symbol"]), str(instrument["exchange"]), str(terms["product"])


def _carries(record: DayClose) -> bool:
    """Whether a day-close record carries a position, a GTT order or a GTT."""
    state = record.carried
    positions = any(float(p.get("quantity_units", 0)) for p in state.get("positions", []))
    return positions or bool(state.get("orders")) or bool(state.get("gtts"))


def _amount(rupees: float) -> str:
    """Rupees as `capital=` is passed: whole rupees with no decimals, else to the paisa."""
    return f"{rupees:.0f}" if float(rupees).is_integer() else f"{rupees:.2f}"


__all__ = [
    "BINDINGS_KEY",
    "CONFIRMED_KEY",
    "MAY_HOLD_KEY",
    "REFERENCES_KEY",
    "UNCONFIRMED_KEY",
    "CarryAtStart",
    "Carried",
    "CarriedReference",
    "Superseded",
    "capital_refusals",
    "carried_gtt_seqs",
    "carried_references",
    "restart_capital_refusals",
    "gtt_seqs",
    "may_hold",
    "may_hold_record",
    "preflight_terms",
    "read_carry",
]
