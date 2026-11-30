"""The advice of the reference messages, and the words each run says in its place.

The messages of the public reference API advise its caller to supply data with
`load_tables` (a user file or a symbol-master snapshot), a holiday list or a
'contract_dates' row. A run reads the built-in tables only, so it says what that run can
do instead (`_store.run_advice` applies `RUN_WORDS`): a `bt.backtest` run (BACKTEST;
`bt.optimize`, `bt.walk_forward` and `bt.robustness` too, which take its arguments) is told
to pass the instrument with `instrument=` or a calendar with `calendar=`; a `bt.live` run
(LIVE), which takes neither, to update openalgo. Every phrase of the API's advice is
defined here beside the words of each run, and the messages of the reference package
(`_store`, `_terms`, `_resolve`, `expiry`) are built from these phrases, so the wordings
cannot drift apart.
"""

import re

#: The runs, by the advice they can follow.
BACKTEST, LIVE = "backtest", "live"

# ---- the advice of the API ------------------------------------------------------------------

#: How an error says to add missing reference data (`_store.how_to_supply`).
HOW_TO_SUPPLY = (
    "Supply it with a user file (a CSV with the same columns as the built-in '{table}' "
    "table) passed as load_tables(user_files=[path]), or record a symbol-master snapshot "
    "with write_symbol_master_snapshot(client, directory) and pass "
    "load_tables(snapshots=directory)."
)
#: The advice of an unverified row's warning, and of a row used past its table's as-of date
#: (`RowStore.note_use`).
UNVERIFIED_ADVICE = (
    "Confirm it against the exchange circular, or override it with a user file or a "
    "symbol-master snapshot."
)
PAST_AS_OF_ADVICE = "update openalgo, or supply a user file or a symbol-master snapshot."
#: The advice of an expiry the calendar cannot place, in a year it has no holiday list for
#: (`expiry`, `_store.holiday_list_advice`).
HOLIDAY_LIST_ADVICE = (
    "Supply a holiday list for {year} to the calendar, or a 'contract_dates' row for the contract."
)
#: Words of the API's messages that name a source no run reads (`_terms`, `_resolve`).
SNAPSHOT_SHARE = " and no trusted symbol-master snapshot lists it as a share"
SYMBOLS_ROW_STATES = "so a 'symbols' row must state"

# ---- what each run says in its place --------------------------------------------------------

#: The keywords of an Instrument a run is given with instrument=, as the run's advice
#: (`RUN_ADVICE`) names them, and where Instrument is imported from. The advice is every
#: reference message's in a backtest, so it names what any contract needs (review round 1
#: of unit N5f, finding 1): left out, `multiplier` is 1, which makes an MCX contract quoted
#: for another unit than it trades in (GOLD: traded per kg, quoted per 10 grams, 100) gain
#: or lose that many times too little.
INSTRUMENT_KEYWORDS = (
    "symbol=..., exchange=..., kind=..., underlying=..., expiry=..., lot_size=..., "
    "tick_size=..., multiplier=..."
)
INSTRUMENT_FROM = "(Instrument from openalgo.backtest.reference)"
#: What a multiplier is (`reference.instruments`): per unit of quantity, never per lot.
MULTIPLIER_UNIT = "multiplier is the rupees of a one-rupee move per unit of quantity"
#: The keywords an option adds: `Instrument` refuses an option without them.
OPTION_KEYWORDS = "strike=... and option_type=..."
#: The keyword a contract settled by delivery adds, and why (`_positional_exit`): without
#: it a future is settled in cash at expiry.
PHYSICAL_SETTLEMENT = 'settlement="physical"'
DELIVERY_EXIT = (
    "the engine exits such a contract at the square-off of its last trading day (an MCX "
    "future: of the trading day before its tender period)"
)
DELIVERY_ADVICE = (
    "a contract settled by delivery (a stock future or option, an MCX delivery future) "
    f"takes {PHYSICAL_SETTLEMENT}: {DELIVERY_EXIT}"
)
#: What a `bt.backtest` run says in place of `HOW_TO_SUPPLY`: pass the instrument itself.
RUN_ADVICE = (
    f"Pass the instrument to the run with instrument=Instrument({INSTRUMENT_KEYWORDS}) "
    f"{INSTRUMENT_FROM}, where {MULTIPLIER_UNIT}; an option also takes {OPTION_KEYWORDS}, "
    f"and {DELIVERY_ADVICE}."
)
#: What a `bt.live` run says in its place: it takes no instrument= and no calendar=
#: (`_live._plan_args.NOT_LIVE`), so a newer openalgo is the only source it reads.
LIVE_ADVICE = (
    "bt.live reads only the reference tables built into openalgo: update openalgo (pip "
    "install -U openalgo); a contract they do not cover cannot be traded in bt.live yet."
)
_UPDATE = "update openalgo (pip install -U openalgo)"


def _phrase(template: str, **fields: str) -> re.Pattern[str]:
    """`template` as a pattern whose `{name}` fields match `fields[name]` (a pattern), each
    as a named group the run's words may repeat."""
    pattern = re.escape(template)
    for name, matches in fields.items():
        pattern = pattern.replace(re.escape(f"{{{name}}}"), f"(?P<{name}>{matches})")
    return re.compile(pattern)


_SUPPLY = _phrase(HOW_TO_SUPPLY, table="[^']+")
_HOLIDAYS = _phrase(HOLIDAY_LIST_ADVICE, year="[0-9]+")
#: Each phrase of the API's advice and what each run says in its place (`re.sub` templates).
RUN_WORDS: dict[str, tuple[tuple[re.Pattern[str], str], ...]] = {
    BACKTEST: (
        (_SUPPLY, RUN_ADVICE),
        (_phrase(UNVERIFIED_ADVICE), f"Confirm it against the exchange circular. {RUN_ADVICE}"),
        (_phrase(PAST_AS_OF_ADVICE), f"update openalgo. {RUN_ADVICE}"),
        (
            _HOLIDAYS,
            r"Pass a calendar with the \g<year> holidays as calendar=, for example "
            r"Calendar.from_openalgo(client, [\g<year>]) (Calendar from "
            "openalgo.backtest.calendar), or pass the contract with instrument=Instrument(...) "
            "(Instrument from openalgo.backtest.reference) with its expiry and last trading "
            "day.",
        ),
        (_phrase(SNAPSHOT_SHARE), ""),
        (_phrase(SYMBOLS_ROW_STATES), "so the instrument must state"),
    ),
    LIVE: (
        (_SUPPLY, LIVE_ADVICE),
        (
            _phrase(UNVERIFIED_ADVICE),
            "Confirm it against the exchange circular; bt.live reads only the reference "
            f"tables built into openalgo, so if it differs, {_UPDATE} before trading it.",
        ),
        (_phrase(PAST_AS_OF_ADVICE), f"{_UPDATE}."),
        (
            _HOLIDAYS,
            r"Update openalgo (pip install -U openalgo) for a calendar with the \g<year> "
            "holidays: bt.live follows the calendar built into openalgo.",
        ),
        (_phrase(SNAPSHOT_SHARE), ""),
        # bt.live takes no instrument, so the terms are what it lacks, not what to state
        # (review round 1 of unit N5e, finding 7); LIVE_ADVICE says what to do.
        (_phrase(SYMBOLS_ROW_STATES), "so bt.live cannot trade it without the"),
    ),
}

__all__ = [
    "BACKTEST",
    "DELIVERY_ADVICE",
    "DELIVERY_EXIT",
    "HOLIDAY_LIST_ADVICE",
    "HOW_TO_SUPPLY",
    "INSTRUMENT_FROM",
    "INSTRUMENT_KEYWORDS",
    "LIVE",
    "LIVE_ADVICE",
    "MULTIPLIER_UNIT",
    "OPTION_KEYWORDS",
    "PAST_AS_OF_ADVICE",
    "PHYSICAL_SETTLEMENT",
    "RUN_ADVICE",
    "RUN_WORDS",
    "SNAPSHOT_SHARE",
    "SYMBOLS_ROW_STATES",
    "UNVERIFIED_ADVICE",
]
