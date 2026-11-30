"""The advice a reference error or warning gives, by who meets it (the lead's rulings N5c-4
(f) and N5e-3; review round 1 of unit N5c, finding 3): a caller of the public reference API
is told to supply the data with `load_tables` (a user file or a symbol-master snapshot), a
holiday list or a 'contract_dates' row; a run reads the built-in tables only, so it says
what that run can do instead. A `bt.backtest` run (and `bt.optimize`, `bt.walk_forward` and
`bt.robustness`, which take its arguments) is told to pass the instrument with
`instrument=` or a calendar with `calendar=`; a `bt.live` run, which takes neither, is told
to update openalgo. One rule makes every wording (`reference._store.run_advice`, inside a
run's `run_wording`).

Every case a run can meet, found in the reference package and its callers:

- errors: a row no table covers (`RowStore.missing`: lot sizes, expiry rules, MCX
  contracts, tick slabs, multipliers), a contract no table gives terms for
  (`_resolve._no_source_error`: MCX and currency options, BCD), an underlying the tables
  cannot tell (`_terms.underlying_kind`: a stock derivative), and an expiry placed in a
  year the calendar has no holiday list for (`expiry._template_error`);
- warnings: an unverified row and a row used past its table's checked date
  (`RowStore.note_use`).

The others name sources no run reads (a user row overriding a built-in one, a symbol-master
snapshot disagreeing with a table, a snapshot file), or give advice a run can follow
already (expiry dates placed on unverified calendar dates; a futures series the tables
cannot list, which says to pass the contracts with `instrument=`).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import re
import warnings

import pandas as pd
import pytest

import openalgo.backtest as bt
from openalgo.backtest import _futures, reference
from openalgo.backtest.calendar import Calendar, default_calendar
from openalgo.backtest.errors import ConfigError, ReferenceDataError
from openalgo.backtest.reference import Instrument, ReferenceDataWarning, default_tables
from openalgo.backtest.reference._rows import RefRow
from openalgo.backtest.reference._store import BACKTEST, LIVE, RowStore, run_advice, run_wording

#: The advice a backtest run gives, written out: the keywords of the Instrument (the lead's
#: ruling N5f-2), with the multiplier an MCX contract needs and the strike and option type
#: every option needs, and the settlement of a contract settled by delivery (review round 1
#: of unit N5f, finding 1).
RUN_ADVICE = (
    "Pass the instrument to the run with instrument=Instrument(symbol=..., exchange=..., "
    "kind=..., underlying=..., expiry=..., lot_size=..., tick_size=..., multiplier=...) "
    "(Instrument from openalgo.backtest.reference), where multiplier is the rupees of a "
    "one-rupee move per unit of quantity; an option also takes strike=... and "
    "option_type=..., and a contract settled by delivery (a stock future or option, an MCX "
    'delivery future) takes settlement="physical": the engine exits such a contract at the '
    "square-off of its last trading day (an MCX future: of the trading day before its tender "
    "period)."
)
#: The advice a live run gives, written out: bt.live takes no instrument= and no calendar=.
LIVE_ADVICE = (
    "bt.live reads only the reference tables built into openalgo: update openalgo (pip "
    "install -U openalgo); a contract they do not cover cannot be traded in bt.live yet."
)


class StockOption(bt.Strategy):
    """A strategy on an SBIN option on NFO: the reference tables do not say what SBIN is."""

    symbol, exchange, interval, product = "SBIN24NOV26600CE", "NFO", "D", "NRML"

    def on_bar(self, bar):
        pass


def test_the_public_api_keeps_the_load_tables_advice():
    with pytest.raises(ReferenceDataError) as refused:
        default_tables().underlying_type("SBIN", "NFO", dt.date(2026, 11, 16))

    assert "load_tables(user_files=[path])" in str(refused.value)


def test_a_backtest_run_gives_only_advice_a_run_can_follow():
    days = pd.date_range("2026-10-01", periods=40, freq="B", tz="Asia/Kolkata")
    bars = pd.DataFrame(
        {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 1000}, index=days
    )

    with pytest.raises(ReferenceDataError) as refused:
        bt.backtest(StockOption, data=bars, capital=100000, start="2026-10-15", end="2026-11-20")

    assert str(refused.value) == (
        "Whether SBIN on NFO is an index, a stock or an ETF is not known on 2026-10-15: no "
        f"'underlyings' row covers it. {RUN_ADVICE}"
    )


@pytest.mark.parametrize("symbol", ["SBIN24NOV26FUT", "SBIN24NOV26600CE"], ids=["future", "option"])
def test_a_backtest_of_a_named_stock_derivative_names_the_keywords_and_its_settlement(symbol):
    # The lead's ruling N5f-2: passed as advised, a stock future or option is exited at the
    # square-off of its last trading day, not settled in cash at expiry.
    days = pd.date_range("2026-10-01", periods=40, freq="B", tz="Asia/Kolkata")
    bars = pd.DataFrame(
        {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 1000}, index=days
    )
    named = type("Named", (StockOption,), {"symbol": symbol})

    with pytest.raises(ReferenceDataError) as refused:
        bt.backtest(named, data=bars, capital=100000, start="2026-10-15", end="2026-11-20")

    words = str(refused.value)
    assert words.endswith(RUN_ADVICE)
    assert "figure" not in words


def advised_keywords(words: str) -> list[str]:
    """The Instrument keywords `words` advise to give, "name=..." each."""
    return re.findall(r"(\w+)=\.\.\.", words)


def test_a_stock_option_passed_as_the_advice_says_is_an_instrument():
    # Review round 1 of unit N5f, finding 1: an option is refused without its strike and
    # option type. The terms are SBIN24NOV26600CE's, with a lot of 750 and a tick of 0.05.
    with pytest.raises(ReferenceDataError) as refused:
        bt.backtest(StockOption, data=daily_bars(), capital=100000, start="2026-10-15")
    terms = {
        "symbol": StockOption.symbol,
        "exchange": "NFO",
        "kind": "option",
        "underlying": "SBIN",
        "expiry": dt.date(2026, 11, 24),
        "lot_size": 750,
        "tick_size": 0.05,
        "multiplier": 1.0,
        "strike": 600.0,
        "option_type": "CE",
    }

    advised = advised_keywords(str(refused.value))
    option = Instrument(**{name: terms[name] for name in advised}, settlement="physical")

    assert (option.strike, option.option_type) == (600.0, "CE")


CAPITAL = 10_000_000


class GoldFuture(bt.Strategy):
    """Buys one unit (1 kg) of the December 2026 GOLD future on MCX at its first close."""

    symbol, exchange, interval, product = "GOLD05DEC26FUT", "MCX", "D", "NRML"

    def on_bar(self, bar):
        if self.position.is_flat:
            self.buy(qty=1)


def gold_bars() -> pd.DataFrame:
    """Daily bars of the MCX sessions from 2026-10-01 to 2026-11-20 at 1,00,000 rupees per
    10 grams, the last one closing 100 rupees higher."""
    days = default_calendar().sessions("MCX", "2026-10-01", "2026-11-20")["date"]
    index = pd.DatetimeIndex([pd.Timestamp(day, tz="Asia/Kolkata") for day in days])
    bars = pd.DataFrame(
        {"open": 100_000.0, "high": 100_100.0, "low": 100_000.0, "close": 100_000.0}, index=index
    )
    bars["volume"] = 1_000.0
    bars.loc[index[-1], "close"] = 100_100.0
    return bars


def gold_run(**settings) -> tuple[float, list[str]]:
    """The equity at the end of a backtest of `GoldFuture` from 2026-10-15, rupees, and
    the ReferenceDataWarnings it issued."""
    span = {"start": ON.isoformat(), "end": "2026-11-20", "costs": None, "slippage": 0}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = bt.backtest(GoldFuture, data=gold_bars(), capital=CAPITAL, **span, **settings)
    found = [str(w.message) for w in caught if w.category is ReferenceDataWarning]
    return float(result.equity["equity_rupees"].iloc[-1]), found


def test_an_mcx_future_passed_as_the_advice_says_trades_as_the_tables_one(monkeypatch):
    # Review round 1 of unit N5f, finding 1: GOLD trades per kg and is quoted per 10 grams
    # (mcx_contracts.csv: lot 1, multiplier 100), so the unit bought at the 1,00,000 open
    # gains 100 x 100 = 10,000 rupees on the last close. Built from the keywords the run's
    # advice names, with the tables' terms, the instrument gains the same.
    fresh = reference.ReferenceTables()
    monkeypatch.setattr(reference, "default_tables", lambda: fresh)
    from_tables, found = gold_run()
    advice = next(words for words in found if "instrument=Instrument(" in words)
    terms = fresh.instrument(GoldFuture.symbol, "MCX", ON)

    advised = {name: getattr(terms, name) for name in advised_keywords(advice)}
    as_advised, _ = gold_run(instrument=Instrument(**advised, settlement=terms.settlement))

    assert as_advised == from_tables == CAPITAL + 10_000


class NiftyFutures(bt.Strategy):
    """The current-month NIFTY future, rolled `roll` sessions before each expiry."""

    underlying, exchange, interval = "NIFTY", "NFO", "D"

    def on_bar(self, bar):
        pass


#: The warning of November's expiry, a date after the expiry rules were last checked, up
#: to its advice.
NOVEMBER_PAST_CHECK = (
    "reference data: expiry_rules[NIFTY NFO monthly] 2025-09-01 to open (builtin, verified) "
    "was last checked on 2026-11-12 and is being used for 2026-11-24. The exchange may have "
    "changed it since: "
)


def reference_warnings(call):
    """The ReferenceDataWarnings `call()` issues."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if w.category is ReferenceDataWarning]


def test_a_backtest_runs_reference_warning_gives_only_advice_a_run_can_follow(monkeypatch):
    # From 2026-10-01 to 2026-11-12 with roll=10, the run moves to December ten sessions
    # before November's 2026-11-24 expiry, which the tables were checked up to 2026-11-12.
    fresh = reference.ReferenceTables()
    monkeypatch.setattr(reference, "default_tables", lambda: fresh)
    days = pd.date_range("2026-09-01", "2026-11-12", freq="B", tz="Asia/Kolkata")
    bars = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000}, index=days
    )
    contracts = ("NIFTY27OCT26FUT", "NIFTY23NOV26FUT", "NIFTY29DEC26FUT")

    found = reference_warnings(
        lambda: bt.backtest(
            NiftyFutures,
            data=dict.fromkeys(contracts, bars),
            capital=1_000_000,
            start="2026-10-01",
            end="2026-11-12",
            costs=None,
            slippage=0,
            roll=10,
        )
    )

    assert found == [f"{NOVEMBER_PAST_CHECK}update openalgo. {RUN_ADVICE}"]


def test_the_public_api_keeps_the_load_tables_advice_in_its_warnings(monkeypatch):
    fresh = reference.ReferenceTables()
    monkeypatch.setattr(reference, "default_tables", lambda: fresh)
    plan = type(
        "Plan", (), {"exchange": "NFO", "start": dt.date(2026, 10, 1), "end": dt.date(2026, 11, 12)}
    )
    arguments = {"instrument": None, "roll": 10}

    found = reference_warnings(
        lambda: _futures.resolve_futures(NiftyFutures, plan, arguments, default_calendar())
    )

    assert found == [
        f"{NOVEMBER_PAST_CHECK}update openalgo, or supply a user file or a symbol-master snapshot."
    ]


# --- every case a run can meet, by run (the lead's ruling N5e-3) -----------------------------

ON = dt.date(2026, 10, 15)
#: What a backtest says of an option on MCX up to its advice: no table gives MCX option
#: terms.
MCX_OPTION = (
    "No lot_size is known for CRUDEOIL16DEC266000CE on MCX on {day}. The built-in tables "
    "cover NFO and BFO contracts, MCX futures and NSE currency futures on USDINR, EURINR, "
    "GBPINR and JPYINR only. Elsewhere the lot unit differs between brokers, so the "
    "instrument must state lot_size, multiplier (rupees per one-rupee move per unit of "
    "quantity) and settlement for the exact contract. "
)
#: What bt.live says of it from the sentence after the built-in tables, which takes no
#: instrument (review round 1 of unit N5e, finding 7).
MCX_OPTION_LIVE = (
    "Elsewhere the lot unit differs between brokers, so bt.live cannot trade it without the "
    "lot_size, multiplier (rupees per one-rupee move per unit of quantity) and settlement for "
    "the exact contract. "
)
#: The words for an expiry of NIFTY on a calendar without a holiday list for 2026, up to
#: the date it could not place.
NO_HOLIDAY_LIST = "The calendar has no holiday list for NFO in 2026 (coverage 'template')"
#: Each run's advice for it.
HOLIDAY_LIST_ADVICE = {
    BACKTEST: (
        "Pass a calendar with the 2026 holidays as calendar=, for example "
        "Calendar.from_openalgo(client, [2026]) (Calendar from openalgo.backtest.calendar), "
        "or pass the contract with instrument=Instrument(...) (Instrument from "
        "openalgo.backtest.reference) with its expiry and last trading day."
    ),
    LIVE: (
        "Update openalgo (pip install -U openalgo) for a calendar with the 2026 holidays: "
        "bt.live follows the calendar built into openalgo."
    ),
}


class McxOption(bt.Strategy):
    """A strategy on a crude oil option on MCX, whose terms no reference table gives."""

    symbol, exchange, interval, product = "CRUDEOIL16DEC266000CE", "MCX", "D", "NRML"

    def on_bar(self, bar):
        pass


class NiftyNovember(bt.Strategy):
    """A strategy on the November 2026 NIFTY future."""

    symbol, exchange, interval, product = "NIFTY24NOV26FUT", "NFO", "D", "NRML"

    def on_bar(self, bar):
        pass


def daily_bars() -> pd.DataFrame:
    days = pd.date_range("2026-10-01", "2026-11-20", freq="B", tz="Asia/Kolkata")
    return pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000}, index=days
    )


def refusal(run, strategy, **settings) -> str:
    """The words of the ReferenceDataError `run` (bt.backtest, bt.optimize) of `strategy`
    from 2026-10-15 raises."""
    span = {"start": ON.isoformat(), "end": "2026-11-20"}
    with pytest.raises(ReferenceDataError) as refused:
        run(strategy, data=daily_bars(), capital=1_000_000, **span, **settings)
    return str(refused.value)


def test_a_backtest_of_a_contract_no_table_gives_terms_for_says_to_pass_its_instrument():
    assert refusal(bt.backtest, McxOption) == MCX_OPTION.format(day=ON) + RUN_ADVICE


def test_a_backtest_without_a_holiday_list_says_to_pass_a_calendar_or_the_contract():
    words = refusal(bt.backtest, NiftyNovember, calendar=Calendar(builtin=False))

    assert words.startswith(NO_HOLIDAY_LIST)
    assert words.endswith(HOLIDAY_LIST_ADVICE[BACKTEST])
    assert "contract_dates" not in words


class SweptMcxOption(McxOption):
    """`McxOption` with a parameter to sweep."""

    days = bt.param(1, (1, 2))


def test_a_sweep_gives_the_advice_of_a_backtest():
    words = refusal(bt.optimize, SweptMcxOption, workers=1)

    assert words == MCX_OPTION.format(day=ON) + RUN_ADVICE


def test_a_walk_forward_gives_the_advice_of_a_backtest():
    # Review round 1 of unit N5e, finding 9: its folds are backtests of their own windows.
    words = refusal(bt.walk_forward, SweptMcxOption, workers=1)

    assert words.endswith(RUN_ADVICE)
    assert "load_tables" not in words


def test_the_robustness_checks_give_the_advice_of_a_backtest():
    words = refusal(bt.robustness, McxOption, workers=1, checks="quick")

    assert words == MCX_OPTION.format(day=ON) + RUN_ADVICE


def test_a_live_run_never_advises_an_argument_bt_live_refuses():
    # bt.live resolves the instruments of its plan before it reads the client; the day in
    # the words is today's, so the words are compared from the sentence after it.
    with pytest.raises(ReferenceDataError) as refused:
        bt.live(McxOption, None, capital=1_000_000, max_daily_loss=10_000)

    words = str(refused.value)
    assert words.endswith(MCX_OPTION_LIVE + LIVE_ADVICE)
    assert "instrument" not in words


@pytest.mark.parametrize(("run", "advice"), [(BACKTEST, RUN_ADVICE), (LIVE, LIVE_ADVICE)])
def test_a_row_no_table_covers_gives_the_runs_advice(run, advice):
    missing = RowStore().missing("expiry_rules", ("NIFTY", "NFO", "monthly"), ON)

    assert run_advice(str(missing), run) == (
        "No 'expiry_rules' reference row covers underlying=NIFTY, exchange=NFO, "
        f"series=monthly on 2026-10-15. The 'expiry_rules' table has no rows. {advice}"
    )


@pytest.mark.parametrize("run", [BACKTEST, LIVE])
def test_an_expiry_in_a_year_without_a_holiday_list_gives_the_runs_advice(run):
    with pytest.raises(ReferenceDataError) as refused:
        default_tables().instrument("NIFTY24NOV26FUT", "NFO", ON, calendar=Calendar(builtin=False))

    words = run_advice(str(refused.value), run)
    assert words.startswith(NO_HOLIDAY_LIST)
    assert words.endswith(HOLIDAY_LIST_ADVICE[run])


@pytest.mark.parametrize(("run", "advice"), [(BACKTEST, RUN_ADVICE), (LIVE, LIVE_ADVICE)])
def test_an_underlying_the_tables_cannot_tell_names_no_snapshot_in_a_run(run, advice):
    with pytest.raises(ReferenceDataError) as refused:
        default_tables().underlying_type("SBIN", "NFO", ON)

    assert run_advice(str(refused.value), run) == (
        "Whether SBIN on NFO is an index, a stock or an ETF is not known on 2026-10-15: no "
        f"'underlyings' row covers it. {advice}"
    )


def unverified_row() -> RefRow:
    """A built-in lot size row of NIFTY, unverified."""
    return RefRow(
        table="lot_sizes",
        key=("NIFTY", "NFO"),
        valid_from=dt.date(2026, 1, 1),
        valid_to=None,
        values={"lot_size": 65},
        source="a circular",
        status="unverified",
        origin="builtin",
    )


def use_warnings(run: str | None) -> list[str]:
    """The warnings of a use on 2026-10-15 of `unverified_row`, in a table checked up to
    2026-03-31, inside a run's wording (None: a caller of the API)."""
    store = RowStore()
    store.set_as_of("lot_sizes", dt.date(2026, 3, 31))
    wording = contextlib.nullcontext() if run is None else run_wording(run)
    with wording:
        return reference_warnings(lambda: store.note_use(unverified_row(), ON))


#: The two warnings' words up to their advice.
UNVERIFIED = (
    "reference data: lot_sizes[NIFTY NFO] 2026-01-01 to open (builtin, unverified) is "
    "unverified (source: a circular). "
)
PAST_CHECK = (
    "reference data: lot_sizes[NIFTY NFO] 2026-01-01 to open (builtin, unverified) was last "
    "checked on 2026-03-31 and is being used for 2026-10-15. The exchange may have changed "
    "it since: "
)


@pytest.mark.parametrize(
    ("run", "unverified", "past_check"),
    [
        (
            None,
            "Confirm it against the exchange circular, or override it with a user file or a "
            "symbol-master snapshot.",
            "update openalgo, or supply a user file or a symbol-master snapshot.",
        ),
        (
            BACKTEST,
            f"Confirm it against the exchange circular. {RUN_ADVICE}",
            f"update openalgo. {RUN_ADVICE}",
        ),
        (
            LIVE,
            "Confirm it against the exchange circular; bt.live reads only the reference tables "
            "built into openalgo, so if it differs, update openalgo (pip install -U openalgo) "
            "before trading it.",
            "update openalgo (pip install -U openalgo).",
        ),
    ],
    ids=["api", "backtest", "live"],
)
def test_an_unverified_row_and_a_row_past_its_check_give_each_callers_advice(
    run, unverified, past_check
):
    assert use_warnings(run) == [UNVERIFIED + unverified, PAST_CHECK + past_check]


def test_the_api_words_come_back_when_a_run_ends():
    with run_wording(LIVE):
        pass

    assert use_warnings(None)[0].endswith("or a symbol-master snapshot.")


def test_a_run_of_no_known_kind_is_refused():
    with pytest.raises(ConfigError, match="'paper'"), run_wording("paper"):
        pass
