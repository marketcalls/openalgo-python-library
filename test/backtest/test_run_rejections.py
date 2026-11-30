"""Rejected orders are reported: one warning per reject code that occurred, with how many
of the run's orders it refused, when the first was decided (IST), what the code means and
what to do; and a line in `print(result)`. Orders refused by the MIS entry window are the
window working: their line gives the window's times and says they were not placed, as the
window intends.

The runs use the bars of `accounting_runs`: one NSE session on 2026-11-04 in 1-minute
bars (a 15-minute strategy decides at 09:30, 09:45, ...), and the daily bars of
2026-11-02 to 2026-11-04 (a daily strategy decides at each 15:30 close). Capital is
10,00,000 and every price is near 1,000.00.
"""

from typing import Any

import pandas as pd
import pytest
from accounting_runs import (
    CAPITAL,
    NIFTY_FUTURE,
    at,
    daily_bars,
    round_trip,
    session_bars,
)

import openalgo.backtest as bt
from openalgo.backtest._reject_reasons import PRODUCT_RULE_CASES, REASONS, RUN_RULE_CODES
from openalgo.backtest._rejections import entry_window_warning, reject_warnings
from openalgo.backtest.reference import Instrument

# Every code the kernel can reject an order with (`RejectCode` in
# rust/oa_bt/src/exec/checks.rs): those of its checks, "venue", a live session's broker
# refusing an order, "exit_cover", a live session's reduce-only order that would leave
# more units resting to close a position than it has, "live_lock" and "live_in_flight",
# a live session's entry gates, "delay_past_close", an order a run's delay held past
# the last close it could fill after, "account_margin" and "account_loss_gate", a
# portfolio run's account refusing an opening fill its free cash cannot cover and an
# entry after its daily loss limit, "group_other_side" and "shared_resting", a live
# session's gates on an instrument several of its strategies trade, and the daily limits
# of 18-multi-strategy 2.5a: "trade_limit", "account_trade_limit", "daily_profit_gate",
# "account_profit_gate" and "order_value_limit", and "contract_expiring", an entry on a
# derivatives contract after its positional exit. `RejectCode::RateLimit`
# is left out: no kernel check makes it, because no order rate limit is enforced in a
# backtest.
KERNEL_REJECT_CODES = {
    "quantity_rule",
    "tick",
    "freeze_qty",
    "product_rule",
    "margin",
    "entry_window",
    "market_closed",
    "daily_loss_gate",
    "cooldown",
    "max_positions",
    "halted",
    "instrument_unknown",
    "reverse_not_allowed",
    "scale_in_limit",
    "venue",
    "exit_cover",
    "live_lock",
    "live_in_flight",
    "delay_past_close",
    "account_margin",
    "account_loss_gate",
    "group_other_side",
    "shared_resting",
    "trade_limit",
    "account_trade_limit",
    "daily_profit_gate",
    "account_profit_gate",
    "order_value_limit",
    "contract_expiring",
}
NIFTY_INDEX = Instrument(
    symbol="NIFTY", exchange="NSE_INDEX", kind="index", tick_size=0.05, settlement="none"
)
MARGIN_ADVICE = (
    "raise capital, lower the size, or set size_caps, for example size_caps = "
    "bt.size.caps(leverage=1) for a position of at most 1x the equity"
)
DELIVERY_SHORT = (
    "a delivery (CNC) short is not allowed in Indian cash markets; short a stock intraday "
    "with MIS, or trade futures"
)


def rejection_warnings(result: bt.Result) -> list[str]:
    return [text for text in result.warnings if "rejected with reject_code" in text]


class BuysTwice(bt.Strategy):
    """Buys 5,000 shares (50,00,000 at 1,000.00) at its first two bar closes."""

    symbol, exchange, interval = "SBIN", "NSE", "15m"

    def on_bar(self, bar):
        if len(self.close) <= 2:
            self.buy(qty=5_000)


class BuysFourTimes(bt.Strategy):
    """Buys 10 shares at each of its first four bar closes (09:30 to 10:15)."""

    symbol, exchange, interval = "SBIN", "NSE", "15m"

    def on_bar(self, bar):
        if len(self.close) <= 4:
            self.buy(qty=10)


class SellsToOpen(bt.Strategy):
    """A daily stock strategy that sells 10 shares at every close while flat."""

    symbol, exchange, interval = "SBIN", "NSE", "D"

    def on_bar(self, bar):
        if self.position.is_flat:
            self.sell(qty=10)


def intraday(strategy: type, **settings) -> bt.Result:
    arguments = {"data": session_bars(), "capital": CAPITAL, "base": "1m", "product": "MIS"}
    return bt.backtest(strategy, costs=None, slippage=0, **arguments, **settings)


def test_every_kernel_reject_code_has_a_meaning_and_what_to_do():
    # The product rule has one meaning per case; the entry window's line is its own.
    assert set(REASONS) | {"product_rule", "entry_window"} == KERNEL_REJECT_CODES
    assert set(PRODUCT_RULE_CASES) == {"delivery_short", "gtt_on_mis", "index"}


def test_the_daily_limits_refuse_as_rules_working():
    # A cap or target refusing an entry is the limit working, told in result.warnings
    # only, as the entry window is (18-multi-strategy 2.5a rule 9).
    daily = {"trade_limit", "account_trade_limit", "daily_profit_gate", "account_profit_gate"}
    assert daily | {"order_value_limit"} <= RUN_RULE_CODES


def test_an_entry_after_a_contracts_positional_exit_is_the_expiry_rule_working():
    assert "contract_expiring" in RUN_RULE_CODES


def test_the_accounts_loss_gate_is_a_rule_working_and_its_margin_refusal_is_not():
    # The end-of-run notice leaves out the refusals of a run rule working as it intends:
    # the account's daily loss limit is one, the account running short of margin is not.
    assert "account_loss_gate" in RUN_RULE_CODES
    assert "account_margin" not in RUN_RULE_CODES


def test_an_order_rejected_for_margin_is_a_warning_with_what_to_do():
    # 5,000 shares at 1,000.00 on delivery need 50,00,000 against 10,00,000 of cash.
    result = round_trip({"qty": 5_000}, costs=None, slippage=0, product="CNC")
    assert rejection_warnings(result) == [
        "1 of 1 order was rejected with reject_code 'margin' (result.orders), decided at "
        "2026-11-04 09:30 IST: the margin the order needed was more than the free cash; "
        + MARGIN_ADVICE
    ]


def window_warnings(result: bt.Result) -> list[str]:
    return [text for text in result.warnings if "outside the MIS entry window" in text]


def test_each_reject_code_gets_one_warning_in_the_order_it_first_occurred():
    # 09:30: 5,000 shares on MIS at 1x need 50,00,000 (margin), then 5,000 again at
    # 09:45 (margin).
    result = intraday(BuysTwice)
    texts = rejection_warnings(result)
    assert [text.split("'")[1] for text in texts] == ["margin"]
    assert texts[0].startswith("2 of 2 orders were rejected with reject_code 'margin'")


def test_an_order_outside_the_entry_window_is_told_as_the_window_working():
    # 09:30: margin. 09:45: after the 09:40 entry cut-off, with the window's times.
    result = intraday(BuysTwice, entry_until="09:40")
    assert [text.split("'")[1] for text in rejection_warnings(result)] == ["margin"]
    assert window_warnings(result) == [
        "1 of 2 orders was outside the MIS entry window, 09:15 to 09:40 (entry_from to "
        "entry_until), and was not placed, as the window intends (reject_code "
        "'entry_window' in result.orders), decided at 2026-11-04 09:45 IST"
    ]


def test_many_orders_outside_the_entry_window_are_one_line():
    result = intraday(BuysFourTimes, entry_until="09:20")
    assert rejection_warnings(result) == []
    assert window_warnings(result) == [
        "4 of 4 orders were outside the MIS entry window, 09:15 to 09:20 (entry_from to "
        "entry_until), and were not placed, as the window intends (reject_code "
        "'entry_window' in result.orders), the first decided at 2026-11-04 09:30 IST"
    ]


def test_the_entry_window_line_follows_the_window_the_run_used():
    # The 09:30 entry is before the window opens and the 10:15 add after it closes;
    # the 09:45 entry and the 10:00 add are inside it.
    result = intraday(BuysFourTimes, entry_from="09:40", entry_until="10:05")
    assert window_warnings(result) == [
        "2 of 4 orders were outside the MIS entry window, 09:40 to 10:05 (entry_from to "
        "entry_until), and were not placed, as the window intends (reject_code "
        "'entry_window' in result.orders), the first decided at 2026-11-04 09:30 IST"
    ]


def test_a_daily_stock_strategy_that_sells_to_open_is_told_delivery_cannot_be_shorted():
    result = bt.backtest(SellsToOpen, data=daily_bars(), capital=CAPITAL, costs=None, slippage=0)
    assert result.trades.empty
    assert rejection_warnings(result) == [
        "3 of 3 orders were rejected with reject_code 'product_rule' (result.orders), the "
        "first decided at 2026-11-02 15:30 IST: " + DELIVERY_SHORT
    ]


def test_a_short_condition_on_delivery_is_told_delivery_cannot_be_shorted():
    shorts = bt.from_arrays(
        None, None, shorts=[True, True, True], symbol="SBIN", exchange="NSE", interval="D",
        qty=10,
    )  # fmt: skip
    result = bt.backtest(shorts, data=daily_bars(), capital=CAPITAL, costs=None, slippage=0)
    (text,) = rejection_warnings(result)
    assert text.endswith(": " + DELIVERY_SHORT)


class SellsTheIndex(bt.Strategy):
    """A daily strategy on an index that sells 10 units at every close while flat, on
    CNC (a daily strategy's default product outside the derivatives exchanges)."""

    symbol, exchange, interval = "NIFTY", "NSE_INDEX", "D"

    def on_bar(self, bar):
        if self.position.is_flat:
            self.sell(qty=10)


def test_a_sale_of_an_index_on_delivery_is_told_an_index_cannot_be_traded():
    result = bt.backtest(
        SellsTheIndex,
        data=daily_bars(),
        instrument=NIFTY_INDEX,
        capital=CAPITAL,
        costs=None,
        slippage=0,
    )
    assert rejection_warnings(result) == [
        "3 of 3 orders were rejected with reject_code 'product_rule' (result.orders), the "
        "first decided at 2026-11-02 15:30 IST: an index cannot be traded; trade its futures "
        "or options"
    ]


def kernel_orders(*rows: dict[str, Any]) -> dict[str, list[Any]]:
    """The kernel's orders table (a list per column) holding `rows` in id order."""
    return {name: [row[name] for row in rows] for name in rows[0]}


def margin_rejection(decided_at: Any) -> dict[str, Any]:
    """An MIS buy of instrument 0, given in units, rejected for margin."""
    return {
        "instrument": 0,
        "reject_code": "margin",
        "decided_at": pd.Timestamp(decided_at).value,
        "side": "BUY",
        "product": "MIS",
        "validity": "DAY",
        "sizer": None,
    }


def test_an_mis_order_of_a_run_without_an_entry_window_is_told_the_calendars_window():
    # A delivery run states no entry_from or entry_until; its MIS orders had the window
    # the calendar sets for their session.
    refused = {**margin_rejection(at(15, 10)), "reject_code": "entry_window"}
    assert entry_window_warning(kernel_orders(refused), None, None) == (
        "1 of 1 order was outside the MIS entry window the calendar sets for each session, "
        "and was not placed, as the window intends (reject_code 'entry_window' in "
        "result.orders), decided at 2026-11-04 15:10 IST"
    )


def test_the_first_decided_at_is_the_earliest_decision_whatever_the_order_ids():
    # Order 0 was modified at 10:15, which moved its decision after order 1's at 09:45.
    orders = kernel_orders(margin_rejection(at(10, 15)), margin_rejection(at(9, 45)))
    (text,) = reject_warnings(orders, ["equity"])
    assert "the first decided at 2026-11-04 09:45 IST:" in text


def test_a_gtt_on_mis_is_told_to_use_cnc_or_nrml():
    result = round_trip(
        {"qty": 10, "price": 990.0, "validity": "gtt"}, costs=None, slippage=0, product="MIS"
    )
    assert rejection_warnings(result) == [
        "1 of 1 order was rejected with reject_code 'product_rule' (result.orders), decided "
        "at 2026-11-04 09:30 IST: MIS cannot hold a GTT order; place a GTT on CNC or NRML"
    ]


class SellsAtTheLastClose(bt.Strategy):
    """Buys one lot of the NIFTY future at its first 15-minute bar close, 09:30, and sells
    it at the close of its last bar, 15:30 to 15:40, the close of the NFO session of
    2026-11-04."""

    symbol, exchange, interval = NIFTY_FUTURE.symbol, "NFO", "15m"

    def on_bar(self, bar):
        if bar.time == at(9, 15):
            self.buy(qty=75)
        elif bar.time == at(15, 30):
            self.sell(qty=75)


@pytest.mark.parametrize(
    ("product", "settings"),
    [("NRML", {}), ("MIS", {"square_off": "15:40"})],
    ids=["NRML", "MIS held to the close"],
)
def test_an_order_decided_at_the_sessions_last_close_is_told_so_for_every_product(
    product, settings
):
    # The lead's ruling N5f-4: the refusal is worded by what it is, an order decided at
    # the session's last close on intraday bars, not as an MIS ("intraday") order.
    result = bt.backtest(
        SellsAtTheLastClose,
        data=session_bars(minutes=385),
        instrument=NIFTY_FUTURE,
        capital=CAPITAL,
        base="1m",
        product=product,
        costs=None,
        slippage=0,
        **settings,
    )

    assert rejection_warnings(result) == [
        "1 of 2 orders was rejected with reject_code 'market_closed' (result.orders), decided "
        "at 2026-11-04 15:40 IST: an order decided at the session's last close, on intraday "
        "bars, could only fill in the next session; stop placing orders on the session's "
        "last bar (check self.now)"
    ]


def test_print_shows_how_many_orders_were_rejected_by_code():
    result = intraday(BuysTwice, entry_until="09:40")
    assert "\n  rejected orders: 2 of 2 (margin 1, entry_window 1)\n" in repr(result)


def test_a_run_without_rejections_has_no_rejection_warning_or_line():
    result = round_trip({"qty": 10}, costs=None, slippage=0)
    assert rejection_warnings(result) == []
    assert "rejected orders" not in repr(result)
