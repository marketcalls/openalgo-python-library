"""The checks of the arguments of `bt.live` that belong to the session itself, not to a
strategy (16-session-design 1.2; split from `_plan_args`, the review of unit N5d, round 3,
so `live_arguments` keeps one job): `capital` given, `account_max_daily_loss`,
`alerts_to`, `account`, `live_dir`, `on_stop` (`ON_STOP`), `max_orders_per_second` and
`account_daily_profit_target`. Each refusal is a ConfigError naming what the argument
takes. Amounts are rupees.
"""

from __future__ import annotations

import os
from typing import Any

from .._risk_settings import rupees_amount
from ..errors import ConfigError
from ._order_rate import DEFAULT_ORDERS_PER_SECOND
from ._preflight_plan import positive_amount

#: What `on_stop` takes: flatten every leg before stopping, or keep the legs open with
#: their broker-held stops (16-session-design 3.3, decision 1 of its section 10.0), or
#: None, the default: flatten the MIS legs and keep the CNC and NRML ones with their GTTs
#: (20-positional-live 10.2, decision 11.8; an MIS-only session flattens every leg).
ON_STOP = (None, "flatten", "keep")


def session_options(
    capital: Any,
    account_max_daily_loss: Any,
    alerts_to: Any,
    account: Any,
    live_dir: Any,
    on_stop: Any,
) -> None:
    """The checks of the session's own arguments (`live_arguments`). Raises ConfigError
    for one it cannot use."""
    if capital is None:
        raise ConfigError(
            "bt.live needs capital=: the rupees allocated to each strategy, one number for "
            "every strategy or a dict by strategy class name (a risk limit, mandatory live)"
        )
    if account_max_daily_loss is not None and positive_amount(account_max_daily_loss) is None:
        raise ConfigError(
            "account_max_daily_loss takes a positive number of rupees for all strategies "
            f"together, or None, not {account_max_daily_loss!r}"
        )
    for name, value in (("alerts_to", alerts_to), ("account", account)):
        if value is not None and not (isinstance(value, str) and value.strip()):
            raise ConfigError(f"{name} takes a name (a non-blank string) or None, not {value!r}")
    if live_dir is not None and not isinstance(live_dir, str | os.PathLike):
        raise ConfigError(f"live_dir takes a folder path or None, not {live_dir!r}")
    if on_stop not in ON_STOP:
        raise ConfigError(
            "on_stop takes None (the default: exit the MIS positions and keep the CNC and "
            "NRML ones with their GTT stops), 'flatten' (exit every position, then stop) or "
            f"'keep' (leave the positions with their broker stops), not {on_stop!r}"
        )


def orders_per_second(value: Any) -> int:
    """`max_orders_per_second` checked: a whole number of order calls a second, at least
    1. Raises ConfigError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(
            "max_orders_per_second takes a whole number of order calls a second, at least 1 "
            f"({DEFAULT_ORDERS_PER_SECOND} by default: OpenAlgo's 10 less 2 for your own "
            f"orders), not {value!r}"
        )
    return value


def account_target(value: Any) -> Any:
    """`account_daily_profit_target` checked as rupees, or None. Raises ConfigError
    otherwise."""
    return rupees_amount(value, "account_daily_profit_target")


__all__ = ["ON_STOP", "account_target", "orders_per_second", "session_options"]
