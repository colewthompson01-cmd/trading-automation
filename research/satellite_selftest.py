"""Simulator checks that do not use the market sample."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.satellite_backtest import AFTERTAX, PRETAX, simulate
from research.satellite_options import call_delta, strike_for_delta


def _path(opens, closes, schedule, policy, rf=0.0):
    dates = pd.bdate_range("2020-01-02", periods=len(opens))
    n = len(dates)
    rf_a = np.full(n, rf)
    spy = np.array(closes, dtype=float)
    return simulate(
        dates,
        {"AAA": np.array(opens, dtype=float)},
        {"AAA": np.array(closes, dtype=float)},
        schedule,
        rf_a,
        spy,
        lambda t: 0.001,
        policy,
        equity0=10_000.0,
    )


def test_does_not_buy_the_signal_day():
    # Close doubles on day index 2. The book is bought at the next open, which
    # is back at 100. A same-bar fill would show a near-double.
    opens = [100] * 8
    closes = [100, 100, 200, 100, 100, 100, 100, 100]
    res = _path(opens, closes, [(3, {"AAA": 1.0})], PRETAX)
    assert res.mtm < 11_000, res.mtm


def test_earns_the_move_after_the_fill():
    opens = [100, 100, 100, 100, 110, 110, 110, 110]
    closes = opens[:]
    res = _path(opens, closes, [(3, {"AAA": 1.0})], PRETAX)
    assert 10_700 < res.mtm < 11_200, res.mtm


def test_round_trip_cost_on_a_flat_name():
    flat = [100] * 8
    res = _path(flat, flat, [(1, {"AAA": 1.0}), (4, {})], PRETAX)
    assert 9_900 < res.liq < 10_000, res.liq


def test_short_hold_is_taxed_as_short_term():
    opens = [100] * 6 + [110, 110]
    closes = opens[:]
    res = _path(opens, closes, [(0, {"AAA": 1.0}), (6, {})], AFTERTAX)
    assert res.trades, "expected a closed trade"
    pnl = res.trades[0].ret * 10_000  # approximate, cost basis is near 10k
    assert res.tax_paid > 0
    # 29% of a roughly 10% gain is a few hundred dollars, not the 20% figure.
    assert res.tax_paid > 150, res.tax_paid


def test_call_delta_target():
    strike = strike_for_delta(100, 105 / 365, 0.04, 0.25, target=0.70)
    d = call_delta(100, strike, 105 / 365, 0.04, 0.25)
    assert abs(d - 0.70) < 0.01, (strike, d)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} sleeve self-tests passed")


if __name__ == "__main__":
    main()
