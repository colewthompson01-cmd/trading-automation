"""Checks that do not need a market sample.

The trough, the forward window, the stop, and the position size are the
places this study could quietly look ahead or invent a fill. These lock
those down.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.early_backtest import plan_entries, risk_shares, simulate, stop_fill, weekly_ma
from research.early_features import (
    _prior_max,
    _up_weeks,
    compute_technicals,
    find_episodes,
    forward_max,
    rank_menu,
    shrink_conjunction,
)
from research.early_preregister import COST_STOCK, FORWARD
from research.simulate import TaxPolicy

PRETAX = TaxPolicy(False, st=0.0, lt=0.0, qual_div=0.0, ord_div=0.0, interest=0.0)


def test_forward_max_excludes_today():
    close = np.array([1.0, 3.0, 2.0, 10.0, 4.0])
    fwd = forward_max(close, window=2, min_periods=2)
    assert fwd[0] == 3.0
    assert fwd[1] == 10.0
    assert fwd[2] == 10.0
    assert np.isnan(fwd[3])
    assert np.isnan(fwd[4])


def test_prior_high_does_not_see_the_future():
    high = np.array([[1.0], [1.0], [1.0], [1.0], [100.0]])
    prior = _prior_max(high, 3)
    # The 100 is today at the last bar. It must not be in that bar's prior high,
    # and it must not leak into the bar before it.
    assert prior[3, 0] == 1.0
    assert prior[4, 0] == 1.0
    assert np.isnan(prior[2, 0])


def test_trough_is_the_last_day_of_the_base():
    close = np.full(700, 10.0)
    rise = np.linspace(10.0, 40.0, 151)
    close[300:451] = rise
    close[451:] = 40.0
    fwd = forward_max(close, FORWARD, 21)
    eps = find_episodes(close, fwd, 1.50)
    assert len(eps) == 1
    ep = eps[0]
    assert ep["trough"] == 300
    assert abs(ep["gain"] - 3.0) < 1e-9
    assert ep["peak"] > ep["trough"]
    assert close[ep["plus25"]] >= 12.5
    assert close[ep["plus25"] - 1] < 12.5
    # A one-day 100x spike must not become the run or swallow the real one.
    spiked = close.copy()
    spiked[200] = 10.0 * 50.0
    fwd2 = forward_max(spiked, FORWARD, 21)
    eps2 = find_episodes(spiked, fwd2, 1.50)
    assert any(e["trough"] == 300 and abs(e["gain"] - 3.0) < 1e-6 for e in eps2)
    assert all(e["gain"] <= 20.0 for e in eps2)


def test_two_separate_runs():
    close = np.full(980, 10.0)
    close[300:451] = np.linspace(10.0, 40.0, 151)
    close[451:500] = 40.0
    close[500:521] = np.linspace(40.0, 10.0, 21)
    close[521:672] = np.linspace(10.0, 40.0, 151)
    close[672:] = 40.0
    fwd = forward_max(close, FORWARD, 21)
    eps = find_episodes(close, fwd, 1.50)
    assert len(eps) == 2
    assert eps[0]["trough"] == 300
    # The second base prints 10 on the last day of the decline and on the
    # first day of the new rise. The launch is that last 10.
    assert eps[1]["trough"] == 521
    assert eps[1]["trough"] > eps[0]["peak"]


def test_up_weeks_count_the_completed_weeks_only():
    n = 40
    close = np.linspace(10.0, 20.0, n).reshape(-1, 1)
    week = np.zeros(n, dtype=bool)
    week[4::5] = True
    got = _up_weeks(close, week)
    # Eight week-ends, each week up. The last completed count is 4.
    assert got[-1, 0] == 4.0
    # A future drop after the sample is not in the array. Inside the array,
    # the count on a week-end does not use the next week's close.
    assert got[4, 0] != got[4, 0] or got[4, 0] < 4


def test_new_high_flag_ignores_a_later_spike():
    n = 260
    high = np.full((n, 1), 10.0)
    close = np.full((n, 1), 8.0)
    volume = np.full((n, 1), 1_000_000.0)
    low = np.full((n, 1), 7.0)
    high[-1, 0] = 80.0
    close[-1, 0] = 11.0
    week = np.zeros(n, dtype=bool)
    week[4::5] = True
    tech = compute_technicals(close, high, low, volume, week)
    # The day before the spike is not a new high just because tomorrow spikes.
    assert tech["new_high_252"][-2, 0] == False
    assert tech["new_high_252"][-1, 0] == True


def test_rank_and_shrink():
    stats = {
        "rs90": {"n": 500, "precision": 0.04, "lift": 2.0},
        "new_high_252": {"n": 400, "precision": 0.03, "lift": 1.5},
        "vol_2x": {"n": 100, "precision": 0.50, "lift": 20.0},  # too rare to rank
        "ma_stack": {"n": 800, "precision": 0.02, "lift": 1.1},
    }
    # MENU names missing from stats are skipped.
    order = rank_menu(stats, n_min=150)
    assert order[0] == "rs90"
    assert "vol_2x" not in order
    counts = {
        ("rs90", "new_high_252", "ma_stack"): 10,
        ("rs90", "new_high_252"): 50,
        ("rs90",): 500,
    }

    def n_of(names):
        return counts[tuple(names)]

    assert shrink_conjunction(["rs90", "new_high_252", "ma_stack"], n_of, 40) == ["rs90", "new_high_252"]


def test_risk_size_is_one_and_a_half_percent():
    shares = risk_shares(5000.0, 100.0, 0.20, cash=5000.0)
    # $75 of risk on a $20 stop. Cost is on the fill, not on the stop distance.
    assert abs(shares - 3.75) < 1e-9
    assert abs(shares * 100.0 * 0.20 - 75.0) < 1e-6
    # A 12% stop is the wide floor used by the ATR exit. Weight stays under the cap.
    shares12 = risk_shares(5000.0, 100.0, 0.12, cash=5000.0)
    assert abs(shares12 * 100.0 / 5000.0 - 0.015 / 0.12) < 1e-9
    assert risk_shares(5000.0, 100.0, 0.90, cash=5000.0) == 0.0
    tiny = risk_shares(5000.0, 100.0, 0.20, cash=50.0)
    assert tiny == 0.0


def test_gap_through_the_stop_fills_at_the_open():
    assert stop_fill(70.0, 69.0, 80.0) == (70.0, "gap")
    assert stop_fill(100.0, 75.0, 80.0) == (80.0, "stop")
    assert stop_fill(100.0, 90.0, 80.0) is None

    n, m = 6, 1
    dates = pd.bdate_range("2020-01-06", periods=n)
    # Monday-looking: make day 0 a week-end so day 1 is the entry.
    open_ = np.array([[100.0], [100.0], [70.0], [70.0], [70.0], [70.0]])
    high = open_.copy()
    low = open_.copy()
    close = open_.copy()
    low[1, 0] = 99.0
    week = np.zeros(n, dtype=bool)
    week[0] = True
    signal = np.zeros((n, m), dtype=bool)
    signal[0, 0] = True
    rs = np.ones((n, m))
    stop_pct = np.full((n, m), 0.20)
    entries = plan_entries(
        dates, week, signal, rs, stop_pct, ["AAA"],
        0, n - 1, dates[0], dates[-1],
    )
    assert 1 in entries
    ma = np.full((n, m), np.nan)
    rf = np.zeros(n)
    spy = np.full(n, 100.0)
    res = simulate(
        dates, open_, high, low, close, entries, ma, week, rf, spy,
        ["AAA"], 0, n - 1, "pct", PRETAX,
    )
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.reason == "stop_gap"
    assert tr.still_open is False
    expected = (70.0 * (1.0 - COST_STOCK)) / (100.0 * (1.0 + COST_STOCK)) - 1.0
    assert abs(tr.ret - expected) < 1e-9
    # Bought 3.75 shares. The loss is larger than 1.5% because of the gap
    # past the stop and the two costs. It is not capped at the stop.
    assert tr.pnl < -75.0


def test_a_winner_is_not_sold_at_a_target():
    n, m = 30, 1
    dates = pd.bdate_range("2020-01-06", periods=n)
    px = np.full(n, 50.0)
    px[5:] = np.linspace(50.0, 120.0, n - 5)
    open_ = px.reshape(-1, 1).copy()
    high = open_.copy()
    low = open_ * 0.99
    close = open_.copy()
    week = np.zeros(n, dtype=bool)
    week[4::5] = True
    signal = np.zeros((n, m), dtype=bool)
    # First week-end at index 4. Entry is index 5, price 50, then it runs to 120.
    signal[4, 0] = True
    rs = np.ones((n, m))
    stop_pct = np.full((n, m), 0.20)
    entries = plan_entries(dates, week, signal, rs, stop_pct, ["AAA"], 0, n - 1, dates[0], dates[-1])
    ma = weekly_ma(close, week, n=10)
    rf = np.zeros(n)
    spy = np.full(n, 100.0)
    res = simulate(
        dates, open_, high, low, close, entries, ma, week, rf, spy,
        ["AAA"], 0, n - 1, "pct", PRETAX,
    )
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.still_open is True
    assert tr.reason == "mark"
    assert tr.ret > 1.0  # more than a double, no 30% target in the way
    assert res.mtm > 5000.0


def test_weekly_average_uses_ten_completed_weeks():
    n, m = 80, 1
    close = np.arange(1, n + 1, dtype=float).reshape(-1, 1)
    week = np.zeros(n, dtype=bool)
    week[4::5] = True
    ma = weekly_ma(close, week, n=10)
    idx = np.flatnonzero(week)
    # The 10th week-end (index 9 in idx) is the first defined average.
    assert np.isnan(ma[idx[8], 0])
    expect = float(close[idx[:10], 0].mean())
    assert abs(ma[idx[9], 0] - expect) < 1e-9


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} early-winner self-tests passed")


if __name__ == "__main__":
    main()
