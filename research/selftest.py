"""Checks that do not use market data and do not depend on a result.

Run before the study. A failure here means the engine, not the market.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.data_load import Market
from research.indicators import monthly_sma_signal, week_ends
from research.metrics import critical_t, judge
from research.preregister import FAMILY
from research.simulate import AFTERTAX, PRETAX, Schedule, _Books, run, settle_tax
from research.strategies import sma200_w, tom
from research.vrp import bs_call, bs_put


def _market(dates, open_, close, high=None, low=None, div=None, rf=0.0, close_adj=None, extra=None) -> Market:
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    o = np.asarray(open_, dtype=float)
    c = np.asarray(close, dtype=float)
    h = np.asarray(high, dtype=float) if high is not None else np.maximum(o, c)
    l = np.asarray(low, dtype=float) if low is not None else np.minimum(o, c)
    d = np.asarray(div, dtype=float) if div is not None else np.zeros(len(idx))
    adj = np.asarray(close_adj, dtype=float) if close_adj is not None else c.copy()

    def col(values, ticker="SPY"):
        return pd.DataFrame({ticker: values}, index=idx)

    open_raw = col(o)
    close_raw = col(c)
    high_raw = col(h)
    low_raw = col(l)
    close_a = col(adj)
    div_df = col(d)
    if extra:
        for ticker, series in extra.items():
            for frame, val in (
                (open_raw, series.get("open")),
                (close_raw, series.get("close")),
                (high_raw, series.get("high")),
                (low_raw, series.get("low")),
                (close_a, series.get("adj")),
                (div_df, series.get("div")),
            ):
                if val is not None:
                    frame[ticker] = val
    rf_daily = pd.Series(rf, index=idx, dtype=float)
    nan = pd.Series(np.nan, index=idx)
    return Market(
        dates=idx,
        open_raw=open_raw,
        close_raw=close_raw,
        high_raw=high_raw,
        low_raw=low_raw,
        close_adj=close_a,
        div=div_df.fillna(0.0),
        rf_daily=rf_daily,
        rf_annual=rf_daily * 252.0,
        vix=nan,
        vix3m=nan,
        put_index=pd.Series(dtype=float),
        bxm_index=pd.Series(dtype=float),
    )


def _sched(dates, weights, asset="SPY") -> Schedule:
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    target = pd.DataFrame({asset: weights}, index=idx)
    reb = pd.Series(True, index=idx)
    return Schedule("T", target, reb, [asset])


def test_tax_baskets():
    b = _Books(st=100.0, lt=100.0)
    tax = settle_tax(b, AFTERTAX)
    assert abs(tax - (29.0 + 20.0)) < 1e-9
    b = _Books(st=-50.0, lt=100.0)
    tax = settle_tax(b, AFTERTAX)
    assert abs(tax - 10.0) < 1e-9, tax  # 50 of long-term left
    b = _Books(st=-80.0)
    assert settle_tax(b, AFTERTAX) == 0.0
    assert abs(b.carry - 80.0) < 1e-9
    b.st = 100.0
    tax = settle_tax(b, AFTERTAX)
    assert abs(tax - 0.29 * 20.0) < 1e-9
    assert b.carry == 0.0


def test_flat_round_trip_costs_but_does_not_invent_a_return():
    dates = pd.bdate_range("2020-01-02", periods=6)
    px = [100.0] * len(dates)
    m = _market(dates, px, px)
    w = [1, 1, 1, 0, 0, 0]
    res = run(_sched(dates, w), m, dates[0], dates[-1], PRETAX, equity0=10_000.0)
    # Buy and sell a flat market: two 1 bp fills, and a hair of cash left uninvested.
    assert 9_970 < res.mtm_wealth < 10_000, res.mtm_wealth


def test_does_not_earn_the_signal_day_jump():
    dates = pd.bdate_range("2020-01-02", periods=6)
    # Close jumps on day 3. A next-open rule is in the market starting day 4, at the new price.
    opens = [100, 100, 100, 100, 200, 200]
    closes = [100, 100, 100, 200, 200, 200]
    m = _market(dates, opens, closes)
    w = [0, 0, 0, 0, 1, 1]
    res = run(_sched(dates, w), m, dates[0], dates[-1], PRETAX, equity0=10_000.0)
    assert res.mtm_wealth < 11_000, res.mtm_wealth


def test_does_earn_the_move_after_entry():
    dates = pd.bdate_range("2020-01-02", periods=6)
    opens = [100, 100, 110, 110, 110, 110]
    closes = [100, 100, 110, 110, 110, 110]
    m = _market(dates, opens, closes)
    # In the market at the second open (100) and therefore for the step to 110.
    w = [0, 1, 1, 1, 1, 1]
    res = run(_sched(dates, w), m, dates[0], dates[-1], PRETAX, equity0=10_000.0)
    assert res.mtm_wealth > 10_800, res.mtm_wealth
    assert res.mtm_wealth < 11_200, res.mtm_wealth


def test_dividend_offsets_the_ex_date_gap():
    dates = pd.bdate_range("2020-01-02", periods=6)
    m = _market(dates, [100, 99, 99, 99, 99, 99], [100, 99, 99, 99, 99, 99], div=[0, 1, 0, 0, 0, 0])
    res = run(_sched(dates, [1, 1, 1, 1, 1, 1]), m, dates[0], dates[-1], PRETAX, equity0=10_000.0)
    assert 9_950 < res.mtm_wealth < 10_050, res.mtm_wealth
    assert res.dividends > 90  # about $1 per share on ~100 shares


def test_short_term_versus_long_term_rate():
    # Ten sessions, +10%, sold inside the window. Short-term.
    dates = pd.bdate_range("2020-01-02", periods=8)
    px = [100.0] * 7 + [110.0]
    # The sale has to happen at the 110 print. Target goes to 0 on the last day.
    m = _market(dates, px, px)
    w = [1] * 7 + [0]
    res = run(_sched(dates, w), m, dates[0], dates[-1], AFTERTAX, equity0=10_000.0)
    closed = [t for t in res.trades if t.closed]
    assert closed, res.trades
    pnl = sum(t.pnl for t in closed)
    assert pnl > 0
    assert abs(res.tax_paid - 0.29 * pnl) < abs(res.tax_paid - 0.20 * pnl)
    assert abs(res.tax_paid - 0.29 * pnl) < 5.0

    # Hold through more than 365 calendar days, then sell. Long-term.
    long_dates = pd.bdate_range("2020-01-02", "2021-04-01")
    long_px = [100.0] * (len(long_dates) - 1) + [110.0]
    m = _market(long_dates, long_px, long_px)
    w = [1.0] * (len(long_dates) - 1) + [0.0]
    res = run(_sched(long_dates, w), m, long_dates[0], long_dates[-1], AFTERTAX, equity0=10_000.0)
    closed = [t for t in res.trades if t.closed]
    pnl = sum(t.pnl for t in closed)
    assert closed[0].hold_days > 365
    assert abs(res.tax_paid - 0.20 * pnl) < abs(res.tax_paid - 0.29 * pnl)
    assert abs(res.tax_paid - 0.20 * pnl) < 8.0


def test_weekly_signal_does_not_use_the_next_close():
    dates = pd.bdate_range("2018-01-02", periods=260)
    close = np.full(len(dates), 100.0)
    # Cross on a Friday, if that session is a Friday; otherwise on the week-end.
    ends = week_ends(pd.DatetimeIndex(dates))
    cross_at = int(np.argmax(ends.to_numpy() & (np.arange(len(dates)) > 210)))
    close[cross_at:] = 130.0
    opens = close.copy()
    m = _market(dates, opens, close, close_adj=close.copy())
    base = sma200_w(m)
    # Corrupt every adjusted close AFTER the cross. The next open's weight
    # was decided by the cross close and must not move.
    shifted = close.copy()
    shifted[cross_at + 1 :] = 40.0
    m2 = _market(dates, opens, close, close_adj=shifted)
    alt = sma200_w(m2)
    nxt = dates[cross_at + 1]
    assert float(base.target.loc[nxt, "SPY"]) == 1.0
    assert float(alt.target.loc[nxt, "SPY"]) == 1.0
    earlier = dates[: cross_at + 2]
    assert np.allclose(
        base.target.loc[earlier, "SPY"].to_numpy(),
        alt.target.loc[earlier, "SPY"].to_numpy(),
    )


def test_tom_holds_four_sessions_a_month():
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    # tom() only needs the calendar.
    m = _market(dates, np.full(len(dates), 100.0), np.full(len(dates), 100.0))
    sched = tom(m)
    held = sched.target.loc["2020-01-01":"2020-12-31", "SPY"]
    # 12 months, last session plus the first three, and 2020 has no 3-session month.
    assert int(held.sum()) == 48, int(held.sum())
    jan = sched.target.loc["2020-01-01":"2020-01-31", "SPY"]
    assert int(jan.sum()) == 4


def test_faber_month_signal_includes_the_current_month_and_not_the_next():
    dates = pd.bdate_range("2015-01-01", "2016-06-30")
    # Month-end closes: 100 for a year, then 200. The signal can flip only on
    # the month-end where 200 is already in the average.
    close = pd.Series(100.0, index=dates)
    close.loc["2016-01-01":] = 200.0
    sig = monthly_sma_signal(close, pd.DatetimeIndex(dates), months=10)
    jan_end = dates[dates.to_series().dt.to_period("M") == "2016-01"].max()
    dec_end = dates[dates.to_series().dt.to_period("M") == "2015-12"].max()
    assert pd.isna(sig.loc[dec_end]) or sig.loc[dec_end] == 0.0
    assert sig.loc[jan_end] == 1.0
    # A close after that month-end must not change the January signal.
    bumped = close.copy()
    bumped.loc[jan_end + pd.Timedelta(days=1) :] = 1.0
    sig2 = monthly_sma_signal(bumped, pd.DatetimeIndex(dates), months=10)
    assert sig2.loc[jan_end] == 1.0


def test_black_scholes_parity_and_textbook_call():
    call = bs_call(100, 100, 1.0, 0.0, 0.0, 0.20)
    put = bs_put(100, 100, 1.0, 0.0, 0.0, 0.20)
    assert abs(call - 7.965567) < 1e-3, call
    assert abs(call - put) < 1e-6  # r = q = 0, ATM parity is call == put
    spot, strike, t, r, q, vol = 110.0, 100.0, 0.5, 0.03, 0.01, 0.25
    call = bs_call(spot, strike, t, r, q, vol)
    put = bs_put(spot, strike, t, r, q, vol)
    parity = call - put - (spot * np.exp(-q * t) - strike * np.exp(-r * t))
    assert abs(parity) < 1e-6, parity


def test_verdict_rejects_an_in_sample_story_and_a_cash_pile():
    def row(sharpe, dd, cagr, wealth):
        return {"sharpe": sharpe, "max_dd": dd, "cagr": cagr, "liq_wealth": wealth}

    spy = row(0.80, -0.34, 0.13, 30_000)
    # Better in every way, and the t-stat clears a 15-test bar.
    good = row(1.10, -0.15, 0.14, 32_000)
    tcrit = critical_t(len(FAMILY))
    assert 2.8 < tcrit < 3.1
    passed = judge(good, good, good, spy, spy, spy, good, spy, t_stat=tcrit + 0.1, t_crit=tcrit)
    assert passed["confirmed"], passed
    # Same Sharpe, shallower book, but the t-stat is an ordinary 2.
    weak = judge(good, good, good, spy, spy, spy, good, spy, t_stat=2.0, t_crit=tcrit)
    assert not weak["confirmed"]
    # Huge Sharpe from a tiny drawdown and a tiny return. Gives up more than 3 points.
    cashy = row(1.40, -0.05, 0.04, 16_000)
    failed = judge(cashy, cashy, cashy, spy, spy, spy, cashy, spy, t_stat=4.0, t_crit=tcrit)
    assert not failed["confirmed"]
    # Deep leverage.
    levered = row(1.20, -0.55, 0.25, 40_000)
    failed = judge(levered, levered, levered, spy, spy, spy, levered, spy, t_stat=4.0, t_crit=tcrit)
    assert not failed["confirmed"]


def test_weights_over_one_are_rejected():
    dates = pd.bdate_range("2020-01-02", periods=5)
    m = _market(dates, [100] * 5, [100] * 5)
    target = pd.DataFrame({"SPY": [0.7] * 5, "QQQ": [0.7] * 5}, index=dates)
    # The toy market has no QQQ price, so the over-weight check fires only if
    # both prices exist. Add QQQ as a copy.
    m.open_raw["QQQ"] = m.open_raw["SPY"]
    m.close_raw["QQQ"] = m.close_raw["SPY"]
    m.div["QQQ"] = 0.0
    sched = Schedule("BAD", target, pd.Series(True, index=dates), ["SPY", "QQQ"])
    try:
        run(sched, m, dates[0], dates[-1], PRETAX, equity0=10_000)
    except RuntimeError as exc:
        assert "weights" in str(exc)
    else:
        raise AssertionError("over-weight book was accepted")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} self-tests passed")


if __name__ == "__main__":
    main()
