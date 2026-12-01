"""0.70-delta calls as a translation of a share sleeve. A model, not a quote.

The share schedule is replayed. Each name the shares would have held is
replaced by a call of about 105 calendar days and about 0.70 delta, priced
with Black-Scholes. Volatility is the stock's own 63-day realized vol, or
VIX if that is higher, plus three volatility points. That premium over
realized vol is there so the call is not priced as if the option were cheap.
Real single-stock IV can be richer or poorer than this. There is no early
exercise and the call does not pay the dividend. Slippage is 5% of premium
each side plus $0.65 a contract.

Which schedule gets this treatment is chosen after the share results, as the
highest out-of-sample pre-tax compound return in the family. It is not a
separate test and it cannot confirm an edge the shares did not have.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.satellite_preregister import (
    CALL_DELTA,
    CALL_DTE_DAYS,
    CALL_FEE,
    CALL_IV_ADD,
    CALL_MIN_T_LEFT,
    CALL_SLIP,
    SLEEVE,
)


def _d1(spot, strike, t, rate, vol):
    return (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / (vol * math.sqrt(t))


def bs_call(spot, strike, t, rate, vol) -> float:
    if spot <= 0 or strike <= 0 or vol <= 0 or t <= 0:
        return max(spot - strike, 0.0)
    d1 = _d1(spot, strike, t, rate, vol)
    d2 = d1 - vol * math.sqrt(t)
    return spot * float(norm.cdf(d1)) - strike * math.exp(-rate * t) * float(norm.cdf(d2))


def call_delta(spot, strike, t, rate, vol) -> float:
    if t <= 0 or vol <= 0 or spot <= 0:
        return 1.0 if spot > strike else 0.0
    return float(norm.cdf(_d1(spot, strike, t, rate, vol)))


def strike_for_delta(spot, t, rate, vol, target=CALL_DELTA) -> float:
    lo, hi = spot * 0.3, spot * 1.8
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if call_delta(spot, mid, t, rate, vol) > target:
            lo = mid  # still too high a delta, raise the strike
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _rv(close: np.ndarray, i: int, n: int = 63) -> float:
    if i < n + 1:
        return float("nan")
    window = close[i - n:i + 1]
    if np.any(~np.isfinite(window)) or np.any(window <= 0):
        return float("nan")
    rets = np.diff(np.log(window))
    if len(rets) < 10:
        return float("nan")
    return float(np.std(rets, ddof=1) * math.sqrt(252))


def replay_calls(panel, schedule, start: str, end: str) -> dict:
    """Run the call sleeve on one share schedule. Returns a small summary."""
    dates = panel.dates
    a = int(dates.searchsorted(pd.Timestamp(start)))
    b = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    holds = []
    for k, (i, weights) in enumerate(schedule):
        if i < a or i > b:
            continue
        exit_i = schedule[k + 1][0] if k + 1 < len(schedule) else b
        exit_i = min(max(exit_i, i + 1), b)
        for ticker, w in weights.items():
            if w <= 0 or ticker not in panel.col:
                continue
            holds.append((ticker, i, exit_i, float(w)))
    return _compound_calls(panel, holds, a, b)


def _compound_calls(panel, holds, a, b) -> dict:
    """Mark a $5,000 account that posts premium when a call is open."""
    dates = panel.dates
    # Aggregate pnl onto the exit day, and reserve premium from entry to exit
    # so two overlapping books cannot both spend the same dollar. If the
    # reserve would exceed equity, later contracts in that entry are skipped
    # here too (the per-hold loop already sized off the original $5,000).
    events: dict[int, list] = {}
    for ticker, entry, exit_i, w in holds:
        events.setdefault(entry, []).append((ticker, entry, exit_i, w))
    cash = float(SLEEVE)
    open_pos = []  # (exit_i, reserve, pnl_at_exit)
    curve = []
    actually = 0
    skipped2 = 0
    trade_rets: list[float] = []
    for i in range(a, b + 1):
        still = []
        for exit_i, reserve, pnl in open_pos:
            if i >= exit_i:
                cash += reserve + pnl
            else:
                still.append((exit_i, reserve, pnl))
        open_pos = still
        if i in events and cash > 0:
            for ticker, entry, exit_i, w in events[i]:
                j = panel.col[ticker]
                spot = float(panel.open[entry, j])
                if not np.isfinite(spot) or spot <= 0:
                    skipped2 += 1
                    continue
                entry_day = dates[entry]
                last_day = entry_day + pd.Timedelta(days=CALL_DTE_DAYS - CALL_MIN_T_LEFT)
                exit_cap = int(dates.searchsorted(last_day))
                exit_i = min(exit_i, max(exit_cap, entry + 1), b)
                spot_x = float(panel.close[exit_i, j])
                if not np.isfinite(spot_x) or spot_x <= 0:
                    skipped2 += 1
                    continue
                rv = _rv(panel.adj_close[:, j], max(entry - 1, 0))
                vix = float(panel.vix[entry]) if np.isfinite(panel.vix[entry]) else 20.0
                vix = vix / 100.0 if vix > 1 else vix
                iv = max(rv if np.isfinite(rv) else 0.0, vix if np.isfinite(vix) else 0.0) + CALL_IV_ADD
                rate = float(np.nan_to_num(panel.rf[entry])) * 252.0
                t_years = CALL_DTE_DAYS / 365.0
                if iv <= 0 or t_years <= 0:
                    skipped2 += 1
                    continue
                strike = strike_for_delta(spot, t_years, rate, iv)
                premium = bs_call(spot, strike, t_years, rate, iv)
                pay = premium * (1.0 + CALL_SLIP)
                budget = min(SLEEVE * w, cash)
                if pay <= 0 or budget < pay * 100.0:
                    skipped2 += 1
                    continue
                contracts = int(budget // (pay * 100.0))
                if contracts < 1:
                    skipped2 += 1
                    continue
                reserve = contracts * 100.0 * pay + CALL_FEE * contracts
                if reserve > cash:
                    skipped2 += 1
                    continue
                days = max(int((dates[exit_i] - entry_day).days), 1)
                t_left = max(CALL_DTE_DAYS - days, CALL_MIN_T_LEFT) / 365.0
                rv_x = _rv(panel.adj_close[:, j], exit_i)
                vix_x = float(panel.vix[exit_i]) if np.isfinite(panel.vix[exit_i]) else vix * 100
                vix_x = vix_x / 100.0 if vix_x > 1 else vix_x
                iv_x = max(rv_x if np.isfinite(rv_x) else 0.0, vix_x if np.isfinite(vix_x) else 0.0) + CALL_IV_ADD
                rate_x = float(np.nan_to_num(panel.rf[exit_i])) * 252.0
                value = bs_call(spot_x, strike, t_left, rate_x, max(iv_x, 1e-4))
                receive = value * (1.0 - CALL_SLIP)
                proceeds = contracts * 100.0 * receive - CALL_FEE * contracts
                pnl = proceeds - reserve
                cash -= reserve
                open_pos.append((exit_i, reserve, pnl))
                trade_rets.append(pnl / reserve)
                actually += 1
        # Idle cash earns the bill rate.
        if cash > 0 and np.isfinite(panel.rf[i]):
            cash += cash * float(panel.rf[i])
        mtm = cash + sum(reserve for _, reserve, _ in open_pos)
        curve.append((dates[i], mtm))
    series = pd.Series({d: v for d, v in curve})
    end = float(series.iloc[-1]) if len(series) else SLEEVE
    days = max((series.index[-1] - series.index[0]).days, 1) if len(series) else 1
    cagr = (end / SLEEVE) ** (365.25 / days) - 1.0 if end > 0 else -1.0
    rets = np.array(trade_rets, dtype=float)
    rets = rets[np.isfinite(rets)]
    return {
        "opened": int(actually),
        "skipped_unaffordable_or_missing": int(skipped2),
        "end_wealth": end,
        "cagr": float(cagr),
        "trade_n": int(len(rets)),
        "trade_mean": float(rets.mean()) if len(rets) else None,
        "trade_win": float((rets > 0).mean()) if len(rets) else None,
        "note": "Black-Scholes, IV = max(63-day realized, VIX) + 3 vol points, delta 0.70, 105 calendar days. Not a quote.",
    }
