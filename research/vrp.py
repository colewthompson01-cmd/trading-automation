"""Defined-risk put spread, labeled as a Black-Scholes approximation.

This is not an option-quote backtest. Strikes are set from the spot, both
legs are priced at VIX/100 with no skew, and the position is held to a fixed
horizon. Real SPX puts carry skew, so the credit here is likely smaller than
the credit a desk would have shown. Losses use the real SPY path. A bad result
from this file does not by itself kill the volatility risk premium. The Cboe
PUT and BXM indexes, and the PBP and XYLD funds, are the evidence for that.
This file answers a
narrower question: does a 2%-of-account SPY put spread fit this account, and
does the approximation add anything on top of holding SPY?

Rules are the constants in preregister.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.data_load import Market
from research.preregister import (
    EQUITY0,
    OPT_COMMISSION_LEG,
    OPT_HOLD_DAYS,
    OPT_MIN_CREDIT,
    OPT_Q,
    OPT_RISK_FRAC,
    OPT_SHORT_OTM,
    OPT_SLIP_FRAC,
    OPT_SLIP_MIN,
    OPT_T_YEARS,
    OPT_VIX_MAX,
    OPT_VIX_MIN,
)
from research.simulate import (
    AFTERTAX,
    Book,
    Schedule,
    SimResult,
    TaxPolicy,
    Trade,
    _px,
)


def bs_put(spot: float, strike: float, t_years: float, rate: float, div: float, vol: float) -> float:
    if spot <= 0 or strike <= 0:
        return 0.0
    if t_years <= 0 or vol <= 0:
        return max(strike - spot, 0.0) * math.exp(-rate * max(t_years, 0.0))
    vol_t = vol * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate - div + 0.5 * vol * vol) * t_years) / vol_t
    d2 = d1 - vol_t
    return math.exp(-rate * t_years) * strike * float(norm.cdf(-d2)) - math.exp(-div * t_years) * spot * float(norm.cdf(-d1))


def bs_call(spot: float, strike: float, t_years: float, rate: float, div: float, vol: float) -> float:
    if spot <= 0 or strike <= 0:
        return 0.0
    if t_years <= 0 or vol <= 0:
        return max(spot - strike, 0.0)
    vol_t = vol * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate - div + 0.5 * vol * vol) * t_years) / vol_t
    d2 = d1 - vol_t
    return math.exp(-div * t_years) * spot * float(norm.cdf(d1)) - math.exp(-rate * t_years) * strike * float(norm.cdf(d2))


@dataclass
class Spread:
    entry_i: int
    exit_i: int
    short_k: float
    long_k: float
    width: int
    credit_net: float
    commission: float
    reserve: float
    contracts: int
    spot: float


def run_overlay(
    market: Market,
    start,
    end,
    policy: TaxPolicy,
    equity0: float = EQUITY0,
) -> tuple[SimResult, dict]:
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    all_dates = market.dates
    window = all_dates[(all_dates >= start) & (all_dates <= end)]
    if len(window) < OPT_HOLD_DAYS + 5:
        raise RuntimeError("VRP window is too short")

    loc = {dt: i for i, dt in enumerate(all_dates)}
    book = Book(["SPY"], equity0, policy)
    trades: list[Trade] = []
    notes = {"opened": 0, "skip_filter": 0, "skip_credit": 0, "skip_width": 0, "skip_data": 0, "payoffs": []}
    open_spread: Spread | None = None

    eq_points = []
    exp_points = []
    opens = market.open_raw["SPY"]
    closes = market.close_raw["SPY"]
    rf_w = market.rf_daily.reindex(window).fillna(0.0).to_numpy()
    div_w = market.div["SPY"].reindex(window).fillna(0.0).to_numpy()
    vix = market.vix
    vix3m = market.vix3m
    rate = market.rf_annual

    def month_start(i: int) -> bool:
        dt = all_dates[i]
        prev = all_dates[i - 1] if i else None
        return prev is None or prev.month != dt.month or prev.year != dt.year

    mtm = float(equity0)
    liq = float(equity0)

    for n, dt in enumerate(window):
        i = loc[dt]
        if n > 0:
            book.accrue(float(rf_w[n - 1]))
        px = opens.loc[dt]
        d = float(div_w[n])
        sh = book.shares("SPY")
        if sh > 0 and d != 0.0:
            book.credit_div("SPY", sh * d)
            # Dividends on a rebalance morning are handled below. Most mornings
            # are not rebalances; drip unless we also rebalance today.
            drip_amount = sh * d
        else:
            drip_amount = 0.0

        # Settle a spread that expires this morning, before a new one is opened.
        if open_spread is not None and i >= open_spread.exit_i:
            spot_exit = float(opens.loc[dt])
            payoff = max(open_spread.short_k - spot_exit, 0.0) - max(open_spread.long_k - spot_exit, 0.0)
            dollar_payoff = open_spread.contracts * 100.0 * payoff
            book.cash -= dollar_payoff
            pnl = open_spread.contracts * 100.0 * open_spread.credit_net - open_spread.commission - dollar_payoff
            book.books.st += pnl
            trades.append(
                Trade("SPREAD", all_dates[open_spread.entry_i], dt, pnl, pnl / max(open_spread.reserve, 1.0),
                      (dt - all_dates[open_spread.entry_i]).days, True)
            )
            notes["payoffs"].append({"exit": str(dt.date()), "payoff": payoff, "pnl": pnl, "spot": spot_exit})
            open_spread = None

        rebalance_to = None
        if open_spread is None and month_start(i) and i + OPT_HOLD_DAYS < len(all_dates):
            opened, skip = _try_open(market, all_dates, i, book, rate, vix, vix3m)
            notes[skip] = notes.get(skip, 0) + (0 if opened else 1)
            if opened:
                open_spread = opened
                notes["opened"] += 1
                rebalance_to = _spy_weight(book, opens.loc[dt], open_spread.reserve)
        elif open_spread is None and n == 0:
            rebalance_to = 1.0

        # A spread that just expired this morning also needs the cash put back into SPY.
        # A spread that expired this morning and was not replaced goes back to SPY.
        # If a new spread was opened on the same morning, keep the weight that
        # reserves its collateral. Do not overwrite that with 100% SPY.
        closed_today = bool(trades) and trades[-1].exit == dt and trades[-1].ticker == "SPREAD"
        if closed_today and rebalance_to is None:
            rebalance_to = 1.0
        if n == 0 and rebalance_to is None:
            rebalance_to = 1.0

        px_row = pd.Series({"SPY": float(px)})
        if rebalance_to is not None:
            if drip_amount:
                book.cash += drip_amount
            book.rebalance(px_row, pd.Series({"SPY": rebalance_to}), dt)
        elif drip_amount:
            book.drip("SPY", drip_amount, px_row, dt)

        risky, _beta, _sl = book.exposure(px_row)
        exp_points.append(risky)

        year_end = n < len(window) - 1 and dt.year != window[n + 1].year
        if policy.enabled and year_end:
            book.pay_tax()

        last = n == len(window) - 1
        if last:
            if open_spread is not None:
                _force_close(book, open_spread, market, all_dates, i, dt, trades, notes)
                open_spread = None
            close_px = pd.Series({"SPY": float(closes.loc[dt])})
            mtm = book.mark(close_px)
            book.snapshot_open(close_px, dt)
            if policy.enabled:
                p = float(closes.loc[dt])
                if book.shares("SPY") > 0 and p > 0:
                    from research.simulate import _liquidate_silent
                    _liquidate_silent(book, "SPY", p, dt)
                book.pay_tax()
                liq = book.cash
            else:
                liq = mtm
            eq_points.append((dt, mtm))
        else:
            mtm = book.mark(px_row)
            liq = mtm
            eq_points.append((dt, mtm))

    equity_s = pd.Series(dict(eq_points)).sort_index()
    years = max((window[-1] - window[0]).days / 365.25, 1e-9)
    avg_eq = float(equity_s.mean()) if len(equity_s) else equity0
    # Merge spread trades with the SPY snapshot trade.
    notes["avg_pnl"] = float(np.mean([p["pnl"] for p in notes["payoffs"]])) if notes["payoffs"] else None
    notes["win_rate"] = float(np.mean([p["pnl"] > 0 for p in notes["payoffs"]])) if notes["payoffs"] else None
    result = SimResult(
        name="VRP_OVERLAY",
        equity=equity_s,
        liq_wealth=float(liq),
        mtm_wealth=float(mtm),
        exposure=pd.Series(exp_points, index=equity_s.index),
        equity_beta=pd.Series(exp_points, index=equity_s.index),
        sleeve={"equity": float(np.mean(exp_points)), "bond": 0.0, "gold": 0.0, "commodity": 0.0,
                "bills": float(1.0 - np.mean(exp_points))},
        trades=trades,
        turnover=(book.traded / avg_eq / years) if avg_eq else 0.0,
        tax_paid=float(book.books.tax_paid),
        interest=float(book.interest_total),
        dividends=float(book.div_total),
    )
    # Drop bulky per-trade spots from the summary later; keep them for now.
    return result, notes


def _spy_weight(book: Book, spot: float, reserve: float) -> float:
    equity = book.cash + book.shares("SPY") * float(spot)
    if equity <= 0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - reserve / equity)))


def _try_open(market, all_dates, i, book, rate, vix, vix3m) -> tuple[Spread | None, str]:
    prev = all_dates[i - 1]
    dt = all_dates[i]
    vx = vix.loc[prev] if prev in vix.index else np.nan
    v3 = vix3m.loc[prev] if prev in vix3m.index else np.nan
    spot = float(market.open_raw.loc[dt, "SPY"])
    r = float(rate.loc[prev]) if prev in rate.index else np.nan
    if not np.isfinite(vx) or not np.isfinite(v3) or not np.isfinite(spot) or spot <= 0 or not np.isfinite(r):
        return None, "skip_data"
    if not (OPT_VIX_MIN <= float(vx) <= OPT_VIX_MAX and float(vx) < float(v3)):
        return None, "skip_filter"
    equity = book.cash + book.shares("SPY") * spot
    width = int((OPT_RISK_FRAC * equity) // 100)
    if width < 1:
        return None, "skip_width"
    short_k = int(spot * (1.0 - OPT_SHORT_OTM) + 0.5)
    long_k = short_k - width
    if long_k <= 0 or short_k <= long_k:
        return None, "skip_width"
    iv = float(vx) / 100.0
    credit = bs_put(spot, short_k, OPT_T_YEARS, r, OPT_Q, iv) - bs_put(spot, long_k, OPT_T_YEARS, r, OPT_Q, iv)
    if not np.isfinite(credit) or credit < OPT_MIN_CREDIT:
        return None, "skip_credit"
    slip = max(OPT_SLIP_MIN, OPT_SLIP_FRAC * credit)
    credit_net = credit - slip
    if credit_net <= 0.05:
        return None, "skip_credit"
    contracts = 1
    commission = OPT_COMMISSION_LEG * 2.0  # two legs, open only; expires
    reserve = contracts * 100.0 * (width - credit_net)
    if reserve > OPT_RISK_FRAC * equity + 1.0:
        # Rounding pushed the true max loss through the 2% cap.
        return None, "skip_width"
    book.cash += contracts * 100.0 * credit_net - commission
    return Spread(i, i + OPT_HOLD_DAYS, float(short_k), float(long_k), width, credit_net, commission, reserve, contracts, spot), "opened"


def _force_close(book, spread: Spread, market, all_dates, i, dt, trades, notes) -> None:
    """Sample ended before expiration. Mark the spread with Black-Scholes and pay slippage to close."""
    spot = float(market.open_raw.loc[dt, "SPY"])
    prev = all_dates[i - 1] if i else dt
    vx = market.vix.loc[prev] if prev in market.vix.index else np.nan
    r = float(market.rf_annual.loc[prev]) if prev in market.rf_annual.index else 0.0
    left = max(OPT_HOLD_DAYS - (i - spread.entry_i), 0) / 252.0
    iv = float(vx) / 100.0 if np.isfinite(vx) and vx > 0 else 0.2
    mark = bs_put(spot, spread.short_k, left, r, OPT_Q, iv) - bs_put(spot, spread.long_k, left, r, OPT_Q, iv)
    slip = max(OPT_SLIP_MIN, OPT_SLIP_FRAC * max(mark, 0.0))
    close_debit = max(mark, 0.0) + slip
    dollar = spread.contracts * 100.0 * close_debit
    book.cash -= dollar
    pnl = spread.contracts * 100.0 * spread.credit_net - spread.commission - dollar
    book.books.st += pnl
    trades.append(Trade("SPREAD", all_dates[spread.entry_i], dt, pnl, pnl / max(spread.reserve, 1.0), (dt - all_dates[spread.entry_i]).days, True))
    notes["payoffs"].append({"exit": str(dt.date()), "payoff": close_debit, "pnl": pnl, "spot": spot, "forced": True})


# Silence unused-import noise if a caller looks at Schedule.
_ = (Schedule, AFTERTAX, _px, np, pd)
