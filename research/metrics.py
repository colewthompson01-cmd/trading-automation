"""Performance statistics and the frozen verdict.

Drawdowns are negative numbers. A shallower drawdown is a larger one
(-0.10 is shallower than -0.30).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.preregister import (
    AT_CAGR_GIVEUP,
    AT_DD_IMPROVE,
    AT_WEALTH_RATIO,
    CAGR_GIVEUP,
    CORE_DD_FLOOR,
    DD_IMPROVE,
    EQUITY0,
    FAMILY_ALPHA,
    SUB_DD_SLACK,
)
from research.simulate import SimResult, Trade


def critical_t(n_tests: int, alpha: float = FAMILY_ALPHA) -> float:
    """Two-sided Bonferroni critical value from the normal distribution."""
    if n_tests < 1:
        raise ValueError(n_tests)
    tail = alpha / n_tests / 2.0
    return float(norm.ppf(1.0 - tail))


def _with_start(equity: pd.Series, equity0: float) -> pd.Series:
    if equity.empty:
        return equity
    stamp = equity.index[0] - pd.Timedelta(seconds=1)
    start = pd.Series({stamp: float(equity0)})
    out = pd.concat([start, equity])
    return out[~out.index.duplicated(keep="last")].sort_index()


def max_drawdown(equity: pd.Series, equity0: float = EQUITY0) -> float:
    curve = _with_start(equity, equity0)
    if len(curve) < 2:
        return 0.0
    peak = curve.cummax()
    dd = curve / peak - 1.0
    return float(dd.min())


def cagr(end_wealth: float, equity0: float, start: pd.Timestamp, end: pd.Timestamp) -> float:
    days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    if end_wealth <= 0 or equity0 <= 0:
        return -1.0
    return float((end_wealth / equity0) ** (365.25 / days) - 1.0)


def monthly_returns(equity: pd.Series, equity0: float) -> pd.Series:
    """Month-end returns, with the starting capital as the base of the first month."""
    curve = _with_start(equity, equity0)
    if curve.empty:
        return pd.Series(dtype=float)
    month = curve.resample("ME").last().dropna()
    # The synthetic start sits in the month before the first session only when
    # that start's month differs. If the start is one second before the first
    # session, resample keeps the month-end value (the real one, since 'last'
    # is the later timestamp). So prepend equity0 as the previous month-end.
    if month.empty:
        return pd.Series(dtype=float)
    prev = (month.index[0] - pd.offsets.MonthEnd(1))
    # If the first session's month-end series already begins after a partial
    # month, the previous month-end is the right base and equals equity0 only
    # when no earlier mark exists. The synthetic stamp is inside the first
    # month, so month.iloc[0] is the first real month-end, and the base must
    # be equity0 rather than a same-month resample of the stamp.
    base = pd.Series({prev: float(equity0)})
    month = pd.concat([base, month])
    month = month[~month.index.duplicated(keep="last")].sort_index()
    return month.pct_change().dropna()


def sharpe_sortino(rets: pd.Series, rf_monthly: pd.Series) -> tuple[float, float]:
    if rets.empty:
        return float("nan"), float("nan")
    rf = rf_monthly.reindex(rets.index).fillna(0.0)
    excess = rets - rf
    sd = float(excess.std(ddof=1)) if len(excess) > 1 else float("nan")
    sharpe = float(excess.mean() / sd * math.sqrt(12)) if sd and np.isfinite(sd) and sd > 0 else float("nan")
    downside = float(np.sqrt(np.mean(np.minimum(excess.to_numpy(), 0.0) ** 2)))
    sortino = float(excess.mean() / downside * math.sqrt(12)) if downside > 0 else float("nan")
    return sharpe, sortino


def excess_t(strat_rets: pd.Series, spy_rets: pd.Series) -> tuple[float, int]:
    both = pd.concat([strat_rets.rename("s"), spy_rets.rename("b")], axis=1).dropna()
    if len(both) < 12:
        return float("nan"), int(len(both))
    diff = both["s"] - both["b"]
    sd = float(diff.std(ddof=1))
    if not np.isfinite(sd) or sd == 0:
        return float("nan"), int(len(diff))
    t = float(diff.mean() / (sd / math.sqrt(len(diff))))
    return t, int(len(diff))


def trade_stats(trades: list[Trade]) -> dict:
    # Closed round trips plus the end-of-window mark. A one-trade buy-and-hold
    # has no t-stat; that is reported as null rather than a large number.
    rets = [t.ret for t in trades if np.isfinite(t.ret)]
    n = len(rets)
    if n == 0:
        return {
            "n": 0, "win_rate": None, "avg_win": None, "avg_loss": None,
            "profit_factor": None, "expectancy": None, "t_stat": None,
            "avg_hold_days": None,
        }
    arr = np.array(rets, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    pf = None
    if len(losses) and losses.sum() != 0:
        pf = float(wins.sum() / abs(losses.sum())) if len(wins) else 0.0
    elif len(wins) and len(losses) == 0:
        pf = None  # no losing trade; profit factor is not a number
    t_stat = None
    if n >= 2 and float(arr.std(ddof=1)) > 0:
        t_stat = float(arr.mean() / (arr.std(ddof=1) / math.sqrt(n)))
    holds = [t.hold_days for t in trades]
    return {
        "n": n,
        "win_rate": float((arr > 0).mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": pf,
        "expectancy": float(arr.mean()),
        "t_stat": t_stat,
        "avg_hold_days": float(np.mean(holds)) if holds else None,
    }


def yearly_returns(equity: pd.Series, equity0: float) -> list[dict]:
    rets = monthly_returns(equity, equity0)
    if rets.empty:
        return []
    out = []
    for year, chunk in rets.groupby(rets.index.year):
        growth = float(np.prod(1.0 + chunk.to_numpy()) - 1.0)
        out.append({"year": int(year), "return": growth})
    return out


def rf_monthly_from_daily(rf_daily: pd.Series) -> pd.Series:
    growth = (1.0 + rf_daily.fillna(0.0)).resample("ME").prod() - 1.0
    return growth


def summarize(
    result: SimResult,
    rf_daily: pd.Series,
    equity0: float = EQUITY0,
    end_mode: str = "mtm",
) -> dict:
    """end_mode 'mtm' for the pre-tax book, 'liq' for after-tax terminal wealth."""
    if result.equity.empty:
        raise RuntimeError(result.name)
    start = result.equity.index[0]
    end = result.equity.index[-1]
    # The curve's first stamp is the first session, which may be after the
    # window's calendar start by a weekend. CAGR uses the curve's own span
    # plus the fact that wealth began at equity0 before that session.
    end_wealth = result.liq_wealth if end_mode == "liq" else result.mtm_wealth
    rets = monthly_returns(result.equity, equity0)
    rf_m = rf_monthly_from_daily(rf_daily.reindex(result.equity.index).fillna(0.0))
    # rf may not cover a synthetic previous month. Sharpe aligns on the return index.
    sharpe, sortino = sharpe_sortino(rets, rf_m)
    dd = max_drawdown(result.equity, equity0)
    growth = cagr(end_wealth, equity0, start, end)
    calmar = float(growth / abs(dd)) if dd < 0 else None
    return {
        "start": str(start.date()),
        "end": str(end.date()),
        "end_wealth": float(end_wealth),
        "mtm_wealth": float(result.mtm_wealth),
        "liq_wealth": float(result.liq_wealth),
        "cagr": growth,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": dd,
        "calmar": calmar,
        "avg_exposure": float(result.exposure.mean()) if len(result.exposure) else 0.0,
        "avg_equity_beta": float(result.equity_beta.mean()) if len(result.equity_beta) else 0.0,
        "sleeve": result.sleeve,
        "turnover": float(result.turnover),
        "tax_paid": float(result.tax_paid),
        "dividends": float(result.dividends),
        "interest": float(result.interest),
        "trades": trade_stats(result.trades),
        "yearly": yearly_returns(result.equity, equity0),
        "n_months": int(len(rets)),
    }


def judge(
    oos: dict,
    oos_a: dict,
    oos_b: dict,
    spy: dict,
    spy_a: dict,
    spy_b: dict,
    aftertax: dict,
    aftertax_spy: dict,
    t_stat: float,
    t_crit: float,
) -> dict:
    """Apply the pre-registered bar. Reasons are empty only when it passes."""
    reasons: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            reasons.append(msg)

    need(_finite(oos.get("sharpe")) and _finite(spy.get("sharpe")) and oos["sharpe"] > spy["sharpe"],
         "OOS Sharpe did not beat SPY")
    need(_finite(oos.get("max_dd")) and oos["max_dd"] >= spy["max_dd"] + DD_IMPROVE,
         "OOS drawdown was not at least 5 points shallower than SPY")
    need(_finite(oos.get("cagr")) and oos["cagr"] >= spy["cagr"] - CAGR_GIVEUP,
         "OOS CAGR gave up more than 3 points versus SPY")
    for label, s, b in (("2016-2019", oos_a, spy_a), ("2020-end", oos_b, spy_b)):
        need(_finite(s.get("sharpe")) and s["sharpe"] > 0, f"{label} Sharpe was not positive")
        need(_finite(s.get("max_dd")) and s["max_dd"] >= b["max_dd"] - SUB_DD_SLACK,
             f"{label} drawdown was more than 10 points worse than SPY")
    need(_finite(t_stat) and t_stat >= t_crit, f"monthly excess t-stat {t_stat} is below {t_crit:.2f}")
    need(_finite(oos.get("max_dd")) and oos["max_dd"] >= CORE_DD_FLOOR,
         "max drawdown is worse than -40%, so it is not a core holding")
    wealth_ok = (
        _finite(aftertax.get("liq_wealth"))
        and _finite(aftertax_spy.get("liq_wealth"))
        and aftertax["liq_wealth"] >= AT_WEALTH_RATIO * aftertax_spy["liq_wealth"]
    )
    dd_ok = (
        _finite(aftertax.get("max_dd"))
        and aftertax["max_dd"] >= aftertax_spy["max_dd"] + AT_DD_IMPROVE
        and _finite(aftertax.get("cagr"))
        and aftertax["cagr"] >= aftertax_spy["cagr"] - AT_CAGR_GIVEUP
    )
    need(wealth_ok or dd_ok, "after-tax liquidation wealth and the after-tax drawdown/CAGR pair both missed")
    return {"confirmed": len(reasons) == 0, "reasons": reasons}


def _finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False
