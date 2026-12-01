"""Run the pre-registered stock sleeve and write research_output/sleeve_metrics.json.

The pass rule lives in satellite_preregister.py. This file only measures it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.satellite_backtest import (
    AFTERTAX,
    PRETAX,
    build_all,
    prepare,
    run_book,
    run_spy,
)
from research.satellite_data import build_panel, download_events, download_insiders
from research.satellite_options import replay_calls
from research.satellite_preregister import (
    FAMILY,
    FAMILY_ALPHA,
    IS_END,
    OOS_A_END,
    OOS_B_START,
    OOS_START,
    SLEEVE,
    holding_period,
    min_periods,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research_output"


def _cagr(wealth: float, start, end) -> float:
    days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    if wealth <= 0:
        return -1.0
    return float((wealth / SLEEVE) ** (365.25 / days) - 1.0)


def _dd(equity: pd.Series) -> float:
    curve = pd.concat([
        pd.Series({equity.index[0] - pd.Timedelta(seconds=1): SLEEVE}),
        equity,
    ])
    peak = curve.cummax()
    return float((curve / peak - 1.0).min())


def _period_returns(equity: pd.Series, kind: str) -> pd.Series:
    freq = {"monthly": "ME", "quarterly": "QE", "annual": "YE"}[kind]
    curve = pd.concat([
        pd.Series({equity.index[0] - pd.Timedelta(seconds=1): float(SLEEVE)}),
        equity.dropna(),
    ])
    per = curve.resample(freq).last().dropna()
    return per.pct_change().dropna()


def _tstat(diff: pd.Series) -> tuple[float, int]:
    diff = diff.dropna()
    n = int(len(diff))
    if n < 3:
        return float("nan"), n
    sd = float(diff.std(ddof=1))
    if not np.isfinite(sd) or sd == 0:
        return float("nan"), n
    return float(diff.mean() / (sd / np.sqrt(n))), n


def _lag(diff: pd.Series) -> dict:
    if diff.empty:
        return {"periods": 0, "hit_rate": None, "lag_rate": None, "worst_excess": None}
    return {
        "periods": int(len(diff)),
        "hit_rate": float((diff > 0).mean()),
        "lag_rate": float((diff < 0).mean()),
        "worst_excess": float(diff.min()),
        "best_excess": float(diff.max()),
        "mean_excess": float(diff.mean()),
    }


def _years(sleeve: pd.Series, spy: pd.Series) -> list[dict]:
    out = []
    s = _period_returns(sleeve, "monthly")
    b = _period_returns(spy, "monthly")
    both = pd.concat([s.rename("s"), b.rename("b")], axis=1).dropna()
    if both.empty:
        return out
    for year, chunk in both.groupby(both.index.year):
        ss = float(np.prod(1.0 + chunk["s"]) - 1.0)
        bb = float(np.prod(1.0 + chunk["b"]) - 1.0)
        out.append({"year": int(year), "sleeve": ss, "spy": bb, "lagged": ss < bb})
    return out


def _trade_stats(trades) -> dict:
    if not trades:
        return {"n": 0}
    rets = np.array([t.ret for t in trades], dtype=float)
    spy = np.array([t.spy_ret for t in trades], dtype=float)
    excess = rets - spy
    excess = excess[np.isfinite(excess)]
    rets = rets[np.isfinite(rets)]
    t = float("nan")
    if len(excess) >= 3 and float(np.std(excess, ddof=1)) > 0:
        t = float(np.mean(excess) / (np.std(excess, ddof=1) / np.sqrt(len(excess))))
    return {
        "n": int(len(rets)),
        "win_rate": float((rets > 0).mean()) if len(rets) else None,
        "beat_spy_rate": float((excess > 0).mean()) if len(excess) else None,
        "avg_ret": float(np.mean(rets)) if len(rets) else None,
        "avg_excess_vs_spy": float(np.mean(excess)) if len(excess) else None,
        "excess_t": t,
        "avg_hold_days": float(np.mean([t.hold_days for t in trades])),
    }


def _summarize(res, spy_res, kind: str, end_mode: str) -> dict:
    wealth = res.liq if end_mode == "liq" else res.mtm
    spy_w = spy_res.liq if end_mode == "liq" else spy_res.mtm
    start, end = res.equity.index[0], res.equity.index[-1]
    sret = _period_returns(res.equity, kind)
    bret = _period_returns(spy_res.equity, kind)
    both = pd.concat([sret.rename("s"), bret.rename("b")], axis=1).dropna()
    diff = both["s"] - both["b"] if not both.empty else pd.Series(dtype=float)
    t, n = _tstat(diff)
    return {
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "cagr": _cagr(wealth, start, end),
        "spy_cagr": _cagr(spy_w, spy_res.equity.index[0], spy_res.equity.index[-1]),
        "end_wealth": float(wealth),
        "spy_wealth": float(spy_w),
        "max_dd": _dd(res.equity),
        "spy_dd": _dd(spy_res.equity),
        "excess_t": t,
        "n_periods": n,
        "lag": _lag(diff),
        "years": _years(res.equity, spy_res.equity),
        "trades": _trade_stats(res.trades),
        "avg_names": res.avg_names,
        "time_in_market": res.time_in,
        "tax_paid": res.tax_paid,
    }


def _judge(oos, oos_a, oos_b, name: str, t_crit: float) -> dict:
    reasons = []
    def need(cond, msg):
        if not cond:
            reasons.append(msg)
    need(oos["cagr"] > oos["spy_cagr"], "OOS pre-tax CAGR did not beat SPY")
    need(oos_a["cagr"] > oos_a["spy_cagr"], "2016-2019 CAGR did not beat SPY")
    need(oos_b["cagr"] > oos_b["spy_cagr"], "2020-end CAGR did not beat SPY")
    need(
        np.isfinite(oos["excess_t"]) and oos["excess_t"] >= t_crit and oos["n_periods"] >= min_periods(name),
        f"excess t {oos['excess_t']} on {oos['n_periods']} {holding_period(name)} holds, bar {t_crit:.2f}, min holds {min_periods(name)}",
    )
    need(oos["end_wealth"] > 0 and oos.get("aftertax_wealth", 1) > oos.get("aftertax_spy", 0), "after-tax wealth did not beat SPY")
    return {"confirmed": len(reasons) == 0, "reasons": reasons}


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _window_bounds(panel):
    last = str(panel.dates[-1].date())
    return {
        "IS": ("2004-01-02", IS_END),
        "OOS": (OOS_START, last),
        "OOS_A": (OOS_START, OOS_A_END),
        "OOS_B": (OOS_B_START, last),
    }


def _run_window(panel, schedule, start, end):
    dates = panel.dates
    a = int(dates.searchsorted(pd.Timestamp(start)))
    b = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    sub = panel
    # Slice by wrapping a view-like object through run_book's arrays. Easiest
    # path: temporarily narrow the panel dates and columns' arrays is invasive.
    # run_book uses the full panel. Build a shallow sliced panel instead.
    from research.satellite_data import Panel
    sliced = Panel(
        dates[a:b + 1],
        panel.tickers,
        panel.open[a:b + 1],
        panel.high[a:b + 1],
        panel.low[a:b + 1],
        panel.close[a:b + 1],
        panel.adj_open[a:b + 1],
        panel.adj_close[a:b + 1],
        panel.volume[a:b + 1],
        panel.member[a:b + 1],
        panel.sector,
        panel.rf[a:b + 1],
        panel.vix[a:b + 1],
        panel.spy_open[a:b + 1],
        panel.spy_close[a:b + 1],
    )
    in_force = {}
    mapped = []
    has_zero = False
    for i, w in schedule:
        if i < a:
            in_force = w
        elif i <= b:
            mapped.append((i - a, w))
            if i == a:
                has_zero = True
    if not has_zero:
        mapped.insert(0, (0, in_force))
    _ = sub
    return sliced, mapped


def main():
    print("[sleeve] building panel", flush=True)
    panel, coverage = build_panel()
    spy_check = run_spy(panel, PRETAX)
    # Growth of SPY from the 2016 open of this path. A wild number is an engine
    # bug, and it is checked before any sleeve rule is scored.
    oos_i = int(panel.dates.searchsorted(pd.Timestamp(OOS_START)))
    spy_oos = spy_check.equity.iloc[oos_i:]
    wealth = float(spy_oos.iloc[-1]) * (SLEEVE / float(spy_oos.iloc[0]))
    days = max((spy_oos.index[-1] - spy_oos.index[0]).days, 1)
    spy_cagr = (wealth / SLEEVE) ** (365.25 / days) - 1.0
    print(f"[sleeve] SPY path check CAGR {spy_cagr:.2%} (full-sample mark, not a restarted window)", flush=True)
    if not (0.08 <= spy_cagr <= 0.22):
        raise SystemExit(f"SPY CAGR {spy_cagr:.2%} is outside the band this price history should produce")
    print("[sleeve] indicators", flush=True)
    ind = prepare(panel)
    print("[sleeve] insider filings", flush=True)
    insider = download_insiders()
    # Events only for names we can actually price. This is the slow free-feed pull.
    print("[sleeve] earnings and upgrades", flush=True)
    earn, ups = download_events(panel.tickers)
    print(f"[sleeve] earnings rows {len(earn)} upgrades {len(ups)} insiders {len(insider)}", flush=True)
    print("[sleeve] signals", flush=True)
    books = build_all(panel, ind, insider, earn, ups)
    windows = _window_bounds(panel)
    t_crit = float(norm.ppf(1.0 - (FAMILY_ALPHA / len(FAMILY)) / 2.0))

    results = {}
    oos_pretax = {}
    for name in FAMILY:
        print(f"[sleeve] {name}", flush=True)
        results[name] = {}
        for wname, (start, end) in windows.items():
            sliced, mapped = _run_window(panel, books[name], start, end)
            pre = run_book(sliced, name, mapped, PRETAX)
            post = run_book(sliced, name, mapped, AFTERTAX)
            spy_pre = run_spy(sliced, PRETAX)
            spy_post = run_spy(sliced, AFTERTAX)
            kind = holding_period(name)
            block = _summarize(pre, spy_pre, kind, "mtm")
            post_block = _summarize(post, spy_post, kind, "liq")
            block["aftertax_cagr"] = post_block["cagr"]
            block["aftertax_wealth"] = post_block["end_wealth"]
            block["aftertax_spy"] = post_block["spy_wealth"]
            block["aftertax_dd"] = post_block["max_dd"]
            block["tax_paid"] = post.tax_paid
            results[name][wname] = block
            if wname == "OOS":
                oos_pretax[name] = block

    verdicts = {}
    for name in FAMILY:
        block = results[name]
        # The judge reads after-tax wealth off the pre-tax summary, where it was copied.
        verdicts[name] = _judge(block["OOS"], block["OOS_A"], block["OOS_B"], name, t_crit)

    ranking = sorted(
        ({"name": n, "oos_cagr": oos_pretax[n]["cagr"], "spy_cagr": oos_pretax[n]["spy_cagr"],
          "excess_t": oos_pretax[n]["excess_t"], "confirmed": verdicts[n]["confirmed"]}
         for n in FAMILY),
        key=lambda r: (-(r["oos_cagr"] if r["oos_cagr"] is not None else -9), r["name"]),
    )
    best = ranking[0]["name"]
    print(f"[sleeve] calls on {best}", flush=True)
    calls = replay_calls(panel, books[best], OOS_START, str(panel.dates[-1].date()))
    calls["strategy"] = best
    calls["selection"] = "Highest OOS pre-tax CAGR after the share results. Not in the pass/fail family."

    payload = {
        "preregister_sha256": hashlib.sha256(
            (ROOT / "research" / "satellite_preregister.py").read_bytes()
        ).hexdigest(),
        "coverage": coverage,
        "earnings_rows": int(len(earn)),
        "upgrade_rows": int(len(ups)),
        "insider_rows": int(len(insider)),
        "n_tickers": len(panel.tickers),
        "data_end": str(panel.dates[-1].date()),
        "critical_t": t_crit,
        "family": FAMILY,
        "confirmed": [n for n, v in verdicts.items() if v["confirmed"]],
        "ranking": ranking,
        "verdicts": verdicts,
        "results": results,
        "calls": calls,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "sleeve_metrics.json").write_text(json.dumps(_clean(payload), indent=2))
    print(f"[sleeve] confirmed={payload['confirmed'] or 'none'}", flush=True)
    print(f"[sleeve] best share CAGR {best} {ranking[0]['oos_cagr']}", flush=True)


if __name__ == "__main__":
    main()
