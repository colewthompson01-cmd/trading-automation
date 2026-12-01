"""Run the round-3 sleeve and write research_output/sleeve2_metrics.json."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.run_satellite import _cagr, _dd, _lag, _period_returns, _trade_stats, _tstat, _years
from research.satellite_backtest import AFTERTAX, PRETAX, run_spy, simulate
from research.satellite_data import Panel, build_panel
from research.satellite_preregister import COST_SPY
from research.sleeve2_engine import (
    build_features,
    build_halloween,
    build_low_vol,
    build_ml_picks,
    build_mom_trend,
    build_pead_strong,
    simulate_swing,
    slice_schedule,
    week_picks,
)
from research.sleeve2_preregister import (
    FAMILY,
    FAMILY_ALPHA,
    IS_END,
    IS_START,
    OOS_A_END,
    OOS_B_START,
    OOS_START,
    SLEEVE,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research_output"
PICK_CACHE = ROOT / "data" / "sleeve2_picks.pkl"


def _engine_key() -> str:
    h = hashlib.sha256()
    h.update((ROOT / "research" / "sleeve2_engine.py").read_bytes())
    h.update((ROOT / "research" / "sleeve2_preregister.py").read_bytes())
    h.update((ROOT / "research" / "satellite_data.py").read_bytes())
    return h.hexdigest()


def _slice_panel(panel: Panel, a: int, b: int) -> Panel:
    return Panel(
        panel.dates[a:b + 1], panel.tickers,
        panel.open[a:b + 1], panel.high[a:b + 1], panel.low[a:b + 1],
        panel.close[a:b + 1], panel.adj_open[a:b + 1], panel.adj_close[a:b + 1],
        panel.volume[a:b + 1], panel.member[a:b + 1], panel.sector,
        panel.rf[a:b + 1], panel.vix[a:b + 1],
        panel.spy_open[a:b + 1], panel.spy_close[a:b + 1],
    )


def _summarize(res, spy, kind: str) -> dict:
    wealth = res.mtm
    spy_w = spy.mtm
    start, end = res.equity.index[0], res.equity.index[-1]
    diff = (_period_returns(res.equity, kind) - _period_returns(spy.equity, kind)).dropna()
    # Align explicitly.
    both = pd.concat([
        _period_returns(res.equity, kind).rename("s"),
        _period_returns(spy.equity, kind).rename("b"),
    ], axis=1).dropna()
    diff = both["s"] - both["b"] if len(both) else diff
    t, n = _tstat(diff)
    post_w = res.liq
    return {
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "cagr": _cagr(wealth, start, end),
        "spy_cagr": _cagr(spy_w, spy.equity.index[0], spy.equity.index[-1]),
        "end_wealth": float(wealth),
        "spy_wealth": float(spy_w),
        "max_dd": _dd(res.equity),
        "spy_dd": _dd(spy.equity),
        "excess_t": t,
        "n_periods": n,
        "lag": _lag(diff),
        "years": _years(res.equity, spy.equity),
        "trades": _trade_stats(res.trades),
        "avg_names": res.avg_names,
        "time_in_market": res.time_in,
        "aftertax_cagr": _cagr(post_w, start, end),
        "aftertax_wealth": float(post_w),
        "tax_paid": res.tax_paid,
    }


def _judge(block, name, t_crit, swing_pit_cagr=None) -> dict:
    reasons = []
    def need(ok, msg):
        if not ok:
            reasons.append(msg)
    oos, a, b = block["OOS"], block["OOS_A"], block["OOS_B"]
    need(oos["cagr"] > oos["spy_cagr"], "OOS CAGR did not beat SPY")
    need(a["cagr"] > a["spy_cagr"], "2016-2019 CAGR did not beat SPY")
    need(b["cagr"] > b["spy_cagr"], "2020-end CAGR did not beat SPY")
    need(np.isfinite(oos["excess_t"]) and oos["excess_t"] >= t_crit and oos["n_periods"] >= 20,
         f"excess t {oos['excess_t']} on {oos['n_periods']} months, bar {t_crit:.2f}")
    need(oos["aftertax_wealth"] > oos["aftertax_spy"], "after-tax wealth did not beat SPY")
    if name == "ML_RANK" and swing_pit_cagr is not None:
        need(oos["cagr"] > swing_pit_cagr, "model did not beat the plain swing score out of sample")
    clears = len(reasons) == 0
    point = (
        oos["cagr"] > oos["spy_cagr"]
        and a["cagr"] > a["spy_cagr"]
        and b["cagr"] > b["spy_cagr"]
        and oos["aftertax_wealth"] > oos["aftertax_spy"]
    )
    if clears:
        conf = "high"
    elif point:
        conf = "low"
    else:
        conf = "none"
    return {"confirmed": clears, "confidence": conf, "reasons": reasons}


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _run_scheduled(panel, schedule, start, end, policy, spy_prices=False):
    a, b, mapped = slice_schedule(schedule, panel.dates, start, end)
    if spy_prices:
        dates = panel.dates[a:b + 1]
        res = simulate(
            dates,
            {"SPY": panel.spy_open[a:b + 1]},
            {"SPY": panel.spy_close[a:b + 1]},
            mapped, panel.rf[a:b + 1], panel.spy_close[a:b + 1],
            lambda t: COST_SPY, policy, equity0=SLEEVE,
        )
        return res
    sliced = _slice_panel(panel, a, b)
    return __import__("research.satellite_backtest", fromlist=["run_book"]).run_book(
        sliced, "", mapped, policy,
    )


def main():
    print("[sleeve2] panel", flush=True)
    panel, coverage = build_panel()
    cached = None
    key = _engine_key()
    if PICK_CACHE.exists():
        try:
            with PICK_CACHE.open("rb") as fh:
                blob = pickle.load(fh)
            if blob.get("key") == key:
                cached = blob["objs"]
                print("[sleeve2] loaded picks cache", flush=True)
        except Exception as exc:
            print(f"[sleeve2] cache unreadable ({exc})", flush=True)
    if cached is None:
        print("[sleeve2] features", flush=True)
        feat = build_features(panel)
        print("[sleeve2] swing picks", flush=True)
        pit = week_picks(panel, feat, "pit")
        plus = week_picks(panel, feat, "plus")
        print("[sleeve2] ml walk-forward", flush=True)
        ml = build_ml_picks(panel, feat)
        from research.satellite_data import EARN_CACHE
        earn = pd.read_parquet(EARN_CACHE) if EARN_CACHE.exists() else pd.DataFrame()
        pead = build_pead_strong(panel, feat, earn)
        low = build_low_vol(panel, feat)
        mom = build_mom_trend(panel, feat)
        hall = build_halloween(panel)
        PICK_CACHE.parent.mkdir(exist_ok=True)
        with PICK_CACHE.open("wb") as fh:
            pickle.dump({"key": key, "objs": (pit, plus, ml, pead, low, mom, hall)}, fh)
        print("[sleeve2] picks cached", flush=True)
    else:
        pit, plus, ml, pead, low, mom, hall = cached

    windows = {
        "IS": (IS_START, IS_END),
        "OOS": (OOS_START, str(panel.dates[-1].date())),
        "OOS_A": (OOS_START, OOS_A_END),
        "OOS_B": (OOS_B_START, str(panel.dates[-1].date())),
    }
    specs = {
        "SWING_PIT": ("swing", pit, False, False),
        "SWING_PLUS": ("swing", plus, False, False),
        "SWING_EXIT": ("swing", pit, True, True),
        "PEAD_STRONG": ("sched", pead, False, False),
        "LOW_VOL": ("sched", low, False, False),
        "HALLOWEEN": ("spy", hall, False, False),
        "MOM_TREND": ("sched", mom, False, False),
        "ML_RANK": ("swing", ml, False, False),
    }
    t_crit = float(norm.ppf(1.0 - (FAMILY_ALPHA / len(FAMILY)) / 2.0))
    results = {}
    for name, (kind, obj, pyr, dead) in specs.items():
        print(f"[sleeve2] {name}", flush=True)
        results[name] = {}
        for wname, (start, end) in windows.items():
            if kind == "swing":
                pre = simulate_swing(panel, obj, start, end, pyramid=pyr, dead_money=dead, policy=PRETAX)
                post = simulate_swing(panel, obj, start, end, pyramid=pyr, dead_money=dead, policy=AFTERTAX)
            elif kind == "spy":
                pre = _run_scheduled(panel, obj, start, end, PRETAX, spy_prices=True)
                post = _run_scheduled(panel, obj, start, end, AFTERTAX, spy_prices=True)
            else:
                pre = _run_scheduled(panel, obj, start, end, PRETAX, spy_prices=False)
                post = _run_scheduled(panel, obj, start, end, AFTERTAX, spy_prices=False)
            a, b, _ = slice_schedule([(0, {})], panel.dates, start, end)
            sliced = _slice_panel(panel, a, b)
            spy_pre = run_spy(sliced, PRETAX)
            spy_post = run_spy(sliced, AFTERTAX)
            block = _summarize(pre, spy_pre, "monthly")
            block["aftertax_cagr"] = _cagr(post.liq, post.equity.index[0], post.equity.index[-1])
            block["aftertax_wealth"] = float(post.liq)
            block["aftertax_spy"] = float(spy_post.liq)
            block["tax_paid"] = float(post.tax_paid)
            block["trades"] = _trade_stats(pre.trades)
            results[name][wname] = block
            print(
                f"[sleeve2] {name} {wname} cagr={block['cagr']:.4f} spy={block['spy_cagr']:.4f} "
                f"t={block['excess_t']} trades={block['trades'].get('n')}",
                flush=True,
            )

    pit_cagr = results["SWING_PIT"]["OOS"]["cagr"]
    verdicts = {n: _judge(results[n], n, t_crit, pit_cagr) for n in FAMILY}
    ranking = sorted(
        ({"name": n, "oos_cagr": results[n]["OOS"]["cagr"], "spy_cagr": results[n]["OOS"]["spy_cagr"],
          "excess_t": results[n]["OOS"]["excess_t"], "confidence": verdicts[n]["confidence"],
          "confirmed": verdicts[n]["confirmed"]} for n in FAMILY),
        key=lambda r: (-(r["oos_cagr"] if r["oos_cagr"] is not None else -9), r["name"]),
    )
    payload = {
        "preregister_sha256": hashlib.sha256((ROOT / "research" / "sleeve2_preregister.py").read_bytes()).hexdigest(),
        "coverage": coverage,
        "critical_t": t_crit,
        "family": FAMILY,
        "confirmed": [n for n, v in verdicts.items() if v["confirmed"]],
        "ranking": ranking,
        "verdicts": verdicts,
        "results": results,
        "data_end": str(panel.dates[-1].date()),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "sleeve2_metrics.json").write_text(json.dumps(_clean(payload), indent=2))
    print(f"[sleeve2] confirmed={payload['confirmed'] or 'none'}", flush=True)
    print(f"[sleeve2] best {ranking[0]['name']} cagr {ranking[0]['oos_cagr']} conf {ranking[0]['confidence']}", flush=True)


if __name__ == "__main__":
    main()
