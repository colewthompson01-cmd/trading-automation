"""Run the pre-registered study and write research_output/edge_metrics.json.

No threshold in here is a result. Windows, costs, and the pass/fail rule are
imported from preregister.py. This file only measures them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.data_load import build_market, required_tickers_present
from research.metrics import critical_t, excess_t, judge, monthly_returns, summarize
from research.preregister import (
    BASELINES,
    EQUITY0,
    FAMILY,
    GTAA_ASSETS,
    INFORMATIONAL,
    IS_END,
    OOS_A_END,
    OOS_B_START,
    OOS_START,
    SECTORS,
    SPLIT_2018,
    SPLIT_2022_END,
    SPLIT_2023,
    TIER,
)
from research.simulate import AFTERTAX, PRETAX, SimResult, run, run_close_to_open
from research.strategies import BUILDERS, build_all, constant_spy, equal_weight
from research.vrp import run_overlay

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research_output"
AUDIT = [
    "2020-02-19", "2020-03-23", "2020-04-01", "2020-06-01",
    "2022-01-03", "2022-06-30", "2022-10-14", "2023-01-03", "2024-01-02",
]


def _windows(last: pd.Timestamp) -> dict[str, tuple[str, pd.Timestamp]]:
    last_s = str(last.date())
    return {
        "IS": ("2003-01-02", IS_END),
        "OOS": (OOS_START, last_s),
        "OOS_A": (OOS_START, OOS_A_END),
        "OOS_B": (OOS_B_START, last_s),
        "Y2018_2022": (SPLIT_2018, SPLIT_2022_END),
        "Y2023_END": (SPLIT_2023, last_s),
    }


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _index_result(series: pd.Series, start, end, name: str) -> SimResult | None:
    s = series.dropna().sort_index()
    s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    s = s[s > 0]
    if len(s) < 20:
        return None
    wealth = EQUITY0 * (s / float(s.iloc[0]))
    return SimResult(
        name=name,
        equity=wealth,
        liq_wealth=float(wealth.iloc[-1]),
        mtm_wealth=float(wealth.iloc[-1]),
        exposure=pd.Series(1.0, index=wealth.index),
        equity_beta=pd.Series(1.0, index=wealth.index),
        sleeve={"equity": 1.0, "bond": 0.0, "gold": 0.0, "commodity": 0.0, "bills": 0.0},
        trades=[],
        turnover=0.0,
        tax_paid=0.0,
        interest=0.0,
        dividends=0.0,
    )


def _audit(sched, dates) -> dict:
    if sched is None:
        return {}
    out = {}
    for text in AUDIT:
        stamp = pd.Timestamp(text)
        prior = sched.target.index[sched.target.index <= stamp]
        if len(prior) == 0:
            continue
        row = sched.target.loc[prior[-1]]
        held = {k: float(v) for k, v in row.items() if abs(float(v)) > 1e-6}
        out[text] = {"asof": str(prior[-1].date()), "weights": held}
    return out


def _run_named(name, market, windows):
    """Returns (summaries_by_window, oos_pretax_result, oos_equity_monthly)."""
    summaries = {}
    oos_res = None
    monthly = None
    if name in ("OVERNIGHT", "WEEKEND"):
        mode = "overnight" if name == "OVERNIGHT" else "weekend"
        for wname, (a, b) in windows.items():
            summaries[wname] = {}
            for label, policy, end_mode in (("pretax", PRETAX, "mtm"), ("aftertax", AFTERTAX, "liq")):
                res = run_close_to_open(name, market, a, b, policy, mode)
                summaries[wname][label] = summarize(res, market.rf_daily, end_mode=end_mode)
                if wname == "OOS" and label == "pretax":
                    oos_res = res
                    monthly = res.equity.resample("ME").last()
        return summaries, oos_res, monthly

    if name == "VRP_OVERLAY":
        notes = None
        for wname, (a, b) in windows.items():
            summaries[wname] = {}
            for label, policy, end_mode in (("pretax", PRETAX, "mtm"), ("aftertax", AFTERTAX, "liq")):
                res, note = run_overlay(market, a, b, policy)
                summaries[wname][label] = summarize(res, market.rf_daily, end_mode=end_mode)
                if wname == "OOS" and label == "pretax":
                    oos_res = res
                    monthly = res.equity.resample("ME").last()
                    notes = {
                        "opened": note["opened"],
                        "skip_filter": note["skip_filter"],
                        "skip_credit": note["skip_credit"],
                        "skip_width": note["skip_width"],
                        "skip_data": note["skip_data"],
                        "avg_pnl": note["avg_pnl"],
                        "win_rate": note["win_rate"],
                        "n_settled": len(note["payoffs"]),
                    }
        return summaries, oos_res, monthly, notes

    sched = BUILDERS[name](market)
    for wname, (a, b) in windows.items():
        summaries[wname] = {}
        for label, policy, end_mode in (("pretax", PRETAX, "mtm"), ("aftertax", AFTERTAX, "liq")):
            res = run(sched, market, a, b, policy)
            summaries[wname][label] = summarize(res, market.rf_daily, end_mode=end_mode)
            if wname == "OOS" and label == "pretax":
                oos_res = res
                monthly = res.equity.resample("ME").last()
    return summaries, oos_res, monthly, sched


def main():
    print("[research] self-check import ok; loading prices", flush=True)
    market = build_market(refresh=False)
    missing = required_tickers_present(market)
    if missing:
        raise SystemExit(f"missing tickers: {missing}")
    last = market.dates[-1]
    windows = _windows(last)
    print(f"[research] {market.dates[0].date()} → {last.date()}  sessions={len(market.dates)}", flush=True)

    # Schedules are built inside _run_named so a lookahead bug in one rule
    # cannot be papered over by reusing a mutated frame.
    names = BASELINES + FAMILY + ["OVERNIGHT"]
    bundle = {}
    monthly_cols = {}
    schedules = {}
    for name in names:
        print(f"[research] {name}", flush=True)
        out = _run_named(name, market, windows)
        if name == "VRP_OVERLAY" or name not in ("OVERNIGHT", "WEEKEND"):
            summaries, oos_res, monthly, extra = out
        else:
            summaries, oos_res, monthly = out
            extra = None
        bundle[name] = {"summary": summaries, "oos": oos_res, "extra": extra}
        if monthly is not None:
            monthly_cols[name] = monthly
        if name in BUILDERS:
            schedules[name] = extra if name != "VRP_OVERLAY" else None

    # The WEEKEND branch returns 3 items; VRP and schedules return 4.
    # OVERNIGHT was handled. Rebuild WEEKEND explicitly if the branch above
    # mis-counted. The condition treats OVERNIGHT as the 3-tuple and every
    # other name, including WEEKEND, as a 4-tuple. WEEKEND is not in `names`
    # yet. Run it as informational beside OVERNIGHT.
    if "WEEKEND" not in bundle:
        print("[research] WEEKEND", flush=True)
        summaries, oos_res, monthly = _run_named("WEEKEND", market, windows)
        bundle["WEEKEND"] = {"summary": summaries, "oos": oos_res, "extra": None}
        monthly_cols["WEEKEND"] = monthly

    spy_oos = bundle["SPY_BH"]["oos"]
    spy_rets = monthly_returns(spy_oos.equity, EQUITY0)
    tcrit = critical_t(len(FAMILY))

    # Constant-mix and equal-weight diagnostics. Not members of the family,
    # so they are not in the Bonferroni count and cannot confirm an edge.
    print("[research] benchmarks", flush=True)
    diagnostics = {}
    for name in FAMILY:
        res = bundle[name]["oos"]
        if res is None:
            continue
        w = float(np.clip(res.exposure.mean(), 0.0, 1.0))
        cm = run(constant_spy(market, w, name=f"CMIX_{name}"), market, OOS_START, last, PRETAX)
        diagnostics[name] = {
            "avg_exposure": w,
            "constant_mix_spy": summarize(cm, market.rf_daily, end_mode="mtm"),
        }
        t_stat, n_m = excess_t(monthly_returns(res.equity, EQUITY0), spy_rets)
        diagnostics[name]["excess_t"] = t_stat
        diagnostics[name]["excess_n"] = n_m

    if "TQQQ_W" in bundle and bundle["TQQQ_W"]["oos"] is not None:
        w = float(np.clip(bundle["TQQQ_W"]["oos"].exposure.mean(), 0.0, 1.0))
        # Same average notional in TQQQ, rest bills, monthly. Diagnostic only.
        from research.simulate import Schedule
        reb = schedules["SMA200_W"].rebalance if "SMA200_W" in schedules else None
        target = pd.DataFrame({"TQQQ": w}, index=market.dates)
        # Reuse the monthly SPY mix machinery by pretending; build directly.
        cm = constant_spy(market, 0.0, name="CMIX_TQQQ_PLACEHOLDER")
        target = pd.DataFrame(0.0, index=market.dates, columns=["TQQQ"])
        target["TQQQ"] = w
        sched = Schedule("CMIX_TQQQ", target, cm.rebalance, ["TQQQ"])
        held = run(sched, market, OOS_START, last, PRETAX)
        diagnostics["TQQQ_W"]["constant_mix_tqqq"] = summarize(held, market.rf_daily, end_mode="mtm")
        _ = reb

    ew_gtaa = run(equal_weight(market, GTAA_ASSETS, "EW_GTAA"), market, OOS_START, last, PRETAX)
    ew_sec = run(equal_weight(market, SECTORS, "EW_SECTOR"), market, OOS_START, last, PRETAX)
    diagnostics["EW_GTAA"] = summarize(ew_gtaa, market.rf_daily, end_mode="mtm")
    diagnostics["EW_SECTOR"] = summarize(ew_sec, market.rf_daily, end_mode="mtm")

    # Published indexes, close to close, pre-tax. SPY_CC is the matching baseline.
    indexes = {}
    for key, series in (
        ("PUT_INDEX", market.put_index),
        ("BXM_INDEX", market.bxm_index),
        ("SPY_CC", market.close_adj["SPY"]),
    ):
        indexes[key] = {}
        for wname, (a, b) in windows.items():
            res = _index_result(series, a, b, key)
            indexes[key][wname] = None if res is None else summarize(res, market.rf_daily, end_mode="mtm")

    # Sanity: tradable SPY should land near the adjusted-close total return.
    spy_cagr = bundle["SPY_BH"]["summary"]["OOS"]["pretax"]["cagr"]
    adj = market.close_adj["SPY"].loc[OOS_START:last].dropna()
    days = max((adj.index[-1] - adj.index[0]).days, 1)
    adj_cagr = float((adj.iloc[-1] / adj.iloc[0]) ** (365.25 / days) - 1.0)
    spy_dd = bundle["SPY_BH"]["summary"]["OOS"]["pretax"]["max_dd"]
    print(f"[research] SPY OOS CAGR sim={spy_cagr:.3%} adj-close={adj_cagr:.3%} maxDD={spy_dd:.1%}", flush=True)
    if abs(spy_cagr - adj_cagr) > 0.015:
        raise SystemExit("SPY total return disagrees with adjusted closes by more than 1.5 points. Engine bug.")
    if not (-0.60 <= spy_dd <= -0.12):
        raise SystemExit(f"SPY OOS drawdown {spy_dd:.1%} is not a plausible 2016-now path.")

    verdicts = {}
    for name in FAMILY:
        s = bundle[name]["summary"]
        t_stat = diagnostics.get(name, {}).get("excess_t", float("nan"))
        verdicts[name] = judge(
            s["OOS"]["pretax"], s["OOS_A"]["pretax"], s["OOS_B"]["pretax"],
            bundle["SPY_BH"]["summary"]["OOS"]["pretax"],
            bundle["SPY_BH"]["summary"]["OOS_A"]["pretax"],
            bundle["SPY_BH"]["summary"]["OOS_B"]["pretax"],
            s["OOS"]["aftertax"],
            bundle["SPY_BH"]["summary"]["OOS"]["aftertax"],
            t_stat if t_stat is not None else float("nan"),
            tcrit,
        )

    confirmed = [k for k, v in verdicts.items() if v["confirmed"]]
    ranking = []
    for name in FAMILY + BASELINES:
        sharpe = bundle[name]["summary"]["OOS"]["pretax"]["sharpe"]
        ranking.append({"name": name, "oos_sharpe": sharpe, "confirmed": bool(verdicts.get(name, {}).get("confirmed", False))})
    ranking.sort(key=lambda r: (-(r["oos_sharpe"] if r["oos_sharpe"] is not None else -999), r["name"]))

    payload = {
        "preregister_sha256": hashlib.sha256((ROOT / "research" / "preregister.py").read_bytes()).hexdigest(),
        "data_start": str(market.dates[0].date()),
        "data_end": str(last.date()),
        "equity0": EQUITY0,
        "family": FAMILY,
        "tiers": TIER,
        "critical_t": tcrit,
        "n_tests": len(FAMILY),
        "spy_adj_cagr_oos": adj_cagr,
        "confirmed": confirmed,
        "ranking_oos_sharpe": ranking,
        "verdicts": verdicts,
        "strategies": {},
        "diagnostics": diagnostics,
        "indexes": indexes,
        "audit": {name: _audit(schedules.get(name), market.dates) for name in ("SMA200_W", "GTAA", "GEM", "TOM", "TQQQ_W", "RSI2")},
    }
    for name, blob in bundle.items():
        payload["strategies"][name] = blob["summary"]
        if name == "VRP_OVERLAY":
            payload["strategies"][name]["vrp_notes"] = blob["extra"]

    OUT.mkdir(exist_ok=True)
    (OUT / "edge_metrics.json").write_text(json.dumps(_clean(payload), indent=2))
    frame = pd.DataFrame(monthly_cols)
    frame.index = pd.to_datetime(frame.index)
    frame.to_csv(OUT / "oos_monthly_equity.csv")
    print(f"[research] confirmed={confirmed or 'none'}", flush=True)
    print(f"[research] wrote {OUT / 'edge_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
