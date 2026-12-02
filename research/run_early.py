"""Run the early-winner study and write research_output/early_metrics.json.

Rule choice uses week-ends through 2016 only. The file early_rules.json is
written before any test-window equity is computed.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.early_backtest import plan_entries, simulate, trade_summary, weekly_ma
from research.early_features import (
    all_episodes,
    combine,
    early_recall,
    measure,
    rank_menu,
    shrink_conjunction,
    snapshot,
)
from research.early_preregister import (
    ATR_MULT,
    CONJ_MIN,
    DESCRIBE_START,
    DIAGNOSTIC,
    FAMILY_ALPHA,
    FORWARD,
    MENU,
    MIN_MONTHS,
    MIN_STOP_PCT,
    N_MIN,
    NAMED,
    PCT_INIT,
    SLEEVE,
    TAX_LT,
    TAX_LT_DAYS,
    TAX_ST,
    TEST_A_END,
    TEST_B_START,
    TEST_START,
    TRAIN_LIQUIDATE,
    TRAIN_SIGNAL_END,
    TRAIN_SIGNAL_START,
    WIN_STRICT,
    WIN_THRESHOLD,
)
from research.satellite_backtest import GICS_TO_ETF
from research.satellite_data import DATA, build_panel, download_events
from research.satellite_preregister import COST_SPY
from research.simulate import TaxPolicy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research_output"
PRETAX = TaxPolicy(False, st=0.0, lt=0.0, qual_div=0.0, ord_div=0.0, interest=0.0)
AFTERTAX = TaxPolicy(
    True, st=TAX_ST, lt=TAX_LT, qual_div=TAX_LT, ord_div=TAX_ST, interest=TAX_ST, lt_days=TAX_LT_DAYS,
)


def _hash() -> str:
    h = hashlib.sha256()
    for name in ("early_preregister.py", "early_features.py", "early_backtest.py"):
        h.update((ROOT / "research" / name).read_bytes())
    return h.hexdigest()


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
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return obj


def _bounds(dates: pd.DatetimeIndex, start: str, end: str) -> tuple[int, int]:
    i0 = int(dates.searchsorted(pd.Timestamp(start)))
    i1 = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    i1 = min(i1, len(dates) - 1)
    if i0 > i1:
        raise RuntimeError(f"empty window {start} {end}")
    return i0, i1


def _weeks(dates, week_end, start: str, end: str) -> np.ndarray:
    idx = np.flatnonzero(week_end)
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    keep = (dates[idx] >= s) & (dates[idx] <= e)
    return idx[keep]


def _cagr(wealth: float, start, end) -> float:
    days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    if wealth <= 0 or SLEEVE <= 0:
        return -1.0
    return float((wealth / SLEEVE) ** (365.25 / days) - 1.0)


def _dd(equity: pd.Series) -> float:
    curve = pd.concat([
        pd.Series({equity.index[0] - pd.Timedelta(seconds=1): float(SLEEVE)}),
        equity,
    ])
    peak = curve.cummax()
    return float((curve / peak - 1.0).min())


def _monthly(equity: pd.Series) -> pd.Series:
    curve = pd.concat([
        pd.Series({equity.index[0] - pd.Timedelta(seconds=1): float(SLEEVE)}),
        equity.dropna(),
    ])
    per = curve.resample("ME").last().dropna()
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


def _years(sleeve: pd.Series, spy: pd.Series) -> list[dict]:
    both = pd.concat([
        _monthly(sleeve).rename("s"),
        _monthly(spy).rename("b"),
    ], axis=1).dropna()
    out = []
    if both.empty:
        return out
    for year, chunk in both.groupby(both.index.year):
        ss = float(np.prod(1.0 + chunk["s"]) - 1.0)
        bb = float(np.prod(1.0 + chunk["b"]) - 1.0)
        out.append({"year": int(year), "sleeve": ss, "spy": bb, "lagged": bool(ss < bb)})
    return out


def _summarize(res, spy) -> dict:
    start, end = res.equity.index[0], res.equity.index[-1]
    both = pd.concat([
        _monthly(res.equity).rename("s"),
        _monthly(spy.equity).rename("b"),
    ], axis=1).dropna()
    diff = both["s"] - both["b"] if len(both) else pd.Series(dtype=float)
    t, n = _tstat(diff)
    years = _years(res.equity, spy.equity)
    return {
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "cagr": _cagr(res.mtm, start, end),
        "spy_cagr": _cagr(spy.mtm, spy.equity.index[0], spy.equity.index[-1]),
        "end_wealth": float(res.mtm),
        "spy_wealth": float(spy.mtm),
        "max_dd": _dd(res.equity),
        "spy_dd": _dd(spy.equity),
        "excess_t": t,
        "n_periods": n,
        "months_ahead": float((diff > 0).mean()) if len(diff) else None,
        "years": years,
        "years_lagged": int(sum(1 for y in years if y["lagged"])),
        "years_n": len(years),
        "trades": trade_summary(res.trades),
        "avg_names": res.avg_names,
        "time_in_market": res.time_in,
        "interest": res.interest,
    }


def _judge(block, t_crit: float) -> dict:
    reasons = []

    def need(ok, msg):
        if not ok:
            reasons.append(msg)

    full, a, b = block["TEST"], block["TEST_A"], block["TEST_B"]
    need(full["cagr"] > full["spy_cagr"], "test CAGR did not beat SPY")
    need(a["cagr"] > a["spy_cagr"], "2018-2021 CAGR did not beat SPY")
    need(b["cagr"] > b["spy_cagr"], "2022-end CAGR did not beat SPY")
    need(
        np.isfinite(full["excess_t"]) and full["excess_t"] >= t_crit and full["n_periods"] >= MIN_MONTHS,
        f"excess t {full['excess_t']} on {full['n_periods']} months, bar {t_crit:.2f}",
    )
    need(full["aftertax_wealth"] > full["aftertax_spy"], "after-tax wealth did not beat SPY")
    point = (
        full["cagr"] > full["spy_cagr"]
        and a["cagr"] > a["spy_cagr"]
        and b["cagr"] > b["spy_cagr"]
        and full["aftertax_wealth"] > full["aftertax_spy"]
    )
    if not reasons:
        conf = "high"
    elif point:
        conf = "low"
    else:
        conf = "none"
    return {"confirmed": len(reasons) == 0, "confidence": conf, "reasons": reasons}


def _run_spy(panel, i0, i1, policy):
    o = panel.spy_open.reshape(-1, 1)
    c = panel.spy_close.reshape(-1, 1)
    n = len(panel.dates)
    entries = {int(i0): [(0, 0.50)]}
    return simulate(
        panel.dates, o, c, c, c, entries,
        np.zeros((n, 1)), np.zeros(n, dtype=bool),
        panel.rf, panel.spy_close, ["SPY"],
        i0, i1, "hold", policy, cost=COST_SPY, sizing="all",
    )


def _run_rule(panel, feat, flag, stop_pct, ma10, i0, i1, signal_start, signal_end, exit_mode, policy):
    entries = plan_entries(
        panel.dates, feat["week_end"], flag, feat["rs_pct"], stop_pct,
        panel.tickers, i0, i1, pd.Timestamp(signal_start), pd.Timestamp(signal_end),
    )
    return simulate(
        panel.dates, panel.adj_open, feat["high_adj"], feat["low_adj"], panel.adj_close,
        entries, ma10, feat["week_end"], panel.rf, panel.spy_close, panel.tickers,
        i0, i1, exit_mode, policy,
    )


def _portrait(episodes, feat, phase: str, i_lo: int, i_hi: int, eligible_only: bool) -> dict:
    snaps = []
    for ep in episodes:
        if ep["trough"] < i_lo or ep["trough"] > i_hi:
            continue
        idx = ep[phase]
        if idx is None:
            continue
        if eligible_only and not feat["eligible"][idx, ep["j"]]:
            continue
        snaps.append(snapshot(feat, idx, ep["j"]))
    out = {"n": len(snaps)}
    if not snaps:
        return out
    for key in snaps[0]:
        vals = [s[key] for s in snaps]
        if isinstance(vals[0], bool):
            out[key] = float(np.mean(vals))
        else:
            num = [v for v in vals if isinstance(v, (int, float)) and v is not None and np.isfinite(v)]
            out[key] = float(np.median(num)) if num else None
    return out


def _load_panel():
    cache = DATA / "early_panel.pkl"
    stamp = (DATA / "satellite_prices.parquet").stat().st_mtime
    if cache.exists():
        try:
            with cache.open("rb") as fh:
                blob = pickle.load(fh)
            if blob.get("stamp") == stamp and "spy_open" in blob["panel"].__dict__:
                print("[early] panel cache", flush=True)
                return blob["panel"], blob["stats"]
        except Exception as exc:
            print(f"[early] panel cache unreadable ({exc})", flush=True)
    panel, stats = build_panel()
    with cache.open("wb") as fh:
        pickle.dump({"stamp": stamp, "panel": panel, "stats": stats}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return panel, stats


def _subindustry() -> dict[str, str]:
    path = DATA / "subindustry_map.csv"
    if path.exists():
        frame = pd.read_csv(path, index_col=0)
        return {str(k): str(v) for k, v in frame.iloc[:, 0].items()}
    try:
        from research.satellite_data import WIKI, _get
        import io
        table = pd.read_html(io.BytesIO(_get(WIKI)))[0]
        sym = table["Symbol"].astype(str).str.upper().str.replace(".", "-", regex=False)
        col = "GICS Sub-Industry" if "GICS Sub-Industry" in table.columns else None
        if col is None:
            return {}
        out = pd.Series(table[col].astype(str).to_numpy(), index=sym)
        out = out[~out.index.duplicated(keep="last")]
        out.to_csv(path, header=["subindustry"])
        return {str(k): str(v) for k, v in out.items()}
    except Exception as exc:
        print(f"[early] sub-industry skipped ({exc})", flush=True)
        return {}


def _pick_named(episodes, dates, ticker, start, end):
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    best = None
    best_key = None
    for ep in episodes:
        if ep["ticker"] != ticker:
            continue
        tr = pd.Timestamp(ep["trough_date"])
        pk = pd.Timestamp(ep["peak_date"])
        overlap_left = max(tr, s)
        overlap_right = min(pk, e)
        overlap = (overlap_right - overlap_left).days
        inside = overlap >= 0 or (s <= pk <= e) or (s <= tr <= e)
        if not inside:
            continue
        key = (max(overlap, 0), ep["gain"])
        if best_key is None or key > best_key:
            best_key = key
            best = ep
    return best


def _controls2(dates, feat, flag, i: int, j: int) -> dict:
    weeks = np.flatnonzero(feat["week_end"])
    prior = weeks[weeks <= i]
    if len(prior) == 0:
        return {"week": None, "n_same_signal": 0, "n_labeled": 0, "n_winners": 0, "precision": None}
    w = int(prior[-1])
    elig = feat["eligible"][w].copy()
    if 0 <= j < len(elig):
        elig[j] = False
    sig = flag[w] & elig
    lab = feat["label"][w]
    labeled = sig & np.isfinite(lab)
    n = int(sig.sum())
    n_lab = int(labeled.sum())
    winners = int(np.nansum(lab[labeled])) if n_lab else 0
    return {
        "week": str(dates[w].date()),
        "n_same_signal": n,
        "n_labeled": n_lab,
        "n_winners": winners,
        "precision": (winners / n_lab) if n_lab else None,
    }


def _named_block(panel, feat, episodes, rules, subind) -> list[dict]:
    out = []
    for ticker, start, end in NAMED:
        ep = _pick_named(episodes, panel.dates, ticker, start, end)
        block = {
            "ticker": ticker,
            "window": [start, end],
            "in_panel": ticker in panel.col,
            "sector": None,
            "subindustry": subind.get(ticker),
            "run": None,
        }
        if ticker in panel.col:
            j = panel.col[ticker]
            block["sector"] = panel.sector[j] or None
            block["sector_etf"] = GICS_TO_ETF.get(panel.sector[j], "") or None
        if ep is None:
            block["note"] = "No 150% run inside a year overlapped this window."
            if ticker in panel.col:
                j = panel.col[ticker]
                i0, i1 = _bounds(panel.dates, start, end)
                segment = panel.adj_close[i0:i1 + 1, j]
                if np.isfinite(segment).any():
                    k = i0 + int(np.nanargmin(segment))
                    snap = snapshot(feat, k, j)
                    snap["price"] = float(panel.close[k, j])
                    block["window_low"] = {
                        "date": str(panel.dates[k].date()),
                        "price": snap["price"],
                        "state": snap,
                        "max_close": float(np.nanmax(panel.close[i0:i1 + 1, j])),
                    }
            out.append(block)
            continue
        j = ep["j"]
        run = {
            "trough_date": ep["trough_date"],
            "plus25_date": ep["plus25_date"],
            "plus50_date": ep["plus50_date"],
            "peak_date": ep["peak_date"],
            "gain": ep["gain"],
            "days": ep["days"],
            "open_ended": ep["open_ended"],
            "met_200": ep["gain"] >= WIN_STRICT,
            "member_trough": ep["member_trough"],
            "member_plus25": ep["member_plus25"],
            "eligible_trough": ep["eligible_trough"],
            "eligible_plus25": ep["eligible_plus25"],
            "price_trough": float(panel.close[ep["trough"], j]),
            "price_peak": float(panel.close[ep["peak"], j]),
        }
        phases = {}
        for name, idx in (("trough", ep["trough"]), ("plus25", ep["plus25"])):
            if idx is None:
                continue
            snap = snapshot(feat, idx, j)
            snap["price"] = float(panel.close[idx, j])
            snap["adj_close"] = float(panel.adj_close[idx, j])
            phases[name] = snap
        run["state"] = phases
        # Controls: other eligible names with the same rule on the +25% week.
        if ep["plus25"] is not None:
            run["controls"] = {
                rname: _controls2(panel.dates, feat, flag, ep["plus25"], j)
                for rname, flag in rules.items()
            }
        block["run"] = run
        out.append(block)
    return out


def _counts(episodes, dates, i_lo, i_hi) -> dict:
    rows = [ep for ep in episodes if i_lo <= ep["trough"] <= i_hi]
    by_year = {}
    for ep in rows:
        year = int(ep["trough_date"][:4])
        cell = by_year.setdefault(year, {"n_150": 0, "n_200": 0, "eligible_plus25": 0, "member_trough": 0})
        cell["n_150"] += 1
        if ep["gain"] >= WIN_STRICT:
            cell["n_200"] += 1
        if ep["eligible_plus25"]:
            cell["eligible_plus25"] += 1
        if ep["member_trough"]:
            cell["member_trough"] += 1
    days = [ep["days"] for ep in rows]
    to25 = [ep["plus25"] - ep["trough"] for ep in rows if ep["plus25"] is not None]
    return {
        "n": len(rows),
        "n_200": int(sum(1 for ep in rows if ep["gain"] >= WIN_STRICT)),
        "n_names": len({ep["ticker"] for ep in rows}),
        "member_at_trough": int(sum(1 for ep in rows if ep["member_trough"])),
        "member_at_plus25": int(sum(1 for ep in rows if ep["member_plus25"])),
        "eligible_at_plus25": int(sum(1 for ep in rows if ep["eligible_plus25"])),
        "open_ended": int(sum(1 for ep in rows if ep["open_ended"])),
        "median_days": float(np.median(days)) if days else None,
        "median_days_to_plus25": float(np.median(to25)) if to25 else None,
        "by_year": {str(k): by_year[k] for k in sorted(by_year)},
    }


def _wf_signal(panel, feat, week_idx) -> tuple[np.ndarray, dict]:
    """One feature per year. The ranking for year Y cannot see year Y."""
    dates = panel.dates
    signal = np.zeros(feat["eligible"].shape, dtype=bool)
    chosen = {}
    first_year = pd.Timestamp(TEST_START).year
    last_year = int(dates[-1].year)
    for year in range(first_year, last_year + 1):
        start_i = int(dates.searchsorted(pd.Timestamp(f"{year}-01-01")))
        cutoff = start_i - FORWARD - 1
        usable = week_idx[(week_idx <= cutoff) & (dates[week_idx] >= pd.Timestamp(TRAIN_SIGNAL_START))]
        stats = {
            name: measure(feat[name], feat["label"], feat["eligible"], usable, feat["fwd_gain"])
            for name in MENU
        }
        ranked = rank_menu(stats, N_MIN)
        pick = ranked[0] if ranked else None
        chosen[str(year)] = {
            "feature": pick,
            "lift": None if pick is None else stats[pick]["lift"],
            "precision": None if pick is None else stats[pick]["precision"],
            "n": 0 if pick is None else stats[pick]["n"],
            "base_rate": None if pick is None else stats[pick]["base_rate"],
        }
        if pick is None:
            continue
        in_year = week_idx[
            (dates[week_idx] >= pd.Timestamp(f"{year}-01-01"))
            & (dates[week_idx] < pd.Timestamp(f"{year + 1}-01-01"))
        ]
        for w in in_year:
            signal[int(w)] = feat[pick][int(w)] & feat["eligible"][int(w)]
    return signal, chosen


def _menu_table(feat, weeks) -> dict:
    out = {}
    for name in MENU + DIAGNOSTIC:
        out[name] = measure(feat[name], feat["label"], feat["eligible"], weeks, feat["fwd_gain"])
    return out


def main():
    print("[early] panel", flush=True)
    panel, coverage = _load_panel()
    print(f"[early] {len(panel.tickers)} names through {panel.dates[-1].date()}", flush=True)
    earn, ups = download_events(panel.tickers)
    print(f"[early] events earn {len(earn)} upgrades {len(ups)}", flush=True)
    from research.early_features import compute_features
    print("[early] features", flush=True)
    feat = compute_features(panel, earn, ups)
    print(f"[early] event coverage {feat['events']}", flush=True)

    print("[early] episodes", flush=True)
    episodes = all_episodes(panel, feat, WIN_THRESHOLD)
    i_desc0, _ = _bounds(panel.dates, DESCRIBE_START, str(panel.dates[-1].date()))
    described = [ep for ep in episodes if ep["trough"] >= i_desc0]
    print(f"[early] runs since 2010: {len(described)}", flush=True)

    train_weeks = _weeks(panel.dates, feat["week_end"], TRAIN_SIGNAL_START, TRAIN_SIGNAL_END)
    # The selection sample is not allowed to contain a 2017-or-later signal.
    assert panel.dates[train_weeks].max() <= pd.Timestamp(TRAIN_SIGNAL_END)
    print(f"[early] train weeks {len(train_weeks)} {panel.dates[train_weeks[0]].date()} → {panel.dates[train_weeks[-1]].date()}", flush=True)
    train_stats = _menu_table(feat, train_weeks)
    order = rank_menu(train_stats, N_MIN)
    thin = False
    if not order:
        thin = True
        order = sorted(MENU, key=lambda name: -train_stats[name]["n"])[:1]

    def n_of(names, weeks=train_weeks):
        if not names:
            return 0
        return measure(combine(feat, names), feat["label"], feat["eligible"], weeks)["n"]

    top1 = order[:1]
    top2 = shrink_conjunction(order[:2], n_of, CONJ_MIN) if len(order) >= 2 else list(top1)
    top3 = shrink_conjunction(order[:3], n_of, CONJ_MIN) if len(order) >= 3 else list(top2)
    gap_name = "earn_gap" if train_stats["earn_gap"]["n"] >= N_MIN else "vol_2x"
    user = ["new_high_252", "rs90", "sector_top2", gap_name]

    specs = []
    seen = []
    for name, parts in (
        ("TOP1_MA", top1),
        ("TOP2_MA", top2),
        ("TOP3_MA", top3),
        ("USER_MA", user),
    ):
        if parts in seen:
            print(f"[early] {name} duplicates {parts}, not retested", flush=True)
            continue
        seen.append(list(parts))
        specs.append((name, list(parts), "ma"))

    print("[early] selection", [(n, p) for n, p, _ in specs], "gap", gap_name, "thin", thin, flush=True)

    ma_stop = np.where(np.isfinite(feat["atr_pct"]), np.maximum(ATR_MULT * feat["atr_pct"], MIN_STOP_PCT), np.nan)
    pct_stop = np.full(panel.adj_close.shape, PCT_INIT)
    ma10 = weekly_ma(panel.adj_close, feat["week_end"], 10)
    i_tr0, i_tr1 = _bounds(panel.dates, TRAIN_SIGNAL_START, TRAIN_LIQUIDATE)

    print("[early] train books, to choose the percent-exit entry", flush=True)
    train_cagr = []
    for name, parts, mode in specs:
        flag = combine(feat, parts)
        pre = _run_rule(
            panel, feat, flag, ma_stop, ma10, i_tr0, i_tr1,
            TRAIN_SIGNAL_START, TRAIN_SIGNAL_END, mode, PRETAX,
        )
        cagr = _cagr(pre.mtm, pre.equity.index[0], pre.equity.index[-1])
        train_cagr.append({"name": name, "parts": parts, "train_cagr": cagr, "trades": pre.trades and trade_summary(pre.trades)})
        print(f"[early] train {name} cagr {cagr:.4f} trades {train_cagr[-1]['trades'].get('n')}", flush=True)
    train_cagr.sort(key=lambda row: (-row["train_cagr"], len(row["parts"]), row["name"]))
    best = train_cagr[0]
    best_parts = list(best["parts"])
    # The percent exit is a second test of that entry, even if the entry is
    # already in the MA family. It is not a duplicate: the exit is different.
    specs.append(("BEST_PCT", best_parts, "pct"))

    print("[early] walk-forward ranking", flush=True)
    all_weeks = np.flatnonzero(feat["week_end"])
    wf_flag, wf_chosen = _wf_signal(panel, feat, all_weeks)
    print("[early] walk-forward", {y: v["feature"] for y, v in wf_chosen.items()}, flush=True)

    family = [(name, parts, mode, combine(feat, parts)) for name, parts, mode in specs]
    family.append(("WF_MA", ["(re-ranked each year)"], "ma", wf_flag))

    rules_doc = {
        "preregister_sha256": hashlib.sha256((ROOT / "research" / "early_preregister.py").read_bytes()).hexdigest(),
        "engine_sha256": _hash(),
        "train_signal_end": TRAIN_SIGNAL_END,
        "thin_menu": thin,
        "ranked_features": order,
        "earnings_gap_in_user_rule": gap_name == "earn_gap",
        "user_gap_feature": gap_name,
        "train_feature_stats": train_stats,
        "train_cagr": train_cagr,
        "best_entry_for_percent_exit": best["name"],
        "best_parts": best_parts,
        "family": [{"name": n, "parts": p, "exit": m} for n, p, m, _ in family],
        "walk_forward": wf_chosen,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "early_rules.json").write_text(json.dumps(_clean(rules_doc), indent=2))
    print("[early] rules locked in research_output/early_rules.json", flush=True)

    # --- nothing above this line reads a test-window equity ---
    t_crit = float(norm.ppf(1.0 - (FAMILY_ALPHA / len(family)) / 2.0))
    windows = {
        "TEST": (TEST_START, str(panel.dates[-1].date()), TEST_START, str(panel.dates[-1].date())),
        "TEST_A": (TEST_START, TEST_A_END, TEST_START, TEST_A_END),
        "TEST_B": (TEST_B_START, str(panel.dates[-1].date()), TEST_B_START, str(panel.dates[-1].date())),
    }
    results = {}
    for name, parts, mode, flag in family:
        print(f"[early] test {name}", flush=True)
        results[name] = {}
        stop = pct_stop if mode == "pct" else ma_stop
        for wname, (sim_start, sim_end, sig_start, sig_end) in windows.items():
            i0, i1 = _bounds(panel.dates, sim_start, sim_end)
            pre = _run_rule(panel, feat, flag, stop, ma10, i0, i1, sig_start, sig_end, mode, PRETAX)
            post = _run_rule(panel, feat, flag, stop, ma10, i0, i1, sig_start, sig_end, mode, AFTERTAX)
            spy_pre = _run_spy(panel, i0, i1, PRETAX)
            spy_post = _run_spy(panel, i0, i1, AFTERTAX)
            block = _summarize(pre, spy_pre)
            block["aftertax_wealth"] = float(post.liq)
            block["aftertax_spy"] = float(spy_post.liq)
            block["aftertax_cagr"] = _cagr(post.liq, post.equity.index[0], post.equity.index[-1])
            block["tax_paid"] = float(post.tax_paid)
            results[name][wname] = block
            print(
                f"[early] {name} {wname} cagr={block['cagr']:.4f} spy={block['spy_cagr']:.4f} "
                f"t={block['excess_t']} trades={block['trades'].get('n')} "
                f"at={block['aftertax_wealth']:.0f}",
                flush=True,
            )

    verdicts = {name: _judge(results[name], t_crit) for name, _, _, _ in family}

    # Test-window precision. Reported, not used to pick the rules above.
    test_weeks = _weeks(panel.dates, feat["week_end"], TEST_START, str(panel.dates[-1].date()))
    # Drop weeks whose one-year outcome is not finished, so the tail is not
    # called a failure just because the year has not elapsed.
    test_weeks = test_weeks[test_weeks + FORWARD < len(panel.dates)]
    test_stats = _menu_table(feat, test_weeks)
    rule_precision = {}
    for name, parts, mode, flag in family:
        if name == "WF_MA":
            rule_precision[name] = {
                "train": measure(flag, feat["label"], feat["eligible"], train_weeks, feat["fwd_gain"]),
                "test": measure(flag, feat["label"], feat["eligible"], test_weeks, feat["fwd_gain"]),
            }
            continue
        rule_precision[name] = {
            "parts": parts,
            "train": measure(combine(feat, parts), feat["label"], feat["eligible"], train_weeks, feat["fwd_gain"]),
            "test": measure(flag, feat["label"], feat["eligible"], test_weeks, feat["fwd_gain"]),
        }

    i_te0, i_te1 = _bounds(panel.dates, TEST_START, str(panel.dates[-1].date()))
    i_tr_sig1 = int(panel.dates.searchsorted(pd.Timestamp(TRAIN_SIGNAL_END), side="right")) - 1
    recall = {}
    for name, parts, mode, flag in family:
        recall[name] = {
            "train": early_recall(described, flag, feat["week_end"], feat["eligible"], i_desc0, i_tr_sig1),
            "test": early_recall(described, flag, feat["week_end"], feat["eligible"], i_te0, i_te1),
        }

    subind = _subindustry()
    rule_flags = {name: flag for name, _, _, flag in family if name in ("USER_MA", "TOP1_MA", "WF_MA", "BEST_PCT")}
    named = _named_block(panel, feat, described, rule_flags, subind)
    counts = _counts(described, panel.dates, i_desc0, len(panel.dates) - 1)
    top = sorted(described, key=lambda ep: -ep["gain"])[:25]
    # Price onto the brief. _episode_brief's price helper is a stub; fill here.
    top_rows = []
    for ep in top:
        row = {
            "ticker": ep["ticker"],
            "trough_date": ep["trough_date"],
            "plus25_date": ep["plus25_date"],
            "peak_date": ep["peak_date"],
            "gain": ep["gain"],
            "days": ep["days"],
            "open_ended": ep["open_ended"],
            "member_trough": ep["member_trough"],
            "eligible_plus25": ep["eligible_plus25"],
            "price_trough": float(panel.close[ep["trough"], ep["j"]]),
            "price_peak": float(panel.close[ep["peak"], ep["j"]]),
        }
        if ep["plus25"] is not None:
            snap = snapshot(feat, ep["plus25"], ep["j"])
            snap["price"] = float(panel.close[ep["plus25"], ep["j"]])
            row["at_plus25"] = snap
        top_rows.append(row)

    portrait = {
        "all_at_trough": _portrait(described, feat, "trough", i_desc0, len(panel.dates) - 1, False),
        "all_at_plus25": _portrait(described, feat, "plus25", i_desc0, len(panel.dates) - 1, False),
        "eligible_at_plus25": _portrait(described, feat, "plus25", i_desc0, len(panel.dates) - 1, True),
        "train_at_plus25": _portrait(described, feat, "plus25", i_desc0, i_tr_sig1, False),
    }

    confirmed = [name for name, v in verdicts.items() if v["confirmed"]]
    ranking = sorted(
        (
            {
                "name": name,
                "test_cagr": results[name]["TEST"]["cagr"],
                "spy_cagr": results[name]["TEST"]["spy_cagr"],
                "excess_t": results[name]["TEST"]["excess_t"],
                "confidence": verdicts[name]["confidence"],
                "confirmed": verdicts[name]["confirmed"],
            }
            for name, _, _, _ in family
        ),
        key=lambda row: (-(row["test_cagr"] if row["test_cagr"] is not None else -9), row["name"]),
    )
    payload = {
        "preregister_sha256": rules_doc["preregister_sha256"],
        "engine_sha256": rules_doc["engine_sha256"],
        "coverage": coverage,
        "events": feat["events"],
        "data_end": str(panel.dates[-1].date()),
        "critical_t": t_crit,
        "family_n": len(family),
        "confirmed": confirmed,
        "ranking": ranking,
        "verdicts": verdicts,
        "results": results,
        "rules": {
            "ranked_features": order,
            "thin_menu": thin,
            "user_gap_feature": gap_name,
            "family": rules_doc["family"],
            "best_entry_for_percent_exit": best["name"],
            "train_cagr": [{"name": r["name"], "parts": r["parts"], "train_cagr": r["train_cagr"]} for r in train_cagr],
            "walk_forward": wf_chosen,
        },
        "precision": {"train_features": train_stats, "test_features": test_stats, "rules": rule_precision},
        "recall": recall,
        "runs": counts,
        "portrait": portrait,
        "top_runs": top_rows,
        "named": named,
        "sectors_unmapped": ["Real Estate", "Communication Services"],
        "removed_missing": coverage.get("removed_missing"),
    }
    (OUT / "early_metrics.json").write_text(json.dumps(_clean(payload), indent=2))
    print(f"[early] confirmed={confirmed or 'none'}", flush=True)
    print(f"[early] best {ranking[0]['name']} cagr {ranking[0]['test_cagr']} conf {ranking[0]['confidence']}", flush=True)


if __name__ == "__main__":
    main()
