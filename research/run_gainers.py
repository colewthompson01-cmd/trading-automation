"""Calendar-year top gainers, 2016 through 1 December 2026.

The screens live in gainers_universe.py. This file only measures them.
It writes research_output/gainers_summary.json. The prose is the report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.gainers_facts import download_facts, snapshot
from research.gainers_prices import PX_DIR, UNIVERSE_CSV
from research.gainers_score import score_batches
from research.gainers_universe import (
    BIOTECH_SIC,
    MIN_DOLLAR_VOL,
    MIN_MARKET_CAP,
    MIN_PRICE,
    POP_ALREADY,
    POP_SHARE,
    SPAC_SIC,
    is_spac_name,
)
from research.satellite_data import DATA, load_membership

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research_output"
YEAR_PATH = DATA / "gainers_years.parquet"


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


def _conflict(ret: float, ret_close: float) -> bool:
    if not np.isfinite(ret) or not np.isfinite(ret_close):
        return False
    if abs(ret - ret_close) <= 1.0:
        return False
    a, b = ret + 1.0, ret_close + 1.0
    if a <= 0 or b <= 0:
        return True
    return max(a, b) / min(a, b) > 3.0


def _sp_map(mem: pd.DataFrame) -> dict:
    out = {}
    for row in mem.itertuples(index=False):
        out.setdefault(row.ticker, []).append((row.start, row.end))
    return out


def _in_sp(intervals, ticker, day) -> bool:
    for start, end in intervals.get(ticker, []):
        if day >= start and (pd.isna(end) or day <= end):
            return True
    return False


def _attach(years: pd.DataFrame, facts: pd.DataFrame, universe: pd.DataFrame, mem) -> pd.DataFrame:
    uni = universe.drop_duplicates("ticker")
    years = years.merge(uni[["ticker", "name", "exchange", "cik"]], on="ticker", how="left")
    intervals = _sp_map(mem)
    by_cik = {}
    if facts is not None and len(facts):
        for cik, g in facts.groupby("cik"):
            by_cik[int(cik)] = g
    rows = []
    # Shares and financials are needed for every name that clears $5, so the
    # market-cap gate and the base rates use the same definitions.
    need = years[years["traded_start"] >= MIN_PRICE]
    print(f"[gainers] fundamentals for {len(need)} name-years", flush=True)
    cache = {}
    for rec in need.itertuples(index=False):
        cik = rec.cik
        asof = int(pd.Timestamp(rec.start).strftime("%Y%m%d"))
        key = (int(cik) if pd.notna(cik) else None, asof)
        if key not in cache:
            if key[0] is None or key[0] not in by_cik:
                cache[key] = snapshot(pd.DataFrame(), 0, asof)
            else:
                cache[key] = snapshot(by_cik[key[0]], key[0], asof)
        rows.append((rec.ticker, rec.year, cache[key]))
    fin = pd.DataFrame([
        {"ticker": t, "year": y, **snap} for t, y, snap in rows
    ])
    years = years.merge(fin, on=["ticker", "year"], how="left")
    years["in_sp500"] = [
        _in_sp(intervals, t, pd.Timestamp(d))
        for t, d in zip(years["ticker"], years["start"])
    ]
    shares = pd.to_numeric(years["shares"], errors="coerce")
    years["market_cap"] = shares * years["traded_start"]
    return years


def _scale_shares(years: pd.DataFrame) -> pd.DataFrame:
    """XBRL share counts are sometimes in thousands. Check liquid names."""
    liquid = years[(years["adv"] >= 100_000_000) & years["market_cap"].notna()]
    if liquid.empty:
        return years
    med = float(liquid["market_cap"].median())
    print(f"[gainers] median market cap of $100M+ ADV names: {med:.3e}", flush=True)
    if med < 5e7:
        years = years.copy()
        years["shares"] = years["shares"] * 1000.0
        years["market_cap"] = years["shares"] * years["traded_start"]
        print("[gainers] share counts looked like thousands; multiplied by 1000", flush=True)
    return years


def _reason(row) -> str | None:
    if not np.isfinite(row.traded_start) or row.traded_start < MIN_PRICE:
        return "price"
    cap_ok = np.isfinite(row.market_cap) and row.market_cap >= MIN_MARKET_CAP
    vol_ok = np.isfinite(row.adv) and row.adv >= MIN_DOLLAR_VOL
    if not (cap_ok or vol_ok):
        return "size"
    if bool(row.reverse_recent) or (np.isfinite(row.min_px_60) and row.min_px_60 < 1.0):
        return "reverse_split"
    if is_spac_name(str(row.name) if pd.notna(row.name) else "") or bool(row.spac_band):
        return "spac"
    sic = row.sic if pd.notna(getattr(row, "sic", np.nan)) else None
    try:
        sic_i = int(sic) if sic is not None and sic == sic else None
    except (TypeError, ValueError):
        sic_i = None
    if sic_i in SPAC_SIC:
        return "spac"
    if _conflict(row.ret, row.ret_close):
        return "adjustment"
    pop = row.pop_share
    already = row.pop_already
    if np.isfinite(pop) and pop > POP_SHARE and (not np.isfinite(already) or already < POP_ALREADY):
        if sic_i in BIOTECH_SIC:
            return "biotech_pop"
        return "one_day_pop"
    country = str(row.country) if pd.notna(getattr(row, "country", None)) else ""
    if country and country not in ("US", "None", "nan"):
        return "not_us"
    return None


def _pick(years: pd.DataFrame) -> dict:
    out = {}
    for year, g in years.groupby("year"):
        g = g.sort_values("ret", ascending=False)
        unfiltered = []
        for rec in g.itertuples(index=False):
            if not np.isfinite(rec.ret):
                continue
            unfiltered.append(rec)
            if len(unfiltered) == 3:
                break
        sane = []
        skipped = []
        seen_cik = set()
        for rec in g.itertuples(index=False):
            if not np.isfinite(rec.ret):
                continue
            why = _reason(rec)
            cik = int(rec.cik) if pd.notna(rec.cik) else None
            if why is None and cik is not None and cik in seen_cik:
                why = "share_class"
            if why is None:
                sane.append(rec)
                if cik is not None:
                    seen_cik.add(cik)
                if len(sane) == 3:
                    break
            elif len(sane) < 3 and why not in ("price", "size"):
                # Junk that beat the names we kept, so the filter is visible.
                skipped.append((rec, why))
        out[int(year)] = {"sane": sane[:3], "raw": unfiltered, "skipped": skipped[:8]}
    return out


def _rate(frame: pd.DataFrame, mask: pd.Series, observed: pd.Series | None = None) -> dict:
    """Rate of a trait. `observed` drops name-years where the input was missing."""
    if frame.empty:
        return {"n": 0, "hits": 0, "rate": None}
    use = frame
    m = mask
    if observed is not None:
        ok = observed.reindex(frame.index).fillna(False)
        use = frame[ok]
        m = mask.reindex(use.index)
    if use.empty:
        return {"n": 0, "hits": 0, "rate": None}
    m = m.fillna(False).astype(bool)
    return {"n": int(len(use)), "hits": int(m.sum()), "rate": float(m.mean())}


# (key, predicate, column that must be present before the rate is meaningful)
TRAITS = [
    ("prior_year_up_50", lambda d: d["prior_ret"] > 0.50, "prior_ret"),
    ("prior_year_positive", lambda d: d["prior_ret"] > 0, "prior_ret"),
    ("within_5pct_of_high", lambda d: d["dist_high"] >= 0.95, "dist_high"),
    ("at_least_30pct_off_high", lambda d: d["dist_high"] <= 0.70, "dist_high"),
    ("ma_stack", lambda d: d["ma_stack"].fillna(False).astype(bool), None),
    ("high_in_last_month", lambda d: d["days_since_high"] <= 21, "days_since_high"),
    ("volume_up_50", lambda d: d["vol_ratio"] >= 1.5, "vol_ratio"),
    ("vol_over_60", lambda d: d["vol_63"] >= 0.60, "vol_63"),
    ("revenue_growth_20", lambda d: d["rev_yoy"] > 0.20, "rev_yoy"),
    ("revenue_accelerating", lambda d: d["rev_accel"] > 0, "rev_accel"),
    ("profitable", lambda d: d["ni_latest"] > 0, "ni_latest"),
    ("profit_turn", lambda d: d["profit_turn"].fillna(False).astype(bool), "ni_latest"),
    ("gross_margin_40", lambda d: d["gross_margin"] >= 0.40, "gross_margin"),
    ("market_cap_under_10b", lambda d: d["market_cap"] < 10e9, "market_cap"),
    ("market_cap_under_2b", lambda d: d["market_cap"] < 2e9, "market_cap"),
    ("not_in_sp500", lambda d: ~d["in_sp500"].fillna(False).astype(bool), None),
]


def _eligible_mask(years: pd.DataFrame) -> pd.Series:
    reasons = years.apply(_reason, axis=1)
    return reasons.isna()


def _record(rec) -> dict:
    d = rec._asdict() if hasattr(rec, "_asdict") else dict(rec)
    # itertuples Index named fields
    if hasattr(rec, "_asdict"):
        d = rec._asdict()
    keep = [
        "ticker", "name", "exchange", "year", "start", "end", "ret", "ret_close",
        "traded_start", "prior_ret", "adv", "market_cap", "in_sp500",
        "dist_high", "ma_stack", "days_since_high", "vol_ratio", "vol_63",
        "run_date", "run_off", "run_dist_high", "run_ma_stack", "run_days_since_high",
        "run_vol_ratio", "run_vol_63", "pop_share", "pop_already",
        "rev_yoy", "rev_accel", "gross_margin", "op_margin", "ni_latest",
        "profit_turn", "eps_yoy", "debt_to_assets", "sic", "country", "fy_end",
    ]
    return {k: d.get(k) for k in keep if k in d or True}


def main():
    if not YEAR_PATH.exists():
        files = sorted(PX_DIR.glob("batch_*.parquet"))
        if not files:
            raise SystemExit("no price batches; run gainers_prices first")
        print(f"[gainers] scoring {len(files)} batches", flush=True)
        years = score_batches(files)
        years.to_parquet(YEAR_PATH, index=False)
    else:
        years = pd.read_parquet(YEAR_PATH)
    print(f"[gainers] year rows {len(years)}", flush=True)
    facts = download_facts()
    print(f"[gainers] fact rows {len(facts)}", flush=True)
    universe = pd.read_csv(UNIVERSE_CSV)
    mem = load_membership()
    years = _attach(years, facts, universe, mem)
    years = _scale_shares(years)
    years.to_parquet(DATA / "gainers_years_full.parquet", index=False)

    eligible = years[_eligible_mask(years)].copy()
    print(f"[gainers] eligible name-years {len(eligible)}", flush=True)
    picks = _pick(years)
    # Base rates on the eligible set, by year and pooled.
    def _obs(frame, col):
        if col is None or col not in frame.columns:
            return None
        return frame[col].notna()

    base = {}
    for key, fn, col in TRAITS:
        yearly = {}
        for year, g in eligible.groupby("year"):
            yearly[str(int(year))] = _rate(g, fn(g), _obs(g, col))
        base[key] = {"pooled": _rate(eligible, fn(eligible), _obs(eligible, col)), "by_year": yearly}

    winners = []
    raws = []
    skipped = []
    for year, blob in sorted(picks.items()):
        for rec in blob["sane"]:
            row = _record(rec)
            row["list"] = "sane"
            winners.append(row)
        for rec in blob["raw"]:
            row = _record(rec)
            row["list"] = "unfiltered"
            raws.append(row)
        for rec, why in blob["skipped"]:
            row = _record(rec)
            row["why"] = why
            skipped.append(row)

    # Winner hit rates on the same trait definitions.
    win_df = pd.DataFrame(winners)
    winner_rates = {}
    if len(win_df):
        for key, fn, col in TRAITS:
            winner_rates[key] = _rate(win_df, fn(win_df), _obs(win_df, col))

    coverage = {
        "eligible_name_years": int(len(eligible)),
        "with_revenue": int(eligible["rev_yoy"].notna().sum()) if "rev_yoy" in eligible else 0,
        "with_market_cap": int(eligible["market_cap"].notna().sum()) if "market_cap" in eligible else 0,
        "with_margin": int(eligible["op_margin"].notna().sum()) if "op_margin" in eligible else 0,
        "names_with_any_price": int(years["ticker"].nunique()),
    }
    payload = {
        "filters": {
            "min_price": MIN_PRICE,
            "min_dollar_vol": MIN_DOLLAR_VOL,
            "min_market_cap": MIN_MARKET_CAP,
            "pop_share": POP_SHARE,
            "universe": "NYSE, Nasdaq, NYSE American common stocks on the Nasdaq-trader list, plus former S&P names. ETFs, preferreds, warrants, units and rights are out. US incorporation when a filing says so.",
        },
        "coverage": coverage,
        "winners": winners,
        "unfiltered": raws,
        "skipped_above_winners": skipped,
        "base_rates": base,
        "winner_rates": winner_rates,
        "eligible_by_year": {str(int(y)): int(n) for y, n in eligible.groupby("year").size().items()},
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "gainers_summary.json").write_text(json.dumps(_clean(payload), indent=2))
    print(f"[gainers] winners {len(winners)} wrote gainers_summary.json", flush=True)
    for row in winners:
        print(f"  {row['year']} {row['ticker']:8} {row['ret']*100:7.0f}%  {row.get('name','')[:40]}", flush=True)


if __name__ == "__main__":
    main()
