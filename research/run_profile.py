"""Run the pre-registered small-cap profile books.

profile_preregister.py was committed before this file produced a return.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.gainers_facts import download_facts
from research.gainers_prices import PX_DIR, traded_price
from research.gainers_universe import REVENUE_TAGS, is_spac_name
from research.profile_book import AFTERTAX, PRETAX, run_book
from research.profile_preregister import (
    ADV_TIGHT,
    COST_SPY,
    FAMILY,
    FAMILY_ALPHA,
    IS_END,
    IS_START,
    MAX_DIST_HIGH,
    MAX_PROFILE_CAP,
    MIN_DOLLAR_VOL,
    MIN_MARKET_CAP,
    MIN_NAMES_OOS,
    MIN_PRICE,
    MIN_REV_YOY,
    MIN_VOL,
    N_HOLD,
    OOS_A_END,
    OOS_B_START,
    OOS_END,
    OOS_START,
    PHARMA_SIC,
    RANDOM_SEED,
    REVERSE_LOOKBACK,
    SLEEVE,
    SPAC_SIC,
    variant,
    slippage,
)
from research.satellite_data import DATA

# The reverse-split lookback lives with the descriptive screen. Importing the
# number from the preregister keeps the two files from drifting.
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research_output"
EARLY = DATA / "gainers_px_early"
SIG_PATH = DATA / "profile_signals.parquet"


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


def _hash() -> str:
    h = hashlib.sha256()
    h.update((ROOT / "research" / "profile_preregister.py").read_bytes())
    return h.hexdigest()


def signal_dates(calendar: pd.DatetimeIndex, quarterly: bool) -> list[pd.Timestamp]:
    """Last session of each December, or of each quarter."""
    months = (3, 6, 9, 12) if quarterly else (12,)
    s = pd.Series(np.arange(len(calendar)), index=calendar)
    last = s.groupby([calendar.year, calendar.month]).max()
    out = []
    for (year, month), idx in last.items():
        if month not in months:
            continue
        if idx + 1 >= len(calendar):
            continue
        out.append(pd.Timestamp(calendar[int(idx)]))
    return out


def _spac_band(traded: np.ndarray, i: int) -> bool:
    lo = i - REVERSE_LOOKBACK + 1
    if lo < 0:
        return False
    w = traded[lo:i + 1]
    if np.isfinite(w).sum() < 40:
        return False
    med = float(np.nanmedian(w))
    rets = np.diff(w) / w[:-1]
    return bool(9.2 <= med <= 10.8 and np.nanstd(rets) < 0.02)


def _features(g: pd.DataFrame, when: list[pd.Timestamp]) -> list[dict]:
    g = g.sort_values("date").drop_duplicates("date", keep="last")
    dates = pd.DatetimeIndex(g["date"])
    close = g["close"].to_numpy(float)
    high = g["high"].to_numpy(float)
    high = np.where(np.isfinite(high) & (high > 0), high, close)
    adj = g["adj"].to_numpy(float)
    adj = np.where(np.isfinite(adj) & (adj > 0), adj, close)
    volume = g["volume"].to_numpy(float)
    split = g["split"].fillna(0.0).to_numpy(float) if "split" in g else np.zeros(len(g))
    open_ = g["open"].to_numpy(float)
    traded = traded_price(pd.Series(close), pd.Series(split)).to_numpy(float)
    sma50 = pd.Series(close).rolling(50, min_periods=50).mean().to_numpy()
    lr = pd.Series(np.log(np.where(adj > 0, adj, np.nan))).diff()
    vol63 = (lr.rolling(63, min_periods=63).std() * np.sqrt(252)).to_numpy()
    hi = pd.Series(high).rolling(252, min_periods=200).max().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = close / hi
    adv = pd.Series(close * volume).rolling(20, min_periods=20).mean().to_numpy()
    # Dividend-adjusted open, so a fill and a mark live on the same scale.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(close > 0, adj / close, np.nan)
    adj_open = open_ * scale
    ticker = str(g["ticker"].iloc[0])
    rows = []
    for stamp in when:
        i = int(dates.searchsorted(stamp))
        if i >= len(dates) or dates[i] != stamp:
            # Use the session on or just before, if it is the same week.
            i = int(dates.searchsorted(stamp, side="right")) - 1
            if i < 0 or (stamp - dates[i]).days > 5:
                continue
        if not (np.isfinite(traded[i]) and traded[i] > 0 and np.isfinite(close[i])):
            continue
        look0 = max(0, i - REVERSE_LOOKBACK + 1)
        splits = split[look0:i + 1]
        reverse = bool(np.any((splits > 0) & (splits <= 0.2)))
        min_px = float(np.nanmin(traded[look0:i + 1]))
        rows.append({
            "ticker": ticker,
            "signal": stamp,
            "i_sig": i,
            "date": dates[i],
            "traded": float(traded[i]),
            "close": float(close[i]),
            "adv": float(adv[i]) if np.isfinite(adv[i]) else np.nan,
            "vol63": float(vol63[i]) if np.isfinite(vol63[i]) else np.nan,
            "dist": float(dist[i]) if np.isfinite(dist[i]) else np.nan,
            "above50": bool(np.isfinite(sma50[i]) and close[i] > sma50[i]),
            "reverse": reverse,
            "min_px": min_px,
            "spac_band": _spac_band(traded, i),
            "adj_open_next": np.nan,  # filled from the calendar later if needed
        })
        _ = adj_open
    return rows


def build_signals(when: list[pd.Timestamp]) -> pd.DataFrame:
    rows = []
    ids = sorted({p.name for p in list(PX_DIR.glob("batch_*.parquet")) + list(EARLY.glob("batch_*.parquet"))})
    # Pair by batch id so a name's early history and later history meet.
    keys = sorted({p.name for p in PX_DIR.glob("batch_*.parquet")} | {p.name for p in EARLY.glob("batch_*.parquet")})
    print(f"[profile] signal batches {len(keys)}", flush=True)
    for name in keys:
        parts = []
        for folder in (EARLY, PX_DIR):
            path = folder / name
            if path.exists() and path.stat().st_size > 1000:
                parts.append(pd.read_parquet(path))
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        for _t, g in df.groupby("ticker"):
            try:
                rows.extend(_features(g, when))
            except Exception as exc:
                print(f"[profile] {_t} {exc}", flush=True)
    out = pd.DataFrame(rows)
    if len(out):
        SIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(SIG_PATH, index=False)
    print(f"[profile] signal rows {len(out)}", flush=True)
    _ = ids
    return out


def _fact_index(facts: pd.DataFrame) -> dict:
    """Per CIK arrays, sorted by filing date, for a fast as-of read."""
    out = {}
    if facts is None or facts.empty:
        return out
    facts = facts.copy()
    facts["filed"] = pd.to_numeric(facts["filed"], errors="coerce")
    facts["ddate"] = pd.to_numeric(facts["ddate"], errors="coerce")
    facts["qtrs"] = pd.to_numeric(facts["qtrs"], errors="coerce")
    facts["value"] = pd.to_numeric(facts["value"], errors="coerce")
    facts = facts.dropna(subset=["filed", "cik"])
    for cik, g in facts.groupby("cik"):
        g = g.sort_values(["filed", "ddate"])
        best = None
        best_n = 0
        for tag in REVENUE_TAGS:
            sub = g[(g["tag"] == tag) & (g["qtrs"] == 4)]
            if len(sub) > best_n:
                best = sub
                best_n = len(sub)
        shares = g[(g["tag"] == "CommonStockSharesOutstanding") & (g["qtrs"] == 0)]
        if shares.empty:
            shares = g[(g["tag"] == "CommonStockSharesIssued") & (g["qtrs"] == 0)]
        meta = g.dropna(subset=["filed"])
        out[int(cik)] = {
            "rev_f": best["filed"].to_numpy(float) if best is not None and len(best) else np.array([]),
            "rev_d": best["ddate"].to_numpy(float) if best is not None and len(best) else np.array([]),
            "rev_v": best["value"].to_numpy(float) if best is not None and len(best) else np.array([]),
            "sh_f": shares["filed"].to_numpy(float) if len(shares) else np.array([]),
            "sh_d": shares["ddate"].to_numpy(float) if len(shares) else np.array([]),
            "sh_v": shares["value"].to_numpy(float) if len(shares) else np.array([]),
            "meta_f": meta["filed"].to_numpy(float),
            "sic": pd.to_numeric(meta["sic"], errors="coerce").to_numpy(float),
            "country": meta["countryinc"].astype(str).to_numpy(),
        }
    return out


def _asof(idx: dict, asof: int) -> dict:
    """Revenue growth, shares, SIC, country from filings strictly before asof."""
    out = {"rev": np.nan, "shares": np.nan, "sic": np.nan, "country": ""}
    if not idx:
        return out
    f = idx["rev_f"]
    if len(f):
        m = f < asof
        if int(m.sum()) >= 2:
            last = {}
            for d, v in zip(idx["rev_d"][m], idx["rev_v"][m]):
                if np.isfinite(d) and np.isfinite(v):
                    last[int(d)] = float(v)
            keys = sorted(last)
            if len(keys) >= 2 and last[keys[-2]] != 0:
                yoy = last[keys[-1]] / last[keys[-2]] - 1.0
                if abs(yoy) < 10:
                    out["rev"] = yoy
    sf = idx["sh_f"]
    if len(sf):
        # A quarterly cover fact of 0 is an empty count, not a newer count.
        # The same filing usually repeats the real count on an earlier period.
        # A share count of zero does not exist for the cap test.
        m = (sf < asof) & (idx["sh_v"] > 0) & np.isfinite(idx["sh_v"]) & np.isfinite(idx["sh_d"])
        if m.any():
            d = idx["sh_d"][m]
            v = idx["sh_v"][m]
            order = np.argsort(d, kind="mergesort")
            out["shares"] = float(v[order[-1]])
    mf = idx["meta_f"]
    if len(mf):
        m = mf < asof
        if m.any():
            j = int(np.where(m)[0][-1])  # meta is sorted by filed
            sic = idx["sic"][j]
            if np.isfinite(sic):
                out["sic"] = int(sic)
            ctry = idx["country"][j]
            if ctry and ctry not in ("nan", "None"):
                out["country"] = ctry
    return out


def _screen(row, info, scale: float) -> bool:
    """Tradable screen. Profile traits are applied separately."""
    if not (row.traded >= MIN_PRICE):
        return False
    shares = info["shares"]
    cap = shares * scale * row.traded if np.isfinite(shares) else np.nan
    vol_ok = np.isfinite(row.adv) and row.adv >= MIN_DOLLAR_VOL
    cap_ok = np.isfinite(cap) and cap >= MIN_MARKET_CAP
    if not (vol_ok or cap_ok):
        return False
    if row.reverse or (np.isfinite(row.min_px) and row.min_px < 1.0):
        return False
    if row.spac_band or is_spac_name(str(row.name)):
        return False
    sic = info["sic"]
    if np.isfinite(sic) and int(sic) in SPAC_SIC:
        return False
    if info["country"] and info["country"] != "US":
        return False
    return True


def _profile(row, info, scale: float, drop_pharma: bool, trend: bool) -> bool:
    shares = info["shares"]
    if not np.isfinite(shares):
        return False
    cap = shares * scale * row.traded
    if not (np.isfinite(cap) and 0 < cap < MAX_PROFILE_CAP):
        return False
    if not (np.isfinite(row.vol63) and row.vol63 >= MIN_VOL):
        return False
    if not (np.isfinite(row.dist) and row.dist <= MAX_DIST_HIGH):
        return False
    if not (np.isfinite(info["rev"]) and info["rev"] >= MIN_REV_YOY):
        return False
    if drop_pharma and np.isfinite(info["sic"]) and int(info["sic"]) in PHARMA_SIC:
        return False
    if trend and not row.above50:
        return False
    return True


def _cagr(wealth: float, start, end) -> float:
    days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    if wealth <= 0:
        return -1.0
    return float((wealth / SLEEVE) ** (365.25 / days) - 1.0)


def _dd(equity: pd.Series) -> float:
    curve = pd.concat([
        pd.Series({equity.index[0] - pd.Timedelta(seconds=1): float(SLEEVE)}),
        equity,
    ])
    return float((curve / curve.cummax() - 1.0).min())


def _monthly(equity: pd.Series) -> pd.Series:
    curve = pd.concat([
        pd.Series({equity.index[0] - pd.Timedelta(seconds=1): float(SLEEVE)}),
        equity.dropna(),
    ])
    return curve.resample("ME").last().dropna().pct_change().dropna()


def _tstat(diff: pd.Series) -> tuple[float, int]:
    diff = diff.dropna()
    n = int(len(diff))
    if n < 3:
        return float("nan"), n
    sd = float(diff.std(ddof=1))
    if not np.isfinite(sd) or sd == 0:
        return float("nan"), n
    return float(diff.mean() / (sd / np.sqrt(n))), n


def _years(equity: pd.Series) -> list[dict]:
    r = _monthly(equity)
    out = []
    for year, chunk in r.groupby(r.index.year):
        out.append({"year": int(year), "ret": float(np.prod(1.0 + chunk) - 1.0)})
    return out


def _trade_block(trades) -> dict:
    if not trades:
        return {"n": 0, "hit_100": None, "top5_names": None, "net": 0.0}
    by = {}
    rets = []
    for tr in trades:
        by[tr.ticker] = by.get(tr.ticker, 0.0) + tr.pnl
        rets.append(tr.ret)
    net = float(sum(by.values()))
    ranked = sorted(by.items(), key=lambda kv: kv[1], reverse=True)
    top = [p for _t, p in ranked[:5]]
    return {
        "n": len(trades),
        "hit_100": float(np.mean(np.array(rets) >= 1.0)),
        "top5_names": (float(sum(top)) / net) if net > 0 else None,
        "top5": [{"ticker": t, "pnl": float(p)} for t, p in ranked[:5]],
        "net": net,
        "win_rate": float(np.mean(np.array(rets) > 0)),
    }


def _summarize(res, spy) -> dict:
    eq = res["equity"]
    start, end = eq.index[0], eq.index[-1]
    both = pd.concat([
        _monthly(eq).rename("s"),
        _monthly(spy["equity"]).rename("b"),
    ], axis=1).dropna()
    diff = both["s"] - both["b"] if len(both) else pd.Series(dtype=float)
    t, n = _tstat(diff)
    years = _years(eq)
    worst = min((y["ret"] for y in years), default=None)
    return {
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "cagr": _cagr(res["mtm"], start, end),
        "spy_cagr": _cagr(spy["mtm"], spy["equity"].index[0], spy["equity"].index[-1]),
        "max_dd": _dd(eq),
        "spy_dd": _dd(spy["equity"]),
        "worst_year": worst,
        "years": years,
        "excess_t": t,
        "n_months": n,
        "avg_names": res["avg_names"],
        "trades": _trade_block(res["trades"]),
    }


def main():
    print("[profile] preregister", _hash()[:12], flush=True)
    # Calendar from the prices we have. SPY is loaded with the benchmarks.
    bench = pd.read_pickle("/tmp/profile_benchmarks.pkl")
    # yfinance multiindex
    if isinstance(bench.columns, pd.MultiIndex):
        spy_close = bench["Adj Close"]["SPY"].dropna()
        spy_raw_close = bench["Close"]["SPY"]
        spy_open_raw = bench["Open"]["SPY"]
        iwm_close = bench["Adj Close"]["IWM"].dropna()
        iwm_raw_close = bench["Close"]["IWM"]
        iwm_open_raw = bench["Open"]["IWM"]
        irx = bench["Close"]["^IRX"] if ("Close", "^IRX") in bench.columns else bench["Adj Close"]["^IRX"]
    else:
        raise SystemExit("benchmark frame is not a multiindex")
    calendar = pd.DatetimeIndex(spy_close.index).tz_localize(None).normalize()
    calendar = calendar.unique().sort_values()
    annual = signal_dates(calendar, False)
    quarterly = signal_dates(calendar, True)
    when = sorted(set(annual) | set(quarterly))
    print(f"[profile] signals annual {len(annual)} quarterly {len(quarterly)}", flush=True)
    attached_path = DATA / "profile_signals_attached.parquet"
    if attached_path.exists():
        signals = pd.read_parquet(attached_path)
        signals["signal"] = pd.to_datetime(signals["signal"])
        scale = 1.0
        print(f"[profile] attached cache {len(signals)}", flush=True)
    else:
        if SIG_PATH.exists():
            signals = pd.read_parquet(SIG_PATH)
            print(f"[profile] cached signals {len(signals)}", flush=True)
        else:
            signals = build_signals(when)
        if signals.empty:
            raise SystemExit("no signals")
        uni = pd.read_csv(DATA / "gainers_universe.csv")
        signals = signals.merge(uni[["ticker", "name", "cik"]], on="ticker", how="left")
        facts = download_facts()
        print(f"[profile] facts {len(facts)}", flush=True)
        index = _fact_index(facts)
        print(f"[profile] ciks {len(index)}", flush=True)
        sig2016 = signals[signals["signal"] == pd.Timestamp("2015-12-31")]
        if sig2016.empty:
            dec = signals[signals["signal"].dt.year.eq(2015) & signals["signal"].dt.month.eq(12)]
            sig2016 = dec[dec["signal"] == dec["signal"].max()] if len(dec) else dec
        caps = []
        for rec in sig2016.itertuples(index=False):
            if not (np.isfinite(rec.adv) and rec.adv >= 100_000_000 and pd.notna(rec.cik)):
                continue
            info = _asof(index.get(int(rec.cik), {}), int(pd.Timestamp(rec.date).strftime("%Y%m%d")))
            if np.isfinite(info["shares"]):
                caps.append(info["shares"] * rec.traded)
        scale = 1.0
        if caps and float(np.median(caps)) < 5e7:
            scale = 1000.0
        print(f"[profile] share scale {scale} liquid caps {len(caps)}", flush=True)
        rev, shares, sic, country = [], [], [], []
        for rec in signals.itertuples(index=False):
            asof = int(pd.Timestamp(rec.date).strftime("%Y%m%d"))
            info = _asof(index.get(int(rec.cik), {}) if pd.notna(rec.cik) else {}, asof)
            rev.append(info["rev"])
            shares.append(info["shares"] * scale if np.isfinite(info["shares"]) else np.nan)
            sic.append(info["sic"])
            country.append(info["country"])
        signals = signals.copy()
        signals["rev"] = rev
        signals["shares"] = shares
        signals["cap"] = signals["shares"] * signals["traded"]
        signals["sic"] = sic
        signals["country"] = country
        signals.to_parquet(attached_path, index=False)
        print("[profile] filings attached", flush=True)

    # Price panels for the simulator: adj open and adj close, aligned to SPY dates.
    # Built only for tickers that pass a loose screen at least once, plus benchmarks.
    keep = set(signals.loc[
        (signals["traded"] >= MIN_PRICE) & (
            (signals["adv"] >= MIN_DOLLAR_VOL) | (signals["cap"] >= MIN_MARKET_CAP)
        ),
        "ticker",
    ])
    print(f"[profile] names that clear price and size at least once: {len(keep)}", flush=True)
    opens, closes = _load_panels(keep, calendar)

    def orders_for(frame, drop_pharma, trend, quarterly, random=False):
        days = quarterly and quarterly_buy_days or annual_buy_days
        # frame rows are signals. Map signal stamp -> buy date via calendar.
        out = {}
        grouped = {pd.Timestamp(k): g for k, g in frame.groupby("signal")}
        rng = np.random.default_rng(RANDOM_SEED)
        for buy_i, sig in days:
            g = grouped.get(pd.Timestamp(sig))
            if g is None or g.empty:
                out[buy_i] = []
                continue
            passed = []
            for rec in g.itertuples(index=False):
                info = {
                    "shares": rec.shares, "rev": rec.rev, "sic": rec.sic,
                    "country": rec.country or "",
                }
                # _screen expects attributes. Build a tiny namespace.
                if not _screen(rec, info, 1.0):  # shares already scaled
                    continue
                if random:
                    if not (np.isfinite(rec.cap) and 0 < rec.cap < MAX_PROFILE_CAP):
                        continue
                    passed.append(rec)
                elif _profile(rec, info, 1.0, drop_pharma, trend):
                    passed.append(rec)
            # one share class
            best = {}
            for rec in passed:
                cik = int(rec.cik) if pd.notna(rec.cik) else rec.ticker
                prev = best.get(cik)
                if prev is None or (rec.adv or -1) > (prev.adv or -1):
                    best[cik] = rec
            rows = list(best.values())
            if random:
                rows = sorted(rows, key=lambda r: r.ticker)
                k = min(N_HOLD, len(rows))
                if k:
                    # Index the list. Generator.choice on the rows themselves
                    # unpacks the named tuples into arrays.
                    pick = rng.choice(len(rows), size=k, replace=False)
                    chosen = [rows[int(i)] for i in np.atleast_1d(pick)]
                else:
                    chosen = []
            else:
                rows.sort(key=lambda r: (-(r.rev if np.isfinite(r.rev) else -9), -(r.vol63 if np.isfinite(r.vol63) else -9), r.ticker))
                chosen = rows[:N_HOLD]
            out[buy_i] = [(r.ticker, slippage(r.adv)) for r in chosen]
        return out

    annual_buy_days = _buy_days(calendar, annual)
    quarterly_buy_days = _buy_days(calendar, quarterly)
    # The random generator must walk dates in order. orders_for does that
    # because _buy_days is chronological. Rebuild grouped lookup inside.

    def run_window(orders, i0, i1, policy):
        return run_book(calendar, opens, closes, orders, rf_on(calendar, irx), i0, i1, policy)

    def bounds(start, end):
        i0 = int(calendar.searchsorted(pd.Timestamp(start)))
        i1 = int(calendar.searchsorted(pd.Timestamp(end), side="right")) - 1
        return i0, min(i1, len(calendar) - 1)

    spy_px = _adj_pair(calendar, spy_open_raw, spy_raw_close, spy_close)
    iwm_px = _adj_pair(calendar, iwm_open_raw, iwm_raw_close, iwm_close)

    windows = {
        "IS": (IS_START, IS_END),
        "OOS": (OOS_START, OOS_END),
        "OOS_A": (OOS_START, OOS_A_END),
        "OOS_B": (OOS_B_START, OOS_END),
    }
    # Coverage of the OOS screen, before any portfolio number is a verdict.
    oos_i0, oos_i1 = bounds(OOS_START, OOS_END)
    oos_buys = [(b, s) for b, s in annual_buy_days if oos_i0 <= b <= oos_i1]
    coverage = _coverage(signals, annual_buy_days, oos_buys)
    print("[profile] coverage", coverage, flush=True)
    # A rate-limited fragment is not the listed universe. The preregister
    # only scores 2010-2015 when that window's prices actually exist.
    uni_n = int(pd.read_csv(DATA / "gainers_universe.csv").shape[0])
    coverage["universe"] = uni_n
    oos_ok = (
        coverage["early_tickers"] >= 0.5 * uni_n
        and coverage["median_oos_with_revenue"] >= MIN_NAMES_OOS
    )

    results = {"family": {}, "random": {}, "benchmarks": {}}
    crit = float(norm.ppf(1.0 - (FAMILY_ALPHA / len(FAMILY)) / 2.0))

    def bench_orders(px_name, i0):
        return {i0: [(px_name, COST_SPY)]}

    for wname, (a, b) in windows.items():
        i0, i1 = bounds(a, b)
        spy_res_pre = run_book(calendar, {"SPY": spy_px[0]}, {"SPY": spy_px[1]}, bench_orders("SPY", i0), rf_on(calendar, irx), i0, i1, PRETAX)
        spy_res_post = run_book(calendar, {"SPY": spy_px[0]}, {"SPY": spy_px[1]}, bench_orders("SPY", i0), rf_on(calendar, irx), i0, i1, AFTERTAX)
        iwm_res_pre = run_book(calendar, {"IWM": iwm_px[0]}, {"IWM": iwm_px[1]}, bench_orders("IWM", i0), rf_on(calendar, irx), i0, i1, PRETAX)
        iwm_res_post = run_book(calendar, {"IWM": iwm_px[0]}, {"IWM": iwm_px[1]}, bench_orders("IWM", i0), rf_on(calendar, irx), i0, i1, AFTERTAX)
        results["benchmarks"][wname] = {
            "spy": _summarize(spy_res_pre, spy_res_pre),
            "spy_aftertax": float(spy_res_post["liq"]),
            "iwm_cagr": _cagr(iwm_res_pre["mtm"], iwm_res_pre["equity"].index[0], iwm_res_pre["equity"].index[-1]),
            "iwm_dd": _dd(iwm_res_pre["equity"]),
            "iwm_aftertax": float(iwm_res_post["liq"]),
            "iwm_worst": _summarize(iwm_res_pre, spy_res_pre)["worst_year"],
        }
        # spy summarize vs itself has t nan. Store spy cagr from its own mtm.
        results["benchmarks"][wname]["spy_cagr"] = _cagr(spy_res_pre["mtm"], spy_res_pre["equity"].index[0], spy_res_pre["equity"].index[-1])
        results["benchmarks"][wname]["spy_dd"] = _dd(spy_res_pre["equity"])
        results["benchmarks"][wname]["spy_worst"] = _summarize(spy_res_pre, spy_res_pre)["worst_year"]

    for name in FAMILY:
        spec = variant(name)
        print(f"[profile] {name}", flush=True)
        orders = orders_for(signals, spec["drop_pharma"], spec["trend"], spec["quarterly"], False)
        results["family"][name] = {}
        for wname, (a, b) in windows.items():
            if wname.startswith("OOS") and not oos_ok:
                results["family"][name][wname] = {"skipped": "oos window too thin or prices missing"}
                continue
            i0, i1 = bounds(a, b)
            pre = run_book(calendar, opens, closes, orders, rf_on(calendar, irx), i0, i1, PRETAX)
            post = run_book(calendar, opens, closes, orders, rf_on(calendar, irx), i0, i1, AFTERTAX)
            spy_pre = run_book(calendar, {"SPY": spy_px[0]}, {"SPY": spy_px[1]}, bench_orders("SPY", i0), rf_on(calendar, irx), i0, i1, PRETAX)
            iwm_pre = run_book(calendar, {"IWM": iwm_px[0]}, {"IWM": iwm_px[1]}, bench_orders("IWM", i0), rf_on(calendar, irx), i0, i1, PRETAX)
            block = _summarize(pre, spy_pre)
            held = [len(orders[i]) for i in orders if i0 <= i <= i1]
            block["n_rebalances"] = len(held)
            block["median_names"] = float(np.median(held)) if held else 0.0
            block["min_names"] = int(min(held)) if held else 0
            block["picks"] = {
                str(calendar[i].date()): [t for t, _c in orders[i]]
                for i in sorted(orders) if i0 <= i <= i1
            }
            block["iwm_cagr"] = _cagr(iwm_pre["mtm"], iwm_pre["equity"].index[0], iwm_pre["equity"].index[-1])
            block["aftertax"] = float(post["liq"])
            block["spy_aftertax"] = float(run_book(
                calendar, {"SPY": spy_px[0]}, {"SPY": spy_px[1]}, bench_orders("SPY", i0),
                rf_on(calendar, irx), i0, i1, AFTERTAX,
            )["liq"])
            results["family"][name][wname] = block
            print(f"  {wname} cagr {block['cagr']:.3f} spy {block['spy_cagr']:.3f} t {block['excess_t']}", flush=True)

    for label, quarterly in (("ANN_RANDOM", False), ("QTR_RANDOM", True)):
        orders = orders_for(signals, False, False, quarterly, True)
        results["random"][label] = {}
        for wname, (a, b) in windows.items():
            if wname.startswith("OOS") and not oos_ok:
                results["random"][label][wname] = {"skipped": "oos window too thin or prices missing"}
                continue
            i0, i1 = bounds(a, b)
            pre = run_book(calendar, opens, closes, orders, rf_on(calendar, irx), i0, i1, PRETAX)
            spy_pre = run_book(calendar, {"SPY": spy_px[0]}, {"SPY": spy_px[1]}, bench_orders("SPY", i0), rf_on(calendar, irx), i0, i1, PRETAX)
            block = _summarize(pre, spy_pre)
            held = [len(orders[i]) for i in orders if i0 <= i <= i1]
            block["n_rebalances"] = len(held)
            block["median_names"] = float(np.median(held)) if held else 0.0
            block["min_names"] = int(min(held)) if held else 0
            block["picks"] = {
                str(calendar[i].date()): [t for t, _c in orders[i]]
                for i in sorted(orders) if i0 <= i <= i1
            }
            results["random"][label][wname] = block
            print(f"  {label} {wname} cagr {block['cagr']:.3f}", flush=True)

    payload = {
        "preregister_sha256": _hash(),
        "critical_t": crit,
        "oos_testable": oos_ok,
        "untestable": "2005-2009 has no point-in-time XBRL revenue filing. It was not run.",
        "survivor_gate": "The tape is the December 2026 listing list plus former S&P names. Dead small caps that were never in the S&P are missing. No variant is confirmed.",
        "coverage": coverage,
        "results": results,
        "share_scale": scale,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "profile_metrics.json").write_text(json.dumps(_clean(payload), indent=2))
    print("[profile] wrote profile_metrics.json", flush=True)


def _buy_days(calendar, signals_stamps):
    out = []
    for stamp in signals_stamps:
        i = int(calendar.searchsorted(pd.Timestamp(stamp)))
        if i < len(calendar) and calendar[i] == pd.Timestamp(stamp) and i + 1 < len(calendar):
            out.append((i + 1, pd.Timestamp(stamp)))
    return out


def rf_on(calendar, irx: pd.Series) -> np.ndarray:
    s = irx.copy()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")].reindex(calendar).ffill(limit=10)
    vals = s.to_numpy(float)
    hi = np.nanpercentile(vals[np.isfinite(vals)], 95) if np.isfinite(vals).any() else 0
    annual = vals / 100.0 if hi > 0.5 else vals
    annual = np.clip(np.nan_to_num(annual, nan=0.0), 0.0, 0.20)
    return annual / 252.0


def _adj_pair(calendar, open_s, raw_close, adj_close):
    """Dividend-adjusted open and close on the SPY calendar."""
    def norm(s):
        s = s.copy()
        s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
        return s[~s.index.duplicated(keep="last")]
    o, c, a = norm(open_s), norm(raw_close), norm(adj_close)
    scale = (a / c).replace([np.inf, -np.inf], np.nan)
    adj_o = (o * scale).reindex(calendar)
    adj_c = a.reindex(calendar)
    return adj_o.to_numpy(float), adj_c.to_numpy(float)


def _load_panels(tickers: set[str], calendar: pd.DatetimeIndex):
    """Adj open and adj close aligned to the SPY calendar."""
    opens = {t: np.full(len(calendar), np.nan) for t in tickers}
    closes = {t: np.full(len(calendar), np.nan) for t in tickers}
    loc = {pd.Timestamp(d): i for i, d in enumerate(calendar)}
    keys = sorted({p.name for p in PX_DIR.glob("batch_*.parquet")} | {p.name for p in EARLY.glob("batch_*.parquet")})
    for name in keys:
        parts = []
        for folder in (EARLY, PX_DIR):
            path = folder / name
            if path.exists() and path.stat().st_size > 1000:
                parts.append(pd.read_parquet(path, columns=["date", "ticker", "open", "close", "adj"]))
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        df = df[df["ticker"].isin(tickers)]
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        for t, g in df.groupby("ticker"):
            g = g.drop_duplicates("date", keep="last")
            scale = np.where(g["close"].to_numpy(float) > 0, g["adj"].to_numpy(float) / g["close"].to_numpy(float), np.nan)
            ao = g["open"].to_numpy(float) * scale
            ac = g["adj"].to_numpy(float)
            for dt, o, c in zip(g["date"], ao, ac):
                i = loc.get(pd.Timestamp(dt))
                if i is None:
                    continue
                opens[t][i] = o
                closes[t][i] = c
    return opens, closes


def _coverage(signals, annual_buy_days, oos_buys) -> dict:
    # How many OOS signal dates have a revenue figure among names that already
    # clear the price and the size test. The median is the thin-window test.
    rev_counts = []
    price_names = set()
    for _b, sig in oos_buys:
        g = signals[signals["signal"] == pd.Timestamp(sig)]
        if g.empty:
            rev_counts.append(0)
            continue
        price_names |= set(g["ticker"])
        ok = g[(g["traded"] >= MIN_PRICE) & ((g["adv"] >= MIN_DOLLAR_VOL) | (g["cap"] >= MIN_MARKET_CAP))]
        rev_counts.append(int(ok["rev"].notna().sum()) if "rev" in ok else 0)
    early_tickers = set()
    if EARLY.exists():
        for path in EARLY.glob("batch_*.parquet"):
            if path.stat().st_size < 1000:
                continue
            early_tickers |= set(pd.read_parquet(path, columns=["ticker"])["ticker"].unique())
    return {
        "oos_rebalances": len(oos_buys),
        "oos_price_names": len(price_names),
        "median_oos_with_revenue": float(np.median(rev_counts)) if rev_counts else 0.0,
        "early_tickers": len(early_tickers),
        "signal_rows": int(len(signals)),
    }


if __name__ == "__main__":
    main()
