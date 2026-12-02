"""One row per ticker per year. Everything in the row is known at that close.

The return is the dividend-adjusted close. The $5 test uses the traded
price. A split does not create a return, and it does not hide a penny stock.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from research.gainers_prices import traded_price
from research.gainers_universe import REVERSE_LOOKBACK, REVERSE_SPLIT_MAX, YEAR_END_CAP, YEARS


def _idx_on_or_after(dates: np.ndarray, stamp: np.datetime64) -> int:
    return int(np.searchsorted(dates, stamp, side="left"))


def _window_end(dates: np.ndarray, year: int) -> int:
    cap = np.datetime64(f"{year}-12-31")
    if year == 2026:
        cap = np.datetime64(YEAR_END_CAP)
    return int(np.searchsorted(dates, cap, side="right")) - 1


def _realized_vol(adj: np.ndarray, i: int, n: int = 63) -> float:
    if i < n:
        return np.nan
    w = adj[i - n:i + 1]
    if np.any(~np.isfinite(w)) or np.any(w <= 0):
        return np.nan
    lr = np.diff(np.log(w))
    if len(lr) < n // 2:
        return np.nan
    return float(np.std(lr, ddof=1) * np.sqrt(252))


def _state(close, high, volume, i: int) -> dict:
    """Technicals using the close of session i and nothing after it."""
    out = {
        "dist_high": np.nan, "ma_stack": False, "days_since_high": np.nan,
        "vol_ratio": np.nan, "vol_63": np.nan,
    }
    if i < 200 or not np.isfinite(close[i]) or close[i] <= 0:
        return out
    hi = high[i - 251:i + 1]
    if np.isfinite(hi).sum() < 200:
        return out
    peak = np.nanmax(hi)
    out["dist_high"] = float(close[i] / peak) if peak > 0 else np.nan
    # sessions since the high of this window
    at = np.where(np.nan_to_num(hi, nan=-np.inf) == peak)[0]
    out["days_since_high"] = float(len(hi) - 1 - int(at[-1])) if len(at) else np.nan
    sma50 = np.nanmean(close[i - 49:i + 1])
    sma200 = np.nanmean(close[i - 199:i + 1])
    out["ma_stack"] = bool(np.isfinite(sma50) and np.isfinite(sma200) and close[i] > sma50 > sma200)
    v20 = np.nanmean(volume[i - 19:i + 1])
    v60 = np.nanmean(volume[i - 59:i + 1])
    if np.isfinite(v20) and np.isfinite(v60) and v60 > 0:
        out["vol_ratio"] = float(v20 / v60)
    return out


def score_ticker(g: pd.DataFrame) -> list[dict]:
    g = g.sort_values("date")
    if g["date"].duplicated().any():
        g = g.drop_duplicates("date", keep="last")
    dates = g["date"].to_numpy(dtype="datetime64[ns]")
    close = g["close"].to_numpy(dtype=float)
    adj = g["adj"].to_numpy(dtype=float)
    adj = np.where(np.isfinite(adj) & (adj > 0), adj, close)
    high = g["high"].to_numpy(dtype=float)
    high = np.where(np.isfinite(high) & (high > 0), high, close)
    volume = g["volume"].to_numpy(dtype=float)
    split = g["split"].fillna(0.0).to_numpy(dtype=float) if "split" in g.columns else np.zeros(len(g))
    traded = traded_price(pd.Series(close), pd.Series(split)).to_numpy(dtype=float)
    dvol = close * volume
    ticker = str(g["ticker"].iloc[0])
    rows = []
    for year in YEARS:
        start_cut = np.datetime64(f"{year}-01-01")
        late = np.datetime64(f"{year}-01-15")
        i0 = _idx_on_or_after(dates, start_cut)
        if i0 >= len(dates) or dates[i0] > late:
            continue
        i1 = _window_end(dates, year)
        if i1 <= i0:
            continue
        if not (adj[i0] > 0 and adj[i1] > 0 and close[i0] > 0 and close[i1] > 0):
            continue
        # prior-year return, from the first session of the prior year
        prev_cut = np.datetime64(f"{year - 1}-01-01")
        prev_late = np.datetime64(f"{year - 1}-01-15")
        ip = _idx_on_or_after(dates, prev_cut)
        prior = np.nan
        if ip < i0 and dates[ip] <= prev_late and adj[ip] > 0:
            prior = float(adj[i0] / adj[ip] - 1.0)
        # 20 sessions ending the session before the year, else the first 20 of the year
        adv_i = i0 - 1 if i0 >= 20 else i0
        adv_slice = dvol[max(0, adv_i - 19):adv_i + 1]
        adv = float(np.nanmean(adv_slice)) if len(adv_slice) else np.nan
        look = traded[max(0, i0 - REVERSE_LOOKBACK):i0]
        splits_look = split[max(0, i0 - REVERSE_LOOKBACK):i0]
        reverse = bool(np.any((splits_look > 0) & (splits_look <= REVERSE_SPLIT_MAX)))
        min_px = float(np.nanmin(look)) if len(look) else np.nan
        # SPAC trust: pinned near $10 and quiet
        spac_band = False
        if len(look) >= 40 and np.isfinite(look).all():
            med = float(np.median(look))
            rets = np.diff(look) / look[:-1]
            spac_band = bool(9.2 <= med <= 10.8 and np.nanstd(rets) < 0.02)
        st = _state(close, high, volume, i0)
        st["vol_63"] = _realized_vol(adj, i0)
        # the run: last low between the open of the year and the year's high
        path = adj[i0:i1 + 1]
        peak_off = int(np.nanargmax(path))
        trough_off = int(np.nanargmin(path[:peak_off + 1][::-1]))
        trough_off = peak_off - trough_off
        it = i0 + trough_off
        run = _state(close, high, volume, it)
        run["vol_63"] = _realized_vol(adj, it)
        # one session's share of the year's log gain
        total = np.log(adj[i1] / adj[i0])
        pop_share = np.nan
        already = np.nan
        if len(path) > 2 and np.isfinite(total) and total > 0:
            lr = np.diff(np.log(path))
            k = int(np.nanargmax(lr))
            pop_share = float(lr[k] / total) if np.isfinite(lr[k]) else np.nan
            already = float(path[k] / path[0] - 1.0)
        rows.append({
            "ticker": ticker,
            "year": year,
            "start": pd.Timestamp(dates[i0]),
            "end": pd.Timestamp(dates[i1]),
            "days": int(i1 - i0),
            "traded_start": float(traded[i0]),
            "ret": float(adj[i1] / adj[i0] - 1.0),
            "ret_close": float(close[i1] / close[i0] - 1.0),
            "prior_ret": prior,
            "adv": adv,
            "min_px_60": min_px,
            "reverse_recent": reverse,
            "spac_band": spac_band,
            "pop_share": pop_share,
            "pop_already": already,
            "dist_high": st["dist_high"],
            "ma_stack": st["ma_stack"],
            "days_since_high": st["days_since_high"],
            "vol_ratio": st["vol_ratio"],
            "vol_63": st["vol_63"],
            "run_date": pd.Timestamp(dates[it]),
            "run_off": int(trough_off),
            "run_dist_high": run["dist_high"],
            "run_ma_stack": run["ma_stack"],
            "run_days_since_high": run["days_since_high"],
            "run_vol_ratio": run["vol_ratio"],
            "run_vol_63": run["vol_63"],
        })
    return rows


def score_batches(files: list[Path]) -> pd.DataFrame:
    rows = []
    for f in files:
        if f.stat().st_size < 1000:
            continue
        df = pd.read_parquet(f)
        if df.empty:
            continue
        for ticker, g in df.groupby("ticker"):
            try:
                rows.extend(score_ticker(g))
            except Exception as exc:
                print(f"[gainers] score {ticker} {exc}", flush=True)
        print(f"[gainers] scored {f.name} rows {len(rows)}", flush=True)
    return pd.DataFrame(rows)
