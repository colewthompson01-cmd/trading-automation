"""Download and cache the prices this study is allowed to use.

Adjusted closes are for signals only. Fills use split-adjusted raw opens.
Dividends are cash on the ex-date. Nothing in here reads a result file.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from research.preregister import (
    GEM_DEFENSE,
    GTAA_ASSETS,
    SECTORS,
    TSMOM_ASSETS,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE = DATA_DIR / "research_market.parquet"
DIV_CACHE = DATA_DIR / "research_div.parquet"
START = "1999-01-01"

PRICE_TICKERS = [
    "SPY", "QQQ", "EFA", "IEF", "AGG", "GLD", "DBC", "VNQ", "TQQQ",
    "PBP", "XYLD", *SECTORS,
]
# ^IRX yield, volatility, and the published Cboe strategy indexes.
INDEX_TICKERS = ["^IRX", "^VIX", "^VIX3M", "^PUT", "^BXM"]


@dataclass
class Market:
    dates: pd.DatetimeIndex
    open_raw: pd.DataFrame
    close_raw: pd.DataFrame
    high_raw: pd.DataFrame
    low_raw: pd.DataFrame
    close_adj: pd.DataFrame
    div: pd.DataFrame
    rf_daily: pd.Series
    rf_annual: pd.Series
    vix: pd.Series
    vix3m: pd.Series
    put_index: pd.Series
    bxm_index: pd.Series

    def price_tickers(self) -> list[str]:
        return list(self.open_raw.columns)


def _flatten(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = [c[0] for c in raw.columns]
    cols = {c.lower(): c for c in raw.columns}
    out = pd.DataFrame(index=pd.to_datetime(raw.index))
    for key in ("open", "high", "low", "close", "adj close"):
        if key in cols:
            out[key.replace(" ", "_")] = pd.to_numeric(raw[cols[key]], errors="coerce")
    out.index = out.index.tz_localize(None).normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out["ticker"] = ticker
    return out


def _download_one(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        ticker, start=START, auto_adjust=False, progress=False, threads=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    return _flatten(raw, ticker)


def load_prices(refresh: bool = False) -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    have = pd.read_parquet(CACHE) if CACHE.exists() and not refresh else pd.DataFrame()
    got = set(have["ticker"]) if not have.empty and "ticker" in have.columns else set()
    needed = [t for t in PRICE_TICKERS + INDEX_TICKERS if t not in got]
    if not needed and not have.empty:
        return have
    frames = [have] if not have.empty else []
    for t in needed:
        try:
            frame = _download_one(t)
        except Exception as exc:
            print(f"[data] {t} failed: {exc}", flush=True)
            frame = pd.DataFrame()
        if frame.empty:
            print(f"[data] {t} empty", flush=True)
        else:
            frames.append(frame)
            print(f"[data] {t} {frame.index.min().date()} → {frame.index.max().date()} n={len(frame)}", flush=True)
        time.sleep(0.25)
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        raise RuntimeError("no prices downloaded")
    all_px = pd.concat(frames, ignore_index=False)
    # concat of a cached frame (indexed) and new frames: normalize to a column.
    if "ticker" not in all_px.columns:
        raise RuntimeError("price cache is missing the ticker column")
    all_px.to_parquet(CACHE)
    return all_px


def load_cboe(symbol: str) -> pd.Series:
    """Official Cboe daily index. PUT is monthly before 2007; those points are dropped."""
    import urllib.request

    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"cboe_{symbol}.csv"
    if not path.exists():
        url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
        urllib.request.urlretrieve(url, path)
    frame = pd.read_csv(path)
    frame.columns = [c.strip().upper() for c in frame.columns]
    date_col = "DATE" if "DATE" in frame.columns else frame.columns[0]
    value_col = symbol if symbol in frame.columns else frame.columns[1]
    out = pd.Series(pd.to_numeric(frame[value_col], errors="coerce").to_numpy(), index=pd.to_datetime(frame[date_col]))
    out = out[out > 0].sort_index()
    out = out[~out.index.duplicated(keep="last")]
    gap = out.index.to_series().diff().dt.days
    # A gap above 5 days is not a daily return. Keep the later, daily regime.
    if gap.gt(5).any():
        last_bad = gap[gap.gt(5)].index[-1]
        out = out.loc[last_bad:]
        # The first kept point is the end of the gap. Drop it so the first
        # return in the series is a real daily move.
        out = out.iloc[1:]
    return out


def load_dividends(refresh: bool = False) -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    have = pd.read_parquet(DIV_CACHE) if DIV_CACHE.exists() and not refresh else pd.DataFrame(columns=["date", "ticker", "div"])
    got = set(have["ticker"]) if not have.empty else set()
    needed = [t for t in PRICE_TICKERS if t not in got]
    if not needed:
        return have
    import yfinance as yf

    rows = []
    for t in needed:
        try:
            div = yf.Ticker(t).dividends
        except Exception as exc:
            print(f"[div] {t} failed: {exc}", flush=True)
            continue
        if div is None or len(div) == 0:
            continue
        idx = pd.to_datetime(div.index)
        if idx.tz is not None:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        idx = idx.normalize()
        for dt, val in zip(idx, div.to_numpy()):
            if pd.notna(val) and float(val) != 0.0:
                rows.append({"date": dt, "ticker": t, "div": float(val)})
        time.sleep(0.15)
    fresh = pd.DataFrame(rows, columns=["date", "ticker", "div"])
    if not fresh.empty:
        fresh["date"] = pd.to_datetime(fresh["date"])
    out = pd.concat([have, fresh], ignore_index=True) if not have.empty else fresh
    if not out.empty:
        out = out.drop_duplicates(["date", "ticker"], keep="last")
    out.to_parquet(DIV_CACHE, index=False)
    return out


def _series_from(prices: pd.DataFrame, ticker: str, col: str) -> pd.Series:
    sub = prices[prices["ticker"] == ticker]
    if sub.empty or col not in sub.columns:
        return pd.Series(dtype=float)
    return sub[col].astype(float).sort_index()


def build_market(refresh: bool = False) -> Market:
    prices = load_prices(refresh=refresh)
    div_long = load_dividends(refresh=refresh)

    spy = _series_from(prices, "SPY", "close").dropna()
    if spy.empty:
        raise RuntimeError("SPY download failed")
    dates = pd.DatetimeIndex(spy.index).sort_values()
    dates = dates[(dates >= START)]

    def panel(col: str, tickers: list[str]) -> pd.DataFrame:
        data = {}
        for t in tickers:
            s = _series_from(prices, t, col).reindex(dates)
            data[t] = s
        return pd.DataFrame(data, index=dates)

    tickers = [t for t in PRICE_TICKERS if t in set(prices["ticker"])]
    open_raw = panel("open", tickers)
    high_raw = panel("high", tickers)
    low_raw = panel("low", tickers)
    close_raw = panel("close", tickers)
    adj = panel("adj_close", tickers)
    # If adj close is missing, fall back to raw close (indexes sometimes).
    close_adj = adj.where(adj.notna(), close_raw)

    div = pd.DataFrame(0.0, index=dates, columns=tickers)
    if not div_long.empty:
        for t, g in div_long.groupby("ticker"):
            if t not in div.columns:
                continue
            s = g.groupby("date")["div"].sum()
            s.index = pd.to_datetime(s.index)
            # Map an ex-date that is not a session onto the next session.
            aligned = s.reindex(dates)
            missing = s.index.difference(dates)
            for dt in missing:
                later = dates[dates >= dt]
                if len(later):
                    aligned.loc[later[0]] = aligned.loc[later[0]] + float(s.loc[dt]) if pd.notna(aligned.loc[later[0]]) else float(s.loc[dt])
            div[t] = aligned.fillna(0.0)
    div = div.fillna(0.0)

    irx = _series_from(prices, "^IRX", "close").reindex(dates).ffill(limit=10)
    # Yahoo quotes the 13-week yield in percent (5.0 means 5%). Guard both scales.
    med = float(irx.dropna().median()) if irx.notna().any() else 0.0
    rf_annual = irx / 100.0 if med > 1.0 else irx
    rf_annual = rf_annual.clip(lower=-0.01, upper=0.25).fillna(0.0)
    rf_daily = rf_annual / 252.0

    vix = _series_from(prices, "^VIX", "close").reindex(dates).ffill(limit=5)
    vix3m = _series_from(prices, "^VIX3M", "close").reindex(dates).ffill(limit=5)
    # Yahoo's ^BXM series is not the history. Use Cboe's files for both indexes.
    try:
        put_index = load_cboe("PUT")
    except Exception as exc:
        print(f"[data] Cboe PUT failed ({exc}); falling back to Yahoo", flush=True)
        put_index = _series_from(prices, "^PUT", "close")
    try:
        bxm_index = load_cboe("BXM")
    except Exception as exc:
        print(f"[data] Cboe BXM failed ({exc}); falling back to Yahoo", flush=True)
        bxm_index = _series_from(prices, "^BXM", "close")

    # Drop sessions with a non-positive SPY open. They are not tradable.
    good = open_raw["SPY"].to_numpy() > 0
    dates = dates[good]
    return Market(
        dates=dates,
        open_raw=open_raw.loc[dates],
        close_raw=close_raw.loc[dates],
        high_raw=high_raw.loc[dates],
        low_raw=low_raw.loc[dates],
        close_adj=close_adj.loc[dates],
        div=div.loc[dates],
        rf_daily=rf_daily.loc[dates],
        rf_annual=rf_annual.loc[dates],
        vix=vix.loc[dates],
        vix3m=vix3m.loc[dates],
        put_index=put_index,
        bxm_index=bxm_index,
    )


def required_tickers_present(market: Market) -> list[str]:
    need = ["SPY", "QQQ", "EFA", "IEF", "AGG", "GLD", "DBC", "VNQ", "TQQQ", "PBP", "XYLD", *SECTORS]
    missing = [t for t in need if t not in market.open_raw.columns or market.close_adj[t].notna().sum() < 100]
    # GTAA / GEM / TSMOM names are in `need` already.
    _ = (GTAA_ASSETS, TSMOM_ASSETS, GEM_DEFENSE)
    return missing
