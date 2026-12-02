"""Current NYSE, Nasdaq, and NYSE American common stocks, plus former
S&P names the membership file still knows. Prices are cached per batch.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.gainers_universe import EXCHANGES_OK, keep_symbol, yahoo_symbol
from research.satellite_data import DATA, load_membership

UA = "research-backtest cole.w.thompson.01@gmail.com"
PX_DIR = DATA / "gainers_px"
UNIVERSE_CSV = DATA / "gainers_universe.csv"
START = "2014-06-01"
END = "2026-12-02"


def _sec_map() -> pd.DataFrame:
    import json
    import urllib.request

    url = "https://www.sec.gov/files/company_tickers_exchange.json"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = json.load(resp)
    rows = []
    for cik, name, ticker, exch in raw["data"]:
        if not ticker:
            continue
        rows.append({
            "cik": int(cik),
            "sec_name": str(name),
            "ticker": yahoo_symbol(str(ticker)),
            "sec_exchange": exch if isinstance(exch, str) else "",
        })
    out = pd.DataFrame(rows)
    return out.drop_duplicates("ticker", keep="first")


def _listed() -> pd.DataFrame:
    """Nasdaq-trader files. ETF flag is the exchange's, not a guess."""
    nasdaq = pd.read_csv(
        "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt",
        sep="|",
    )
    nasdaq = nasdaq[nasdaq["Symbol"].notna()]
    nasdaq = nasdaq[~nasdaq["Symbol"].astype(str).str.startswith("File")]
    nasdaq = nasdaq[(nasdaq["ETF"] == "N") & (nasdaq["Test Issue"] == "N")]
    nq = pd.DataFrame({
        "ticker": nasdaq["Symbol"].map(yahoo_symbol),
        "name": nasdaq["Security Name"].map(lambda v: "" if pd.isna(v) else str(v)),
        "exchange": "Q",
    })
    other = pd.read_csv(
        "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt",
        sep="|",
    )
    other = other[other["ACT Symbol"].notna()]
    other = other[~other["ACT Symbol"].astype(str).str.startswith("File")]
    other = other[(other["ETF"] == "N") & (other["Exchange"].isin(EXCHANGES_OK))]
    ot = pd.DataFrame({
        "ticker": other["ACT Symbol"].map(yahoo_symbol),
        "name": other["Security Name"].map(lambda v: "" if pd.isna(v) else str(v)),
        "exchange": other["Exchange"].astype(str),
    })
    both = pd.concat([nq, ot], ignore_index=True)
    both = both[both.apply(lambda r: keep_symbol(r.ticker, r.name), axis=1)]
    return both.drop_duplicates("ticker", keep="first")


def build_universe() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    listed = _listed()
    sec = _sec_map()
    # Former S&P names that have already left the current lists.
    mem = load_membership()
    extra = sorted(set(mem["ticker"]) - set(listed["ticker"]))
    add = pd.DataFrame({
        "ticker": extra,
        "name": "",
        "exchange": "SP_FORMER",
    })
    out = pd.concat([listed, add], ignore_index=True)
    out = out.merge(sec[["ticker", "cik", "sec_name"]], on="ticker", how="left")
    out["name"] = np.where(out["name"].astype(str).str.len() > 0, out["name"], out["sec_name"].fillna(""))
    out = out.drop_duplicates("ticker", keep="first")
    out.to_csv(UNIVERSE_CSV, index=False)
    print(f"[gainers] universe {len(out)}  with cik {int(out['cik'].notna().sum())}", flush=True)
    return out


def _batch_to_long(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if not isinstance(df.columns, pd.MultiIndex):
        return pd.DataFrame()
    frames = []
    fields = {
        "Open": "open", "High": "high", "Low": "low", "Close": "close",
        "Adj Close": "adj", "Volume": "volume", "Stock Splits": "split",
        "Dividends": "dividend",
    }
    for src, dst in fields.items():
        if src not in df.columns.get_level_values(0):
            continue
        wide = df[src].copy()
        long = wide.stack().rename(dst).reset_index()
        long.columns = ["date", "ticker", dst]
        frames.append(long.set_index(["date", "ticker"]))
    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for fr in frames[1:]:
        out = out.join(fr, how="outer")
    out = out.reset_index()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out = out.dropna(subset=["close"])
    return out


def download_prices(
    tickers: list[str],
    batch: int = 40,
    start: str = START,
    end: str = END,
    out_dir: Path | None = None,
) -> None:
    import yfinance as yf

    out = PX_DIR if out_dir is None else out_dir
    out.mkdir(parents=True, exist_ok=True)
    tickers = list(dict.fromkeys(tickers))
    n = (len(tickers) + batch - 1) // batch
    print(f"[gainers] prices {len(tickers)} tickers, {n} batches {start} → {end}", flush=True)
    for i in range(n):
        path = out / f"batch_{i:04d}.parquet"
        done = out / f"batch_{i:04d}.done"
        if done.exists():
            continue
        chunk = tickers[i * batch:(i + 1) * batch]
        try:
            raw = yf.download(
                chunk, start=start, end=end, actions=True, auto_adjust=False,
                group_by="column", threads=True, progress=False, timeout=30,
            )
        except Exception as exc:
            print(f"[gainers] batch {i} failed {exc}", flush=True)
            raw = pd.DataFrame()
        long = _batch_to_long(raw)
        if long.empty:
            # One bad symbol can sink a batch. Retry alone.
            bits = []
            for t in chunk:
                try:
                    one = yf.download(
                        [t], start=start, end=end, actions=True, auto_adjust=False,
                        group_by="column", threads=False, progress=False, timeout=20,
                    )
                except Exception:
                    one = pd.DataFrame()
                part = _batch_to_long(one)
                if not part.empty:
                    bits.append(part)
                time.sleep(0.05)
            long = pd.concat(bits, ignore_index=True) if bits else pd.DataFrame()
        if long.empty:
            done.write_text("empty\n")
            print(f"[gainers] batch {i} empty", flush=True)
        else:
            long.to_parquet(path, index=False)
            done.write_text("ok\n")
            print(f"[gainers] batch {i + 1}/{n} rows {len(long)} names {long['ticker'].nunique()}", flush=True)
        time.sleep(0.2)


def traded_price(close: pd.Series, split: pd.Series) -> pd.Series:
    """Price the stock traded at. `close` is split-adjusted to today's shares.

    A later 4-for-1 is stored as 4. Prices before that date are multiplied
    by 4. A later 1-for-10 is stored as 0.1.
    """
    factor = split.fillna(0.0).astype(float)
    factor = factor.where(factor > 0, 1.0)
    # product of every split strictly after today
    rev = factor.iloc[::-1].cumprod().iloc[::-1]
    future = rev.shift(-1)
    if len(future):
        future.iloc[-1] = 1.0
    future = future.fillna(1.0)
    return close.astype(float) * future


def load_prices() -> pd.DataFrame:
    files = sorted(PX_DIR.glob("batch_*.parquet"))
    frames = []
    for f in files:
        if f.stat().st_size < 1000:
            continue
        frames.append(pd.read_parquet(f))
    if not frames:
        raise RuntimeError("no price batches")
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out = out.drop_duplicates(["date", "ticker"], keep="last")
    return out

