"""Point-in-time S&P 500 membership and prices for the sleeve study.

Membership is the free fja05680/sp500 start/end file (Clenow history plus
later Wikipedia updates). Prices are Yahoo when Yahoo still has the ticker,
and a free long file of S&P prices that includes delisted names when Yahoo
does not. A removed name with no price in either place is counted and then
absent. That absence is the survivorship hole.
"""

from __future__ import annotations

import io
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.satellite_preregister import MIN_DOLLAR_VOL, MIN_PRICE, SECTORS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MEM_CSV = DATA / "sp500_ticker_start_end.csv"
PX_CACHE = DATA / "satellite_prices.parquet"
DELISTED_CACHE = DATA / "satellite_delisted.parquet"
HF_CSV = DATA / "sp500_prices_delisted.csv"
SEC_CACHE = DATA / "insider_purchases.parquet"
EARN_CACHE = DATA / "earnings_events.parquet"
UP_CACHE = DATA / "upgrade_events.parquet"
SECTOR_CACHE = DATA / "sector_map.csv"

MEM_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"
HF_URL = (
    "https://huggingface.co/datasets/finsaber-team/FINSABER-reproduce/resolve/main/"
    "data/price/all_sp500_prices_2000_2024_delisted_include.csv"
)
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SEC_TMPL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
UA = "research-backtest cole.w.thompson.01@gmail.com"


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _norm(ticker: str) -> str:
    return str(ticker).strip().upper().replace(".", "-")


def load_membership() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    if not MEM_CSV.exists():
        MEM_CSV.write_bytes(_get(MEM_URL))
    df = pd.read_csv(MEM_CSV)
    df["ticker"] = df["ticker"].map(_norm)
    df["start"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["end"] = pd.to_datetime(df["end_date"], errors="coerce")
    df = df.dropna(subset=["ticker", "start"])
    return df[["ticker", "start", "end"]].reset_index(drop=True)


def load_sectors() -> pd.Series:
    if SECTOR_CACHE.exists():
        s = pd.read_csv(SECTOR_CACHE, index_col=0).iloc[:, 0]
        s.index = s.index.map(_norm)
        return s
    html = _get(WIKI)
    table = pd.read_html(io.BytesIO(html))[0]
    sym = table["Symbol"].astype(str).map(_norm)
    # Wikipedia column is "GICS Sector".
    col = "GICS Sector" if "GICS Sector" in table.columns else table.columns[2]
    out = pd.Series(table[col].astype(str).to_numpy(), index=sym)
    out = out[~out.index.duplicated(keep="last")]
    out.to_csv(SECTOR_CACHE, header=["sector"])
    return out


def _yahoo_symbol(ticker: str) -> str:
    return ticker.replace(".", "-")


def download_yahoo(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """Long frame: date, ticker, open, high, low, close, adj_close, volume."""
    import yfinance as yf

    DATA.mkdir(exist_ok=True)
    have = pd.read_parquet(PX_CACHE) if PX_CACHE.exists() and not refresh else pd.DataFrame()
    got = set(have["ticker"].unique()) if not have.empty else set()
    miss_path = DATA / "yahoo_misses.txt"
    misses = set(miss_path.read_text().split()) if miss_path.exists() else set()
    need = [t for t in tickers if t not in got and t not in misses]
    if not need and not have.empty:
        return have
    frames = [have] if not have.empty else []
    print(f"[px] yahoo {len(need)} tickers, cache {len(got)}", flush=True)
    for i in range(0, len(need), 40):
        batch = need[i:i + 40]
        part = _yahoo_batch(yf, batch)
        if part.empty:
            # One bad symbol can sink a batch. Retry alone.
            bits = []
            for t in batch:
                one = _yahoo_batch(yf, [t])
                if not one.empty:
                    bits.append(one)
                time.sleep(0.05)
            if bits:
                part = pd.concat(bits, ignore_index=True)
        if not part.empty:
            frames.append(part)
            snap = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "ticker"])
            snap.to_parquet(PX_CACHE, index=False)
            print(f"[px] {i + len(batch)}/{len(need)}  rows {len(snap)}", flush=True)
        time.sleep(0.3)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "ticker"])
    out.to_parquet(PX_CACHE, index=False)
    return out


def _yahoo_batch(yf, batch: list[str]) -> pd.DataFrame:
    symbols = [_yahoo_symbol(t) for t in batch]
    try:
        raw = yf.download(
            symbols, start="1999-01-01", auto_adjust=False, group_by="ticker",
            threads=True, progress=False,
        )
    except Exception as exc:
        print(f"[px] batch failed {exc}", flush=True)
        return pd.DataFrame()
    if raw is None or raw.empty:
        return pd.DataFrame()
    frames = []
    if isinstance(raw.columns, pd.MultiIndex) and len(batch) > 1:
        for sym, ticker in zip(symbols, batch):
            if sym not in raw.columns.get_level_values(0):
                continue
            frames.append(_one_yahoo(raw[sym], ticker))
    else:
        frames.append(_one_yahoo(raw, batch[0]))
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _one_yahoo(sub: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    if sub is None or sub.empty:
        return None
    cols = {str(c).lower(): c for c in sub.columns}
    need = ("open", "high", "low", "close", "volume")
    if any(k not in cols for k in need):
        return None
    adj_key = "adj close" if "adj close" in cols else "close"
    out = pd.DataFrame({
        "date": pd.to_datetime(sub.index).tz_localize(None),
        "ticker": ticker,
        "open": pd.to_numeric(sub[cols["open"]], errors="coerce"),
        "high": pd.to_numeric(sub[cols["high"]], errors="coerce"),
        "low": pd.to_numeric(sub[cols["low"]], errors="coerce"),
        "close": pd.to_numeric(sub[cols["close"]], errors="coerce"),
        "adj_close": pd.to_numeric(sub[cols[adj_key]], errors="coerce"),
        "volume": pd.to_numeric(sub[cols["volume"]], errors="coerce"),
    })
    out["date"] = out["date"].dt.normalize()
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    return out


def ensure_hf() -> Path | None:
    if HF_CSV.exists() and HF_CSV.stat().st_size > 1_000_000:
        return HF_CSV
    print("[px] downloading delisted price file", flush=True)
    try:
        HF_CSV.write_bytes(_get(HF_URL, timeout=300))
    except Exception as exc:
        print(f"[px] delisted file failed: {exc}", flush=True)
        return None
    return HF_CSV


def fill_delisted(missing: list[str]) -> pd.DataFrame:
    """Pull only the Yahoo-missing tickers out of the long delisted file."""
    if not missing:
        return pd.DataFrame()
    if DELISTED_CACHE.exists():
        have = pd.read_parquet(DELISTED_CACHE)
        return have[have["ticker"].isin(missing)]
    path = ensure_hf()
    if path is None:
        return pd.DataFrame()
    want = set(missing)
    # Also match the dotted form the file may use.
    want_dot = {t.replace("-", ".") for t in want}
    keep = []
    for chunk in pd.read_csv(path, chunksize=1_000_000):
        sym = chunk["symbol"].astype(str).str.upper()
        chunk = chunk.assign(_s=sym)
        hit = chunk[chunk["_s"].isin(want) | chunk["_s"].isin(want_dot)]
        if not hit.empty:
            keep.append(hit.drop(columns="_s"))
        print(f"[px] delisted scan {chunk['symbol'].iloc[0]}", flush=True)
    if not keep:
        return pd.DataFrame()
    raw = pd.concat(keep, ignore_index=True)
    raw["ticker"] = raw["symbol"].astype(str).str.upper().str.replace(".", "-", regex=False)
    out = pd.DataFrame({
        "date": pd.to_datetime(raw["date"]).dt.normalize(),
        "ticker": raw["ticker"],
        "open": pd.to_numeric(raw["open"], errors="coerce"),
        "high": pd.to_numeric(raw["high"], errors="coerce"),
        "low": pd.to_numeric(raw["low"], errors="coerce"),
        "close": pd.to_numeric(raw["close"], errors="coerce"),
        "adj_close": pd.to_numeric(raw["adjusted_close"], errors="coerce"),
        "volume": pd.to_numeric(raw["volume"], errors="coerce"),
    })
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    out.to_parquet(DELISTED_CACHE, index=False)
    return out


def _quarters():
    for year in range(2006, 2027):
        for q in range(1, 5):
            if (year, q) > (2026, 3):
                return
            yield year, q


def download_insiders() -> pd.DataFrame:
    """Open-market insider purchases, one row per owner per filing."""
    if SEC_CACHE.exists():
        return pd.read_parquet(SEC_CACHE)
    rows = []
    for year, q in _quarters():
        url = SEC_TMPL.format(y=year, q=q)
        try:
            blob = _get(url, timeout=180)
        except Exception as exc:
            print(f"[sec] {year}q{q} skip {exc}", flush=True)
            continue
        zf = zipfile.ZipFile(io.BytesIO(blob))
        sub = pd.read_csv(zf.open("SUBMISSION.tsv"), sep="\t", low_memory=False)
        own = pd.read_csv(zf.open("REPORTINGOWNER.tsv"), sep="\t", low_memory=False)
        tr = pd.read_csv(zf.open("NONDERIV_TRANS.tsv"), sep="\t", low_memory=False)
        sub["DOCUMENT_TYPE"] = sub["DOCUMENT_TYPE"].astype(str).str.strip()
        sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])]
        tr["TRANS_CODE"] = tr["TRANS_CODE"].astype(str).str.strip()
        tr["TRANS_ACQUIRED_DISP_CD"] = tr["TRANS_ACQUIRED_DISP_CD"].astype(str).str.strip()
        tr = tr[(tr["TRANS_CODE"] == "P") & (tr["TRANS_ACQUIRED_DISP_CD"] == "A")]
        if tr.empty or sub.empty:
            print(f"[sec] {year}q{q} no open-market buys", flush=True)
            continue
        own = own[["ACCESSION_NUMBER", "RPTOWNERCIK"]].drop_duplicates()
        sub = sub[["ACCESSION_NUMBER", "FILING_DATE", "ISSUERTRADINGSYMBOL"]]
        tr = tr[["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"]]
        m = tr.merge(sub, on="ACCESSION_NUMBER", how="inner").merge(own, on="ACCESSION_NUMBER", how="left")
        m["ticker"] = m["ISSUERTRADINGSYMBOL"].map(_norm)
        m["filing"] = pd.to_datetime(m["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
        m["trans"] = pd.to_datetime(m["TRANS_DATE"], format="%d-%b-%Y", errors="coerce")
        m = m.dropna(subset=["ticker", "filing"])
        m = m[m["ticker"].str.len() > 0]
        rows.append(m[["ticker", "filing", "trans", "RPTOWNERCIK", "TRANS_SHARES", "TRANS_PRICEPERSHARE"]])
        print(f"[sec] {year}q{q} buys {len(m)}", flush=True)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(SEC_CACHE, index=False)
    return out


def download_events(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Earnings surprises and upgrade actions. Cached per run. Slow on purpose."""
    import yfinance as yf

    done = DATA / "events_complete.flag"
    if done.exists() and EARN_CACHE.exists() and UP_CACHE.exists():
        return pd.read_parquet(EARN_CACHE), pd.read_parquet(UP_CACHE)
    def _one(t: str):
        earn_bit = None
        up_bit = None
        try:
            tk = yf.Ticker(_yahoo_symbol(t))
            ed = tk.get_earnings_dates(limit=80)
            if ed is not None and not ed.empty and "Surprise(%)" in ed.columns:
                tmp = ed.reset_index()
                date_col = tmp.columns[0]
                stamp = pd.to_datetime(tmp[date_col], utc=True, errors="coerce")
                stamp = stamp.dt.tz_convert("America/New_York").dt.tz_localize(None)
                earn_bit = pd.DataFrame({
                    "ticker": t,
                    "earn_date": stamp,
                    "surprise": pd.to_numeric(tmp["Surprise(%)"], errors="coerce"),
                    "reported": pd.to_numeric(tmp["Reported EPS"], errors="coerce"),
                })
            rec = tk.get_upgrades_downgrades()
            if rec is not None and not rec.empty and "Action" in rec.columns:
                r = rec.reset_index()
                up_bit = pd.DataFrame({
                    "ticker": t,
                    "when": pd.to_datetime(r[r.columns[0]], errors="coerce"),
                    "action": r["Action"].astype(str).str.lower(),
                })
        except Exception:
            return None, None
        return earn_bit, up_bit

    from concurrent.futures import ThreadPoolExecutor, as_completed
    earn_rows = []
    up_rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_one, t) for t in tickers]
        for i, fut in enumerate(as_completed(futures)):
            ebit, ubit = fut.result()
            if ebit is not None and not ebit.empty:
                earn_rows.append(ebit)
            if ubit is not None and not ubit.empty:
                up_rows.append(ubit)
            if i % 80 == 0:
                print(f"[events] {i}/{len(tickers)}", flush=True)
    earn = pd.concat(earn_rows, ignore_index=True) if earn_rows else pd.DataFrame(columns=["ticker", "earn_date", "surprise", "reported"])
    ups = pd.concat(up_rows, ignore_index=True) if up_rows else pd.DataFrame(columns=["ticker", "when", "action"])
    earn.to_parquet(EARN_CACHE, index=False)
    ups.to_parquet(UP_CACHE, index=False)
    done.write_text("ok\n")
    return earn, ups


class Panel:
    """Aligned arrays. column j is tickers[j]."""

    def __init__(self, dates, tickers, open_, high, low, close, adj_open, adj_close, volume, member, sector, rf, vix, spy_open, spy_close):
        self.dates = pd.DatetimeIndex(dates)
        self.tickers = list(tickers)
        self.col = {t: i for i, t in enumerate(self.tickers)}
        self.open = open_
        self.high = high
        self.low = low
        self.close = close
        self.adj_open = adj_open
        self.adj_close = adj_close
        self.volume = volume
        self.member = member
        self.sector = sector  # list aligned with tickers, or ""
        self.rf = rf
        self.vix = vix
        self.spy_open = spy_open
        self.spy_close = spy_close

    @property
    def dollar_vol(self) -> np.ndarray:
        return self.close * self.volume


def _asof_member(intervals: dict[str, list[tuple]], dates: pd.DatetimeIndex, tickers: list[str]) -> np.ndarray:
    out = np.zeros((len(dates), len(tickers)), dtype=bool)
    ordinal = dates.to_numpy()
    for j, t in enumerate(tickers):
        for start, end in intervals.get(t, []):
            s = np.datetime64(start)
            e = np.datetime64(end) if pd.notna(end) else np.datetime64("2262-04-11")
            out[:, j] |= (ordinal >= s) & (ordinal <= e)
    return out


def repair_crossed_prints(open_, high, low, close, adj_o, adj_c, vol) -> int:
    """Replace bars where a second series is spliced into the symbol.

    Yahoo's daily history for a few reused tickers mixes the real stock with
    a thin, unrelated print. CBE in 2004-2008 is the clear case: most days
    are the ~$60 stock with about a million shares, and scattered days are a
    ~$1 print with a few tens of thousands of shares. A bar is replaced when
    its adjusted close is more than 4x away from the last good bar and the
    volume-weighted price of the surrounding two weeks still agrees with
    that bar. One heavy junk print cannot outvote the liquid days around
    it. The replacement is a copy of the last good bar, with volume set to
    zero, so a stop cannot fill on a price the stock did not trade. A split
    that moves the raw price and leaves the adjusted price still is not
    touched. A gap the surrounding volume follows, including a delisting,
    is not touched.
    """
    n, m = adj_c.shape
    repaired = 0
    for j in range(m):
        last = -1
        for t in range(n):
            px = adj_c[t, j]
            if not np.isfinite(px) or px <= 0:
                continue
            if last < 0:
                last = t
                continue
            base = adj_c[last, j]
            ratio = px / base if base > 0 else np.nan
            jumped = np.isfinite(ratio) and (ratio > 4.0 or ratio < 0.25)
            if not jumped:
                last = t
                continue
            # The bar is a splice when the volume over the next two weeks
            # still agrees with the prior bar. The vote is forward only, so
            # a crash that the later volume follows is kept. One heavy junk
            # print cannot outvote the liquid days that come after it.
            lo = t
            hi = min(n, t + 13)
            pxs = adj_c[lo:hi, j]
            vs = vol[lo:hi, j]
            ok = np.isfinite(pxs) & (pxs > 0)
            med = np.nan
            if int(ok.sum()) >= 3:
                vv = np.where(np.isfinite(vs[ok]), np.maximum(vs[ok], 0.0), 0.0)
                order = np.argsort(pxs[ok])
                ordered_px = pxs[ok][order]
                ordered_v = vv[order]
                total = float(ordered_v.sum())
                if total <= 0:
                    med = float(np.median(ordered_px))
                else:
                    acc = 0.0
                    med = float(ordered_px[-1])
                    for p, v in zip(ordered_px, ordered_v):
                        acc += float(v)
                        if acc >= total / 2.0:
                            med = float(p)
                            break
            near_anchor = np.isfinite(med) and base > 0 and 0.5 <= med / base <= 2.0
            far_from_neighbors = np.isfinite(med) and med > 0 and (px > 4.0 * med or px < med / 4.0)
            if near_anchor and far_from_neighbors:
                open_[t, j] = open_[last, j]
                high[t, j] = high[last, j]
                low[t, j] = low[last, j]
                close[t, j] = close[last, j]
                adj_o[t, j] = adj_o[last, j]
                adj_c[t, j] = adj_c[last, j]
                vol[t, j] = 0.0
                repaired += 1
                continue
            last = t
    return repaired


def build_panel(refresh_yahoo: bool = False) -> tuple[Panel, dict]:
    mem = load_membership()
    sectors = load_sectors()
    # Keep a name if it was in the index at any point we might trade.
    use = mem[(mem["end"].isna()) | (mem["end"] >= "2003-01-01")]
    tickers = sorted(use["ticker"].unique())
    yahoo = download_yahoo(tickers, refresh=refresh_yahoo)
    got = set(yahoo["ticker"].unique()) if not yahoo.empty else set()
    missing = [t for t in tickers if t not in got]
    print(f"[px] yahoo hit {len(got)} missing {len(missing)}", flush=True)
    extra = fill_delisted(missing)
    if not extra.empty:
        yahoo = pd.concat([yahoo, extra], ignore_index=True)
        yahoo = yahoo.drop_duplicates(["date", "ticker"], keep="first")
    covered = set(yahoo["ticker"].unique())
    removed = mem[mem["end"].notna()]
    removed_tickers = set(removed["ticker"])
    stats = {
        "membership_rows": int(len(mem)),
        "tickers_considered": len(tickers),
        "yahoo_hit": len(got),
        "delisted_file_hit": int(len(covered - got)),
        "removed_names": int(len(removed_tickers)),
        "removed_with_price": int(len(removed_tickers & covered)),
        "removed_missing": int(len(removed_tickers - covered)),
    }
    print(f"[px] coverage {stats}", flush=True)

    # Benchmark and sector ETFs from the same Yahoo path, stored in the cache
    # under their own tickers. They are not S&P members.
    etfs = ["SPY", "^VIX", "^IRX", *SECTORS]
    etf_px = download_yahoo(etfs)
    spy = etf_px[etf_px["ticker"] == "SPY"].set_index("date").sort_index()
    dates = pd.DatetimeIndex(spy.index).unique().sort_values()
    dates = dates[dates >= "2003-01-01"]

    have_tickers = [t for t in tickers if t in covered]
    # Drop names with almost no bars; they only slow the panel.
    counts = yahoo[yahoo["ticker"].isin(have_tickers)].groupby("ticker").size()
    have_tickers = [t for t in have_tickers if counts.get(t, 0) >= 260]

    def pivot(frame, col):
        sub = frame[frame["ticker"].isin(have_tickers)]
        wide = sub.pivot_table(index="date", columns="ticker", values=col, aggfunc="last")
        return wide.reindex(index=dates, columns=have_tickers)

    close = pivot(yahoo, "close").to_numpy(dtype=float)
    open_ = pivot(yahoo, "open").to_numpy(dtype=float)
    high = pivot(yahoo, "high").to_numpy(dtype=float)
    low = pivot(yahoo, "low").to_numpy(dtype=float)
    adj_c = pivot(yahoo, "adj_close").to_numpy(dtype=float)
    vol = pivot(yahoo, "volume").to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(close > 0, adj_c / close, np.nan)
    adj_o = open_ * factor
    # A missing adj close falls back to the raw close so a name is not silently dropped.
    adj_c = np.where(np.isfinite(adj_c), adj_c, close)
    adj_o = np.where(np.isfinite(adj_o), adj_o, open_)

    intervals: dict[str, list] = {}
    for row in mem.itertuples(index=False):
        intervals.setdefault(row.ticker, []).append((row.start, row.end))
    member = _asof_member(intervals, dates, have_tickers)
    sector = [str(sectors.get(t, "")) for t in have_tickers]

    def etf_series(ticker, col):
        s = etf_px[etf_px["ticker"] == ticker].set_index("date")[col]
        return s.reindex(dates).astype(float)

    spy_close = etf_series("SPY", "adj_close").to_numpy()
    spy_raw_close = etf_series("SPY", "close").to_numpy()
    spy_open_raw = etf_series("SPY", "open").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        spy_f = np.where(spy_raw_close > 0, spy_close / spy_raw_close, np.nan)
    spy_open = spy_open_raw * spy_f
    irx = etf_series("^IRX", "close").ffill(limit=10).to_numpy()
    # Yahoo quotes ^IRX in percent (5.0 means 5%). A sample that includes the
    # zero-rate years can have a median below 1, so the median test is the
    # wrong scale check. A percent series has a high percentile well above 1.
    # A series already in decimals does not.
    finite = irx[np.isfinite(irx)]
    hi = float(np.percentile(finite, 95)) if len(finite) else 0.0
    rf_annual = irx / 100.0 if hi > 0.5 else irx
    rf_annual = np.clip(np.nan_to_num(rf_annual, nan=0.0), 0.0, 0.20)
    rf = rf_annual / 252.0
    vix = etf_series("^VIX", "close").ffill(limit=5).to_numpy()

    # Sector ETF adjusted closes for the trend rules. Stored beside the panel.
    sector_px = {}
    for sec in SECTORS:
        c = etf_series(sec, "adj_close").to_numpy()
        o = etf_series(sec, "open").to_numpy()
        raw_c = etf_series(sec, "close").to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(raw_c > 0, c / raw_c, np.nan)
        sector_px[sec] = np.where(np.isfinite(c), c, np.nan), np.where(np.isfinite(o * f), o * f, o)

    open_ = np.array(open_, dtype=float, copy=True)
    high = np.array(high, dtype=float, copy=True)
    low = np.array(low, dtype=float, copy=True)
    close = np.array(close, dtype=float, copy=True)
    adj_o = np.array(adj_o, dtype=float, copy=True)
    adj_c = np.array(adj_c, dtype=float, copy=True)
    vol = np.array(vol, dtype=float, copy=True)
    repaired = repair_crossed_prints(open_, high, low, close, adj_o, adj_c, vol)
    stats["repaired_bars"] = int(repaired)
    if repaired:
        print(f"[px] repaired {repaired} crossed prints", flush=True)

    panel = Panel(
        dates, have_tickers, open_, high, low, close, adj_o, adj_c, vol,
        member, sector, rf, vix, spy_open, spy_close,
    )
    panel.sector_px = sector_px  # type: ignore[attr-defined]
    panel.coverage = stats  # type: ignore[attr-defined]
    _ = MIN_PRICE, MIN_DOLLAR_VOL
    return panel, stats
