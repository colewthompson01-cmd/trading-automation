"""Point-in-time financials from the SEC financial-statement data sets.

A fact is usable at a year start only if the filing date is before that
day. Comparative columns inside that filing count: the company had already
published them. Nothing filed in January is allowed to describe January.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.gainers_universe import REVENUE_TAGS
from research.satellite_data import DATA

UA = "research-backtest cole.w.thompson.01@gmail.com"
SEC_DIR = DATA / "sec_fs"
ZIP_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip"

TAGS = set(REVENUE_TAGS) | {
    "NetIncomeLoss",
    "GrossProfit",
    "OperatingIncomeLoss",
    "EarningsPerShareDiluted",
    "Assets",
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "LongTermDebtAndCapitalLeaseObligations",
    "StockholdersEquity",
    "CommonStockSharesOutstanding",
    "CommonStockSharesIssued",
}
FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "20-F", "20-F/A", "40-F", "40-F/A"}


def quarters() -> list[str]:
    out = []
    for year in range(2009, 2027):
        for q in range(1, 5):
            if (year, q) > (2026, 3):
                return out
            out.append(f"{year}q{q}")
    return out


def _reduce_zip(blob: bytes) -> pd.DataFrame:
    zf = zipfile.ZipFile(io.BytesIO(blob))
    sub = pd.read_csv(
        zf.open("sub.txt"), sep="\t",
        usecols=["adsh", "cik", "name", "sic", "form", "period", "filed", "countryinc"],
        dtype=str,
    )
    sub = sub[sub["form"].isin(FORMS)]
    if sub.empty:
        return pd.DataFrame()
    keep_adsh = set(sub["adsh"])
    header = zf.open("num.txt").readline().decode().strip().split("\t")
    usecols = [c for c in ("adsh", "tag", "ddate", "qtrs", "uom", "segments", "coreg", "value") if c in header]
    bits = []
    for chunk in pd.read_csv(
        zf.open("num.txt"), sep="\t", usecols=usecols, chunksize=500_000,
        low_memory=False, dtype={"adsh": str, "tag": str},
    ):
        chunk = chunk[chunk["tag"].isin(TAGS) & chunk["adsh"].isin(keep_adsh)]
        if "coreg" in chunk.columns:
            chunk = chunk[chunk["coreg"].isna() | (chunk["coreg"].astype(str).str.strip() == "")]
        if "segments" in chunk.columns:
            chunk = chunk[chunk["segments"].isna() | (chunk["segments"].astype(str).str.strip() == "")]
        if len(chunk):
            bits.append(chunk[["adsh", "tag", "ddate", "qtrs", "value"]])
    if not bits:
        return pd.DataFrame()
    num = pd.concat(bits, ignore_index=True)
    num["value"] = pd.to_numeric(num["value"], errors="coerce")
    num["ddate"] = pd.to_numeric(num["ddate"], errors="coerce").astype("Int64")
    num["qtrs"] = pd.to_numeric(num["qtrs"], errors="coerce").astype("Int64")
    num = num.dropna(subset=["value", "ddate", "qtrs"])
    sub["cik"] = pd.to_numeric(sub["cik"], errors="coerce").astype("Int64")
    sub["sic"] = pd.to_numeric(sub["sic"], errors="coerce").astype("Int64")
    sub["period"] = pd.to_numeric(sub["period"], errors="coerce").astype("Int64")
    sub["filed"] = pd.to_numeric(sub["filed"], errors="coerce").astype("Int64")
    out = num.merge(
        sub[["adsh", "cik", "sic", "form", "period", "filed", "countryinc", "name"]],
        on="adsh", how="inner",
    )
    return out


def download_facts() -> pd.DataFrame:
    import urllib.request

    SEC_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for q in quarters():
        path = SEC_DIR / f"{q}.parquet"
        if path.exists() and path.stat().st_size > 0:
            frames.append(pd.read_parquet(path))
            continue
        url = ZIP_URL.format(q=q)
        print(f"[sec] {q}", flush=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as resp:
                blob = resp.read()
        except Exception as exc:
            print(f"[sec] {q} failed {exc}", flush=True)
            continue
        reduced = _reduce_zip(blob)
        del blob
        if reduced.empty:
            path.write_text("")
            print(f"[sec] {q} empty", flush=True)
            continue
        reduced.to_parquet(path, index=False)
        frames.append(reduced)
        print(f"[sec] {q} rows {len(reduced)}", flush=True)
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out


def _latest_by_date(facts: pd.DataFrame, tag: str, qtrs: int) -> pd.DataFrame:
    sub = facts[(facts["tag"] == tag) & (facts["qtrs"] == qtrs)]
    if sub.empty:
        return sub
    sub = sub.sort_values("filed")
    return sub.drop_duplicates("ddate", keep="last")


def snapshot(facts: pd.DataFrame, cik: int, asof: int) -> dict:
    """asof is YYYYMMDD. Filings on that day are not yet known."""
    empty = {
        "rev_yoy": None, "rev_accel": None, "gross_margin": None, "op_margin": None,
        "ni_latest": None, "profit_turn": None, "eps_yoy": None,
        "debt_to_assets": None, "shares": None, "sic": None, "country": None,
        "fy_end": None,
    }
    if facts is None or facts.empty or not np.isfinite(cik):
        return empty
    f = facts[(facts["cik"] == int(cik)) & (facts["filed"] < asof)]
    if f.empty:
        return empty
    empty["sic"] = int(f["sic"].dropna().iloc[-1]) if f["sic"].notna().any() else None
    empty["country"] = str(f.sort_values("filed")["countryinc"].dropna().iloc[-1]) if f["countryinc"].notna().any() else None

    annual = None
    best_n = 0
    for tag in REVENUE_TAGS:
        got = _latest_by_date(f, tag, 4)
        if len(got) > best_n:
            annual = got
            best_n = len(got)
    if annual is not None and len(annual):
        annual = annual.sort_values("ddate")
        vals = annual["value"].to_numpy(dtype=float)
        dates = annual["ddate"].to_numpy()
        empty["fy_end"] = int(dates[-1])
        if len(vals) >= 2 and vals[-2] != 0 and np.isfinite(vals[-1]) and np.isfinite(vals[-2]):
            yoy = float(vals[-1] / vals[-2] - 1.0)
            # A 10x 'growth' is usually a tag change or a restatement unit, not a business.
            if abs(yoy) < 10:
                empty["rev_yoy"] = yoy
            if len(vals) >= 3 and vals[-3] != 0 and np.isfinite(vals[-3]) and vals[-2] != 0:
                prev = float(vals[-2] / vals[-3] - 1.0)
                if abs(yoy) < 10 and abs(prev) < 10:
                    empty["rev_accel"] = float(yoy - prev)
        end = int(dates[-1])
        def _on(tag, q):
            rows = f[(f["tag"] == tag) & (f["qtrs"] == q) & (f["ddate"] == end)]
            if rows.empty:
                return None
            return float(rows.sort_values("filed").iloc[-1]["value"])
        rev = float(vals[-1])
        gp = _on("GrossProfit", 4)
        op = _on("OperatingIncomeLoss", 4)
        if gp is not None and rev and abs(gp / rev) < 5:
            empty["gross_margin"] = gp / rev
        if op is not None and rev and abs(op / rev) < 5:
            empty["op_margin"] = op / rev
        ni = _latest_by_date(f, "NetIncomeLoss", 4)
        if len(ni):
            ni = ni.sort_values("ddate")
            empty["ni_latest"] = float(ni.iloc[-1]["value"])
            if len(ni) >= 2:
                empty["profit_turn"] = bool(ni.iloc[-2]["value"] < 0 and ni.iloc[-1]["value"] > 0)
        eps = _latest_by_date(f, "EarningsPerShareDiluted", 4)
        if len(eps) >= 2:
            eps = eps.sort_values("ddate")
            a, b = float(eps.iloc[-2]["value"]), float(eps.iloc[-1]["value"])
            if a != 0 and np.isfinite(a) and np.isfinite(b) and abs(b / a - 1) < 20:
                empty["eps_yoy"] = b / a - 1.0
    shares = f[(f["tag"] == "CommonStockSharesOutstanding") & (f["qtrs"] == 0)]
    if shares.empty:
        shares = f[(f["tag"] == "CommonStockSharesIssued") & (f["qtrs"] == 0)]
    if len(shares):
        empty["shares"] = float(shares.sort_values(["ddate", "filed"]).iloc[-1]["value"])
    assets = _latest_by_date(f, "Assets", 0)
    debt = _latest_by_date(f, "LongTermDebtNoncurrent", 0)
    if debt.empty:
        debt = _latest_by_date(f, "LongTermDebt", 0)
    if len(assets) and len(debt):
        av = float(assets.sort_values("ddate").iloc[-1]["value"])
        dv = float(debt.sort_values("ddate").iloc[-1]["value"])
        if av:
            empty["debt_to_assets"] = dv / av
    return empty
