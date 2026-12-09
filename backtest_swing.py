#!/usr/bin/env python3
"""
Honest swing-scanner backtest.

Reproduces the live scoring rules in swing_scanner.py and then measures them
with the fills a Fidelity account can actually get:

  - Signal on the last session of the week, using only that session's close.
  - Entry at the next session's open (not at the close that generated the signal).
  - Stops and targets are live orders: a gap through the stop fills at the open,
    and if the same bar trades through both stop and target the stop is assumed
    to fill first.
  - 5 bps of slippage each side. Fidelity stock commissions are $0.
  - Universe is the current S&P 500 plus Nasdaq-100. A current S&P 500 member
    is not eligible before its Wikipedia "date added". Names that have left
    either index are missing. That is survivorship bias and it inflates results.

The adoption rule is fixed here, before the run, so a variant is not kept just
because it won a search:

  On BOTH 2018-2022 and 2023-2026, versus the published rules,
    n >= 25,
    expectancy at least 1 percentage point higher,
    profit factor higher,
    and the 1% risk portfolio max drawdown not more than 5 points worse.
  A variant that passes is still not described as an edge over SPY unless its
  out-of-sample portfolio CAGR beats SPY buy-and-hold and its out-of-sample
  expectancy beats a plain 6-month relative-strength baseline.

Usage:
  python3 backtest_swing.py --self-test
  python3 backtest_swing.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

START = "2015-01-01"
IS_START = pd.Timestamp("2018-01-01")
IS_END = pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")
COST = 0.0005          # 5 bps per side
ACCOUNT = 14_000.0
RISK_DEFAULT = 0.01
MAX_POS_DEFAULT = 6
MIN_SCORE = 60.0
MIN_RS6 = 0.40
MAX_RS6 = 1.50
ORB_WATCH = ["ARM", "COIN", "AMD", "MSTR", "HOOD"]

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "research_output"

W_TREND, W_RS6, W_QUIET, W_ATR, W_RSI, W_RS1 = 0.25, 0.20, 0.20, 0.15, 0.10, 0.10


# ── Scoring, matched to swing_scanner.py ─────────────────────────────────────

def _quiet_score(ret4: np.ndarray) -> np.ndarray:
    """Prior-4-week quietness. The pullback bonus in the scanner is dead code:
    any return <= 2% already scores 100, so the later +15 never changes it.
    This matches the effective live score, not the comment above it."""
    quiet = np.where(
        ret4 <= 0.02,
        100.0,
        np.where(
            ret4 <= 0.08,
            100.0 - (ret4 - 0.02) / 0.06 * 70.0,
            np.maximum(0.0, 30.0 - (ret4 - 0.08) / 0.07 * 30.0),
        ),
    )
    return quiet


def _rsi_score(rsi: np.ndarray) -> np.ndarray:
    return np.where(
        (rsi >= 40) & (rsi <= 55),
        100.0,
        np.where(
            ((rsi >= 35) & (rsi < 40)) | ((rsi > 55) & (rsi <= 62)),
            60.0,
            np.where((rsi > 62) & (rsi <= 68), 20.0, 0.0),
        ),
    )


def component_scores(df: pd.DataFrame) -> dict[str, np.ndarray]:
    trend = np.clip(df["ma_spread"].to_numpy() / 0.20 * 100.0, 0.0, 100.0)
    rs6 = np.clip((df["rs6"].to_numpy() + 0.05) / 0.35 * 100.0, 0.0, 100.0)
    quiet = _quiet_score(df["ret4"].to_numpy())
    atr = np.clip((1.2 - df["atr_comp"].to_numpy()) / 0.6 * 100.0, 0.0, 100.0)
    rsi = _rsi_score(df["rsi"].to_numpy())
    rs1_raw = df["rs1"].to_numpy()
    rs1 = np.clip((rs1_raw + 0.05) / 0.50 * 100.0, 0.0, 100.0)
    rs1 = np.where(np.isfinite(rs1_raw), rs1, 50.0)
    bb = (1.0 - df["bb_pct"].to_numpy()) * 100.0
    return {
        "trend": trend, "rs6": rs6, "quiet": quiet, "atr": atr, "rsi": rsi,
        "rs1": rs1, "bb": bb,
    }


def combine(parts: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    score = np.zeros(len(next(iter(parts.values()))), dtype=float)
    for key, w in weights.items():
        score = score + parts[key] * w
    return score


PUBLISHED = {"trend": W_TREND, "rs6": W_RS6, "quiet": W_QUIET, "atr": W_ATR, "rsi": W_RSI, "rs1": W_RS1}
EQUAL = {k: 1.0 / 6.0 for k in ("trend", "rs6", "quiet", "atr", "rsi", "rs1")}


# ── Trade simulation ─────────────────────────────────────────────────────────

def simulate_trade(bars: pd.DataFrame, entry_i: int, spec: dict) -> dict | None:
    """Walk forward from the entry bar. `bars` is one ticker, sorted, iloc-able.

    Stop and target are price levels on the tape. Slippage is applied to the
    fill, not to the level. A gap through a level fills at the open. If the
    bar's range touches the stop and the target, the stop fills.
    """
    if entry_i < 0 or entry_i >= len(bars):
        return None
    entry_raw = float(spec["entry_raw"]) if spec.get("entry_raw") is not None else float(bars["open"].iloc[entry_i])
    if not np.isfinite(entry_raw) or entry_raw <= 0:
        return None
    cost = float(spec["cost"])
    entry_fill = entry_raw * (1.0 + cost)

    if spec["stop_mode"] == "pct":
        stop0 = entry_raw * (1.0 - float(spec["stop_pct"]))
    elif spec["stop_mode"] == "atr":
        atr = spec.get("atr")
        if atr is None or not np.isfinite(atr) or atr <= 0:
            return None
        stop0 = entry_raw - float(spec["atr_mult"]) * float(atr)
    else:
        raise ValueError(spec["stop_mode"])
    if not np.isfinite(stop0) or stop0 <= 0 or stop0 >= entry_raw:
        return None

    target = None
    if spec["target_mode"] == "pct":
        target = entry_raw * (1.0 + float(spec["target_pct"]))
    elif spec["target_mode"] in ("none", "trail"):
        target = None
    else:
        raise ValueError(spec["target_mode"])

    stop = stop0
    peak = entry_raw
    trail_pct = float(spec.get("trail_pct", 0.10))
    max_hold = int(spec["max_hold"])
    n = len(bars)

    for i in range(entry_i, n):
        o = float(bars["open"].iloc[i])
        h = float(bars["high"].iloc[i])
        l = float(bars["low"].iloc[i])
        c = float(bars["close"].iloc[i])
        if not np.isfinite(o) or not np.isfinite(h) or not np.isfinite(l) or not np.isfinite(c):
            continue
        held = i - entry_i + 1
        exit_raw = None
        reason = None
        if o <= stop:
            exit_raw, reason = o, "stop_gap"
        elif target is not None and o >= target:
            exit_raw, reason = o, "target_gap"
        elif l <= stop:
            exit_raw, reason = stop, "stop"
        elif target is not None and h >= target:
            exit_raw, reason = target, "target"
        elif held >= max_hold:
            exit_raw, reason = c, "time"
        if exit_raw is not None:
            exit_fill = exit_raw * (1.0 - cost)
            return _trade_result(bars, entry_i, i, entry_raw, entry_fill, exit_raw, exit_fill, stop0, reason)
        if spec["target_mode"] == "trail":
            peak = max(peak, h)
            stop = max(stop, peak * (1.0 - trail_pct))

    last = n - 1
    exit_raw = float(bars["close"].iloc[last])
    exit_fill = exit_raw * (1.0 - cost)
    return _trade_result(bars, entry_i, last, entry_raw, entry_fill, exit_raw, exit_fill, stop0, "eod_open")


def _trade_result(bars, entry_i, exit_i, entry_raw, entry_fill, exit_raw, exit_fill, stop0, reason):
    ret = exit_fill / entry_fill - 1.0
    return {
        "entry_date": bars.index[entry_i],
        "exit_date": bars.index[exit_i],
        "entry_raw": entry_raw,
        "exit_raw": exit_raw,
        "stop_price": stop0,
        "ret": float(ret),
        "reason": reason,
        "hold_days": int(exit_i - entry_i + 1),
    }


def find_breakout_entry(bars: pd.DataFrame, signal_i: int, base_high: float, wait: int = 15) -> int | None:
    """First later session whose close clears the signal-day 20-day high on
    volume at least 1.5x the prior 20-day average. Entry is the next open,
    so the returned index is the bar after the confirming close."""
    n = len(bars)
    last_confirm = min(n - 2, signal_i + wait)
    vol_avg = bars["volume"].rolling(20).mean().shift(1)
    for i in range(signal_i + 1, last_confirm + 1):
        close = float(bars["close"].iloc[i])
        vol = float(bars["volume"].iloc[i])
        base = float(vol_avg.iloc[i]) if np.isfinite(vol_avg.iloc[i]) else np.nan
        if np.isfinite(close) and close > base_high and np.isfinite(base) and base > 0 and vol >= 1.5 * base:
            return i + 1
    return None


# ── Portfolio ────────────────────────────────────────────────────────────────

def _stamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def run_portfolio(trades: list[dict], calendar: pd.DatetimeIndex, closes: dict[str, pd.Series],
                  start: pd.Timestamp, end: pd.Timestamp, equity0: float, risk: float,
                  max_positions: int, cost: float) -> dict:
    """Cash account. Risk is a fraction of marked equity. Fractional shares are
    allowed (Fidelity). New entries are skipped when the slot or the cash is gone.
    Open trades are marked through `end` and liquidated at that close so the
    in-sample and out-of-sample windows do not share P&L.

    Same-day stop: exits are applied after that day's entries, so a name that
    gaps through its stop on the entry session is closed the same day.
    """
    window = calendar[(calendar >= _stamp(start)) & (calendar <= _stamp(end))]
    if len(window) == 0:
        return _empty_port(equity0)
    window_set = set(window)

    by_entry: dict[pd.Timestamp, list[dict]] = {}
    for tr in trades:
        sig = _stamp(tr["signal_date"])
        ed = _stamp(tr["entry_date"])
        if _stamp(start) <= sig <= _stamp(end) and ed in window_set:
            by_entry.setdefault(ed, []).append(tr)

    def _close_due(day, only_today_entries: bool):
        nonlocal cash, positions
        still = []
        for pos in positions:
            due = pos["exit_date"] <= day and pos["exit_raw"] is not None
            if due and only_today_entries == pos["opened_today"]:
                cash += pos["shares"] * pos["exit_raw"] * (1.0 - cost)
            else:
                still.append(pos)
        positions = still

    cash = float(equity0)
    positions = []
    equity_curve = []
    taken = 0
    skipped = 0
    invested_frac = []

    for day in window:
        for pos in positions:
            pos["opened_today"] = False
        _close_due(day, only_today_entries=False)

        if day in by_entry:
            candidates = sorted(by_entry[day], key=lambda t: t["score"], reverse=True)
            held = {p["ticker"] for p in positions}
            for tr in candidates:
                if tr["ticker"] in held or len(positions) >= max_positions:
                    skipped += 1
                    continue
                mtm = cash
                for pos in positions:
                    px = _price_on(closes, pos["ticker"], day)
                    mtm += pos["shares"] * (px if px is not None else pos["last_px"])
                per_share = tr["entry_raw"] - tr["stop_price"]
                if per_share <= 0 or mtm <= 0:
                    skipped += 1
                    continue
                shares = (mtm * risk) / per_share
                shares = min(shares, cash / (tr["entry_raw"] * (1.0 + cost)))
                if shares * tr["entry_raw"] < 50:
                    skipped += 1
                    continue
                cash -= shares * tr["entry_raw"] * (1.0 + cost)
                exit_date = _stamp(tr["exit_date"])
                exit_raw = float(tr["exit_raw"])
                # A natural exit after this window is marked to the window end instead.
                if exit_date > _stamp(end):
                    exit_date = _stamp(end) + pd.Timedelta(days=1)
                    exit_raw = None
                positions.append({
                    "ticker": tr["ticker"],
                    "shares": shares,
                    "exit_date": exit_date,
                    "exit_raw": exit_raw,
                    "last_px": tr["entry_raw"],
                    "opened_today": True,
                })
                held.add(tr["ticker"])
                taken += 1

        _close_due(day, only_today_entries=True)

        equity = cash
        invested = 0.0
        for pos in positions:
            px = _price_on(closes, pos["ticker"], day)
            if px is None:
                px = pos["last_px"]
            else:
                pos["last_px"] = px
            equity += pos["shares"] * px
            invested += pos["shares"] * px
        equity_curve.append((day, equity))
        invested_frac.append(invested / equity if equity > 0 else 0.0)

    if positions and equity_curve:
        last_day = equity_curve[-1][0]
        for pos in positions:
            px = _price_on(closes, pos["ticker"], last_day) or pos["last_px"]
            cash += pos["shares"] * px * (1.0 - cost)
        equity_curve[-1] = (last_day, cash)

    eq = pd.Series({d: v for d, v in equity_curve}).sort_index()
    if eq.empty:
        return _empty_port(equity0)
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1 / 365.25)
    cagr = (eq.iloc[-1] / equity0) ** (1.0 / years) - 1.0 if eq.iloc[-1] > 0 else -1.0
    peak = eq.cummax()
    dd = float((eq / peak - 1.0).min())
    return {
        "cagr": float(cagr),
        "max_dd": dd,
        "final_equity": float(eq.iloc[-1]),
        "taken": taken,
        "skipped": skipped,
        "exposure": float(np.mean(invested_frac)) if invested_frac else 0.0,
        "equity": eq,
    }


def _price_on(closes, ticker, day):
    series = closes.get(ticker)
    if series is None or day not in series.index:
        return None
    px = float(series.loc[day])
    if not np.isfinite(px):
        return None
    return px


def _empty_port(equity0):
    return {
        "cagr": 0.0, "max_dd": 0.0, "final_equity": equity0,
        "taken": 0, "skipped": 0, "exposure": 0.0, "equity": pd.Series(dtype=float),
    }


def spy_buy_hold(spy: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, equity0: float, cost: float) -> dict:
    cal = spy.index[(spy.index >= start) & (spy.index <= end)]
    if len(cal) < 2:
        return {"cagr": 0.0, "max_dd": 0.0, "final_equity": equity0}
    entry = float(spy.loc[cal[0], "open"]) * (1.0 + cost)
    shares = equity0 / entry
    closes = spy.loc[cal, "close"]
    eq = shares * closes
    # Last mark is a liquidation at the close, after slippage.
    eq.iloc[-1] = shares * float(spy.loc[cal[-1], "close"]) * (1.0 - cost)
    years = max((cal[-1] - cal[0]).days / 365.25, 1 / 365.25)
    cagr = (eq.iloc[-1] / equity0) ** (1.0 / years) - 1.0
    dd = float((eq / eq.cummax() - 1.0).min())
    return {"cagr": float(cagr), "max_dd": dd, "final_equity": float(eq.iloc[-1])}


# ── Stats ────────────────────────────────────────────────────────────────────

def trade_stats(trades: list[dict]) -> dict:
    if not trades:
        return {
            "n": 0, "win_rate": None, "avg_win": None, "avg_loss": None,
            "profit_factor": None, "expectancy": None, "median": None,
            "t_stat": None, "avg_hold": None,
        }
    rets = np.array([t["ret"] for t in trades], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    pf = None
    if losses.sum() < 0:
        pf = float(wins.sum() / abs(losses.sum())) if len(wins) else 0.0
    elif len(losses) == 0 and len(wins):
        pf = None  # undefined, no losses
    std = float(rets.std(ddof=1)) if len(rets) > 1 else float("nan")
    t_stat = float(rets.mean() / (std / math.sqrt(len(rets)))) if std and np.isfinite(std) and std > 0 else None
    return {
        "n": int(len(rets)),
        "win_rate": float((rets > 0).mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": pf,
        "expectancy": float(rets.mean()),
        "median": float(np.median(rets)),
        "t_stat": t_stat,
        "avg_hold": float(np.mean([t["hold_days"] for t in trades])),
    }


def period_mask(signal_date: pd.Timestamp, period: str) -> bool:
    if period == "IS":
        return IS_START <= signal_date <= IS_END
    if period == "OOS":
        return signal_date >= OOS_START
    if period == "FULL":
        return signal_date >= IS_START
    raise ValueError(period)


# ── Self tests (no market data) ──────────────────────────────────────────────

def _bars_from(rows):
    idx = pd.bdate_range("2020-01-01", periods=len(rows))
    return pd.DataFrame(rows, index=idx)


def self_test():
    # Gap through the stop fills at the open, not at the stop.
    bars = _bars_from([
        {"open": 100, "high": 101, "low": 99, "close": 100, "volume": 1e6},
        {"open": 89, "high": 90, "low": 88, "close": 89, "volume": 1e6},
    ])
    tr = simulate_trade(bars, 0, {
        "cost": 0.0, "stop_mode": "pct", "stop_pct": 0.10,
        "target_mode": "pct", "target_pct": 0.30, "max_hold": 252,
    })
    assert tr["reason"] == "stop_gap" and abs(tr["exit_raw"] - 89) < 1e-9, tr
    assert abs(tr["ret"] - (89 / 100 - 1)) < 1e-9

    # Same bar hits stop and target: stop wins. Entry day range includes both.
    bars = _bars_from([
        {"open": 100, "high": 140, "low": 80, "close": 110, "volume": 1e6},
    ])
    tr = simulate_trade(bars, 0, {
        "cost": 0.0, "stop_mode": "pct", "stop_pct": 0.10,
        "target_mode": "pct", "target_pct": 0.30, "max_hold": 252,
    })
    assert tr["reason"] == "stop" and abs(tr["exit_raw"] - 90) < 1e-9, tr

    # Target hit cleanly.
    bars = _bars_from([
        {"open": 100, "high": 105, "low": 99, "close": 104, "volume": 1e6},
        {"open": 104, "high": 131, "low": 103, "close": 130, "volume": 1e6},
    ])
    tr = simulate_trade(bars, 0, {
        "cost": 0.0, "stop_mode": "pct", "stop_pct": 0.10,
        "target_mode": "pct", "target_pct": 0.30, "max_hold": 252,
    })
    assert tr["reason"] == "target" and abs(tr["exit_raw"] - 130) < 1e-9, tr

    # Trail updates after the close, so today's low is not stopped by today's high.
    bars = _bars_from([
        {"open": 100, "high": 110, "low": 99, "close": 108, "volume": 1e6},
        {"open": 98, "high": 99, "low": 97, "close": 97.5, "volume": 1e6},
    ])
    tr = simulate_trade(bars, 0, {
        "cost": 0.0, "stop_mode": "pct", "stop_pct": 0.10,
        "target_mode": "trail", "trail_pct": 0.10, "max_hold": 252,
    })
    # Day 1 raises the stop to 99 for day 2. Day 2 opens at 98, through the stop.
    assert tr["reason"] == "stop_gap" and abs(tr["exit_raw"] - 98) < 1e-9, tr

    # Costs reduce the return on a round trip that otherwise scratches.
    bars = _bars_from([
        {"open": 100, "high": 101, "low": 99, "close": 100, "volume": 1e6},
    ])
    tr = simulate_trade(bars, 0, {
        "cost": 0.0005, "stop_mode": "pct", "stop_pct": 0.10,
        "target_mode": "none", "max_hold": 1,
    })
    assert tr["reason"] == "time"
    assert tr["ret"] < 0

    # Quietness bonus is dead at or below +2%, matching the scanner.
    q = _quiet_score(np.array([-0.05, 0.0, 0.02, 0.05, 0.20]))
    assert q[0] == 100 and q[1] == 100 and q[2] == 100
    assert 0 < q[3] < 100 and q[4] == 0

    print("self-test ok")


# ── Universe and prices ──────────────────────────────────────────────────────

def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-backtest"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def load_universe() -> pd.DataFrame:
    html = _fetch("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
    sp = pd.read_html(BytesIO(html))[0]
    sp["symbol"] = sp["Symbol"].astype(str).str.replace(".", "-", regex=False)
    sp["date_added"] = pd.to_datetime(sp["Date added"], errors="coerce")
    sp["source"] = "spx"

    raw = _fetch("https://api.nasdaq.com/api/quote/list-type/nasdaq100")
    payload = json.loads(raw)
    rows = payload["data"]["data"]["rows"]
    ndx = pd.DataFrame({
        "symbol": [r["symbol"].replace(".", "-") for r in rows],
        "date_added": pd.NaT,
        "source": "ndx",
    })

    extra = pd.DataFrame({
        "symbol": ORB_WATCH + ["SPY"],
        "date_added": pd.NaT,
        "source": "extra",
    })
    all_rows = pd.concat([
        sp[["symbol", "date_added", "source"]],
        ndx[["symbol", "date_added", "source"]],
        extra,
    ], ignore_index=True)
    # Prefer the SPX row when a name is in both, so the date-added gate applies.
    all_rows = all_rows.sort_values("source").drop_duplicates("symbol", keep="last")
    # sort put 'spx' after 'ndx' and 'extra'? 
    # extra < ndx < spx alphabetically if we want spx last with keep='last'.
    # 'extra' < 'ndx' < 'spx'. sort ascending, keep last → spx wins. Good.
    return all_rows.sort_values("symbol").reset_index(drop=True)


def _raw_to_long(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])
    frames = []
    if isinstance(raw.columns, pd.MultiIndex):
        tickers = list(raw.columns.get_level_values(0).unique())
        for t in tickers:
            sub = raw[t].copy()
            frames.append(_one_frame(sub, t))
    else:
        frames.append(_one_frame(raw, "UNKNOWN"))
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])
    return pd.concat(frames, ignore_index=True)


def _one_frame(sub: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    cols = {c.lower(): c for c in sub.columns}
    need = ["open", "high", "low", "close", "volume"]
    if any(c not in cols for c in need):
        return None
    out = pd.DataFrame({
        "date": pd.to_datetime(sub.index),
        "ticker": ticker,
        "open": pd.to_numeric(sub[cols["open"]], errors="coerce"),
        "high": pd.to_numeric(sub[cols["high"]], errors="coerce"),
        "low": pd.to_numeric(sub[cols["low"]], errors="coerce"),
        "close": pd.to_numeric(sub[cols["close"]], errors="coerce"),
        "volume": pd.to_numeric(sub[cols["volume"]], errors="coerce"),
    })
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    return out


def download_prices(tickers: list[str]) -> pd.DataFrame:
    import yfinance as yf

    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / "prices.parquet"
    have = pd.DataFrame()
    if cache.exists():
        have = pd.read_parquet(cache)
        got = set(have["ticker"].unique())
        tickers = [t for t in tickers if t not in got]
        print(f"[prices] cache has {len(got)} tickers, {len(tickers)} still to fetch")
        if not tickers:
            return have
    frames = [have] if not have.empty else []
    for i in range(0, len(tickers), 40):
        batch = tickers[i:i + 40]
        print(f"[prices] {i + 1}-{i + len(batch)} / {len(tickers)}  {batch[0]}...", flush=True)
        part = pd.DataFrame()
        try:
            raw = yf.download(
                batch, start=START, auto_adjust=True, group_by="ticker",
                threads=True, progress=False,
            )
            part = _raw_to_long(raw)
            if len(batch) == 1 and not part.empty and (part["ticker"] == "UNKNOWN").all():
                part["ticker"] = batch[0]
        except Exception as exc:
            print(f"[prices] batch failed ({exc}); retrying one by one", flush=True)
            bits = []
            for t in batch:
                try:
                    raw = yf.download(
                        t, start=START, auto_adjust=True, progress=False, threads=False,
                    )
                    one = _one_frame(raw, t)
                    if one is not None:
                        bits.append(one)
                except Exception as exc2:
                    print(f"[prices] {t} failed: {exc2}", flush=True)
            if bits:
                part = pd.concat(bits, ignore_index=True)
        if part is not None and not part.empty:
            part["date"] = pd.to_datetime(part["date"]).dt.tz_localize(None).dt.normalize()
            frames.append(part)
            snapshot = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "ticker"])
            snapshot.to_parquet(cache, index=False)
            print(f"[prices] checkpoint {snapshot['ticker'].nunique()} tickers", flush=True)
        time.sleep(0.4)
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])
    new = pd.concat(frames, ignore_index=True)
    new["date"] = pd.to_datetime(new["date"]).dt.tz_localize(None).dt.normalize()
    new = new.drop_duplicates(["date", "ticker"]).sort_values(["ticker", "date"])
    new.to_parquet(cache, index=False)
    print(f"[prices] {new['ticker'].nunique()} tickers, {len(new):,} rows")
    return new


def build_features(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    spy = prices[prices["ticker"] == "SPY"].set_index("date").sort_index()
    spy = spy[~spy.index.duplicated(keep="last")]
    spy_close = spy["close"]
    out = {}
    tickers = [t for t in prices["ticker"].unique() if t not in ("SPY", "^VIX")]
    for n, ticker in enumerate(tickers, 1):
        df = prices[prices["ticker"] == ticker].set_index("date").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        if len(df) < 260:
            continue
        c = df["close"]
        h = df["high"]
        l = df["low"]
        prev = c.shift(1)
        tr = pd.concat([(h - l), (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
        spy_al = spy_close.reindex(df.index).ffill()
        feat = pd.DataFrame(index=df.index)
        feat["open"] = df["open"]
        feat["high"] = h
        feat["low"] = l
        feat["close"] = c
        feat["volume"] = df["volume"]
        feat["ma50"] = c.rolling(50).mean()
        feat["ma200"] = c.rolling(200).mean()
        feat["ma_spread"] = (feat["ma50"] - feat["ma200"]) / feat["ma200"]
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        feat["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
        feat["ret4"] = c / c.shift(20) - 1
        feat["ret126"] = c / c.shift(126) - 1
        feat["ret252"] = c / c.shift(252) - 1
        feat["rs6"] = feat["ret126"] - (spy_al / spy_al.shift(126) - 1)
        feat["rs1"] = feat["ret252"] - (spy_al / spy_al.shift(252) - 1)
        feat["atr14"] = tr.rolling(14).mean()
        feat["atr_comp"] = tr.rolling(10).mean() / tr.shift(10).rolling(20).mean()
        sma = c.rolling(20).mean()
        sigma = c.rolling(20).std()
        feat["bb_width"] = (4.0 * sigma) / sma * 100.0
        feat["bb_pct"] = feat["bb_width"].rolling(126, min_periods=60).rank(pct=True)
        feat["vol50"] = df["volume"].rolling(50).mean()
        feat["high20"] = h.rolling(20).max()
        out[ticker] = feat
        if n % 100 == 0:
            print(f"[features] {n}/{len(tickers)}")
    print(f"[features] {len(out)} tickers with enough history")
    return out, spy


def weekly_panel(features: dict[str, pd.DataFrame], spy: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    meta = universe.set_index("symbol")
    spy_above_200 = spy["close"] > spy["close"].rolling(200).mean()
    spy_above_50 = spy["close"] > spy["close"].rolling(50).mean()
    pieces = []
    for ticker, feat in features.items():
        f = feat.copy()
        f = f[np.isfinite(f["close"]) & np.isfinite(f["open"])]
        if f.empty:
            continue
        f["week"] = f.index.to_period("W-FRI")
        last = f.groupby("week", sort=True).tail(1).copy()
        last["ticker"] = ticker
        pieces.append(last)
    panel = pd.concat(pieces)
    panel.index.name = "date"
    panel = panel.reset_index()
    parts = component_scores(panel)
    panel["score_pub"] = combine(parts, PUBLISHED)
    panel["score_eq"] = combine(parts, EQUAL)
    bb_parts = dict(parts)
    bb_parts["atr"] = parts["bb"]
    panel["score_bb"] = combine(bb_parts, PUBLISHED)
    panel["spy_above_200"] = panel["date"].map(spy_above_200)
    panel["spy_above_50"] = panel["date"].map(spy_above_50)
    added = meta["date_added"]
    source = meta["source"]
    panel["date_added"] = panel["ticker"].map(added)
    panel["source"] = panel["ticker"].map(source)
    # SPX names (including those also in NDX) must already be in the index.
    # NDX-only names have no free point-in-time membership; they are current members.
    is_spx = panel["source"].eq("spx")
    panel["eligible_universe"] = (~is_spx) | panel["date_added"].isna() | (panel["date"] >= panel["date_added"])
    return panel


def _hard_filters(df: pd.DataFrame, loose: bool = False) -> pd.Series:
    """Live scanner hard filters. Loose mode is only the momentum/median baseline:
    liquid, in an uptrend, no RSI or 'not already running' gate."""
    mask = (
        df["eligible_universe"].fillna(False)
        & (df["close"] >= 15)
        & (df["vol50"] >= 500_000)
        & (df["close"] > df["ma200"])
        & (df["ma50"] > df["ma200"])
        & np.isfinite(df["rs6"])
        & np.isfinite(df["ma_spread"])
    )
    if loose:
        return mask
    return (
        mask
        & np.isfinite(df["rsi"])
        & (df["rsi"] < 68)
        & np.isfinite(df["ret4"])
        & (df["ret4"] <= 0.15)
        & np.isfinite(df["atr_comp"])
    )


def select_signals(panel: pd.DataFrame, variant: dict) -> pd.DataFrame:
    df = panel[_hard_filters(panel, loose=bool(variant.get("loose")))].copy()
    if variant.get("rs_floor", True):
        df = df[df["rs6"] >= MIN_RS6]
    if variant.get("rs_ceiling", False):
        df = df[df["rs6"] <= MAX_RS6]
    if variant.get("regime") == "200":
        df = df[df["spy_above_200"].fillna(False)]
    elif variant.get("regime") == "50_200":
        df = df[df["spy_above_200"].fillna(False) & df["spy_above_50"].fillna(False)]

    score_col = variant["score_col"]
    df = df[np.isfinite(df[score_col])]
    if variant.get("min_score", True):
        df = df[df[score_col] >= MIN_SCORE]

    if variant.get("picker") == "momentum":
        df = df.sort_values(["date", "rs6"], ascending=[True, False])
    elif variant.get("picker") == "median":
        df["rank"] = df.groupby("date")["rs6"].rank(method="first")
        df["n"] = df.groupby("date")["rs6"].transform("size")
        df["dist"] = (df["rank"] - (df["n"] + 1) / 2).abs()
        df = df.sort_values(["date", "dist"])
    else:
        df = df.sort_values(["date", score_col], ascending=[True, False])

    top_k = int(variant.get("top_k", 1))
    picked = df.groupby("date", sort=True).head(top_k).copy()
    picked["score"] = picked[score_col]
    return picked


def materialize_trades(signals: pd.DataFrame, features: dict[str, pd.DataFrame], spec: dict) -> list[dict]:
    trades = []
    for row in signals.itertuples(index=False):
        bars = features.get(row.ticker)
        if bars is None or row.date not in bars.index:
            continue
        signal_i = bars.index.get_loc(row.date)
        if isinstance(signal_i, slice) or not isinstance(signal_i, (int, np.integer)):
            continue
        signal_i = int(signal_i)
        if spec.get("entry") == "breakout":
            entry_i = find_breakout_entry(bars, signal_i, float(row.high20))
            if entry_i is None:
                continue
        elif spec.get("entry") == "same_close":
            if signal_i + 1 >= len(bars):
                continue
            entry_i = signal_i + 1
        else:
            if signal_i + 1 >= len(bars):
                continue
            entry_i = signal_i + 1
        # Skip halted names whose next print is more than a week away.
        gap_days = (bars.index[entry_i] - bars.index[signal_i]).days
        if gap_days > 7:
            continue
        trade_spec = dict(spec)
        if spec.get("entry") == "same_close":
            trade_spec["entry_raw"] = float(row.close)
        else:
            trade_spec["entry_raw"] = None
        trade_spec["atr"] = float(row.atr14) if np.isfinite(row.atr14) else None
        result = simulate_trade(bars, entry_i, trade_spec)
        if result is None:
            continue
        result["ticker"] = row.ticker
        result["signal_date"] = pd.Timestamp(row.date)
        result["score"] = float(row.score)
        result["rs6"] = float(row.rs6)
        trades.append(result)
    return trades


# ── Variants (pre-specified) ─────────────────────────────────────────────────

def variant_list() -> list[dict]:
    """Selection rules. Exit rules live in EXIT_SPECS so each pair is explicit."""
    base = {"score_col": "score_pub", "rs_floor": True, "rs_ceiling": False, "min_score": True,
            "regime": None, "picker": "score", "top_k": 1}
    return [
        {**base, "name": "published"},
        {**base, "name": "rs_ceiling", "rs_ceiling": True},
        {**base, "name": "no_rs_floor", "rs_floor": False},
        {**base, "name": "equal_weights", "score_col": "score_eq"},
        {**base, "name": "bb_squeeze", "score_col": "score_bb"},
        {**base, "name": "regime_200", "regime": "200"},
        {**base, "name": "regime_50_200", "regime": "50_200"},
        {**base, "name": "top3", "top_k": 3},
        {**base, "name": "top6", "top_k": 6},
        {**base, "name": "momentum", "picker": "momentum", "rs_floor": False, "min_score": False, "loose": True},
        {**base, "name": "median_stock", "picker": "median", "rs_floor": False, "min_score": False, "loose": True},
    ]


def exit_specs() -> list[dict]:
    common = {"cost": COST, "max_hold": 252}
    return [
        {**common, "name": "stop10_tgt30", "entry": "next_open", "stop_mode": "pct", "stop_pct": 0.10,
         "target_mode": "pct", "target_pct": 0.30},
        {**common, "name": "stop10_notarget", "entry": "next_open", "stop_mode": "pct", "stop_pct": 0.10,
         "target_mode": "none"},
        {**common, "name": "trail10", "entry": "next_open", "stop_mode": "pct", "stop_pct": 0.10,
         "target_mode": "trail", "trail_pct": 0.10},
        {**common, "name": "atr2_tgt30", "entry": "next_open", "stop_mode": "atr", "atr_mult": 2.0,
         "target_mode": "pct", "target_pct": 0.30},
        {**common, "name": "atr3_tgt30", "entry": "next_open", "stop_mode": "atr", "atr_mult": 3.0,
         "target_mode": "pct", "target_pct": 0.30},
        {**common, "name": "breakout_stop10_tgt30", "entry": "breakout", "stop_mode": "pct", "stop_pct": 0.10,
         "target_mode": "pct", "target_pct": 0.30},
        # Diagnostics, not adoption candidates.
        {**common, "name": "biased_same_close", "entry": "same_close", "stop_mode": "pct", "stop_pct": 0.10,
         "target_mode": "pct", "target_pct": 0.30, "cost": 0.0, "diagnostic": True},
        {**common, "name": "no_cost", "entry": "next_open", "stop_mode": "pct", "stop_pct": 0.10,
         "target_mode": "pct", "target_pct": 0.30, "cost": 0.0, "diagnostic": True},
        {**common, "name": "cost10bps", "entry": "next_open", "stop_mode": "pct", "stop_pct": 0.10,
         "target_mode": "pct", "target_pct": 0.30, "cost": 0.0010, "diagnostic": True},
    ]


# Exit variants are only crossed with the published selector, plus the
# momentum baseline on the published exit, to limit the search. Selection
# variants use the published 10% / 30% / next-open exit.
ADOPT_EXITS = {
    "stop10_notarget", "trail10", "atr2_tgt30", "atr3_tgt30", "breakout_stop10_tgt30",
}
ADOPT_SELECT = {
    "rs_ceiling", "no_rs_floor", "equal_weights", "bb_squeeze",
    "regime_200", "regime_50_200", "top3", "top6",
}


def _better(stats, base, port, base_port) -> tuple[bool, str]:
    if stats["n"] < 25 or stats["expectancy"] is None or base["expectancy"] is None:
        return False, f"n={stats['n']} or missing expectancy"
    if stats["expectancy"] < base["expectancy"] + 0.01:
        return False, f"expectancy {stats['expectancy']:+.3%} vs base {base['expectancy']:+.3%}"
    if stats["profit_factor"] is None or base["profit_factor"] is None:
        return False, "profit factor undefined"
    if stats["profit_factor"] <= base["profit_factor"]:
        return False, f"PF {stats['profit_factor']:.2f} vs base {base['profit_factor']:.2f}"
    if port["max_dd"] < base_port["max_dd"] - 0.05:
        return False, f"DD {port['max_dd']:.1%} vs base {base_port['max_dd']:.1%}"
    return True, "passes"


# ── Gap / ORB study on daily bars ────────────────────────────────────────────

def gap_study(prices: pd.DataFrame) -> dict:
    """Stock open-to-close after a 3-12% up gap. This is not an option backtest."""
    vix = prices[prices["ticker"] == "^VIX"]
    # ^VIX may have been stored under that ticker. If missing, caller downloads it.
    px = prices[prices["ticker"] != "^VIX"].copy()
    wide = {}
    for t, g in px.groupby("ticker"):
        g = g.sort_values("date")
        if len(g) < 60:
            continue
        prev = g["close"].shift(1)
        gap = g["open"] / prev - 1
        oc = g["close"] / g["open"] - 1
        part = pd.DataFrame({
            "date": g["date"].to_numpy(),
            "ticker": t,
            "gap": gap.to_numpy(),
            "oc": oc.to_numpy(),
            "close": g["close"].to_numpy(),
            "vol": g["volume"].to_numpy(),
        })
        wide[t] = part
    all_rows = pd.concat(wide.values(), ignore_index=True)
    all_rows = all_rows[np.isfinite(all_rows["gap"]) & np.isfinite(all_rows["oc"])]
    all_rows["date"] = pd.to_datetime(all_rows["date"])
    vol_ok = all_rows.groupby("ticker")["vol"].transform(lambda s: s.rolling(20, min_periods=10).mean().shift(1))
    liquid = (all_rows["close"] >= 20) & (vol_ok >= 1_000_000)
    gaps = all_rows[liquid & (all_rows["gap"] >= 0.03) & (all_rows["gap"] <= 0.12)].copy()
    gaps["monday"] = gaps["date"].dt.day_of_week.eq(0)
    if not vix.empty:
        vix_s = vix.sort_values("date").set_index("date")["close"]
        # Prior session VIX: shift the series then map.
        vix_prev = vix_s.shift(1)
        gaps["vix"] = gaps["date"].map(vix_prev)
    else:
        gaps["vix"] = np.nan
    gaps["vix_band"] = gaps["vix"].between(15, 25)

    def summarize(df):
        if df.empty:
            return {"n": 0}
        r = df["oc"].to_numpy()
        std = float(np.std(r, ddof=1)) if len(r) > 1 else float("nan")
        t_stat = float(r.mean() / (std / math.sqrt(len(r)))) if std and np.isfinite(std) and std > 0 else None
        return {
            "n": int(len(r)),
            "mean_open_to_close": float(r.mean()),
            "median_open_to_close": float(np.median(r)),
            "win_rate_close_above_open": float((r > 0).mean()),
            "t_stat": t_stat,
        }

    def split(df):
        return {
            "IS": summarize(df[(df["date"] >= IS_START) & (df["date"] <= IS_END)]),
            "OOS": summarize(df[df["date"] >= OOS_START]),
        }

    watch = gaps[gaps["ticker"].isin(ORB_WATCH)]
    return {
        "note": (
            "Daily open-to-close on 3-12% up gaps for liquid current index names. "
            "No option quotes, no theta, no spread. A positive stock drift this small "
            "does not establish a 0DTE long-premium edge."
        ),
        "all_gaps": split(gaps),
        "not_monday": split(gaps[~gaps["monday"]]),
        "vix_15_25": split(gaps[gaps["vix_band"].fillna(False)]),
        "not_monday_and_vix": split(gaps[(~gaps["monday"]) & gaps["vix_band"].fillna(False)]),
        "watchlist_5": split(watch),
        "watchlist_5_filters": split(watch[(~watch["monday"]) & watch["vix_band"].fillna(False)]),
    }


# ── Driver ───────────────────────────────────────────────────────────────────

def fmt_pct(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x * 100:+.2f}%"


def fmt_num(x, digits=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def run():
    self_test()
    universe = load_universe()
    tickers = sorted(set(universe["symbol"]).union({"SPY", "^VIX"}))
    print(f"[universe] {len(universe)} names ({(universe.source == 'spx').sum()} SPX rows, "
          f"{(universe.source == 'ndx').sum()} NDX-only)")
    prices = download_prices(tickers)
    features, spy = build_features(prices)
    panel = weekly_panel(features, spy, universe)
    panel = panel[panel["date"] >= IS_START - pd.Timedelta(days=7)]
    print(f"[panel] {len(panel):,} week-end rows, {panel['ticker'].nunique()} tickers, "
          f"{panel['date'].nunique()} weeks")

    closes = {t: f["close"] for t, f in features.items()}
    closes["SPY"] = spy["close"]
    calendar = spy.index.sort_values()

    results = []
    trade_cache = {}

    selectors = {v["name"]: v for v in variant_list()}
    exits = {e["name"]: e for e in exit_specs()}

    jobs = []
    # Published selector x every exit (includes diagnostics).
    for exit_name in exits:
        jobs.append(("published", exit_name))
    # Other selectors x the live exit only.
    for sel_name in selectors:
        if sel_name == "published":
            continue
        jobs.append((sel_name, "stop10_tgt30"))
    # Momentum baseline also on trail and no-target, so "let winners run" has a control.
    jobs.append(("momentum", "stop10_notarget"))
    jobs.append(("momentum", "trail10"))

    for sel_name, exit_name in jobs:
        key = f"{sel_name}__{exit_name}"
        print(f"[sim] {key}")
        signals = select_signals(panel, selectors[sel_name])
        trades = materialize_trades(signals, features, exits[exit_name])
        trade_cache[key] = trades
        max_pos = 6
        if sel_name == "top3":
            max_pos = 3
        elif sel_name == "top6":
            max_pos = 6
        elif sel_name == "published" and exit_name == "stop10_tgt30":
            max_pos = MAX_POS_DEFAULT
        row = {"name": key, "selector": sel_name, "exit": exit_name,
               "diagnostic": bool(exits[exit_name].get("diagnostic", False))}
        for period, start, end in (
            ("IS", IS_START, IS_END),
            ("OOS", OOS_START, calendar.max()),
            ("FULL", IS_START, calendar.max()),
        ):
            subset = [t for t in trades if period_mask(t["signal_date"], period if period != "FULL" else "FULL")]
            if period == "IS":
                subset = [t for t in trades if IS_START <= t["signal_date"] <= IS_END]
            elif period == "OOS":
                subset = [t for t in trades if t["signal_date"] >= OOS_START]
            else:
                subset = [t for t in trades if t["signal_date"] >= IS_START]
            stats = trade_stats(subset)
            port = run_portfolio(
                subset, calendar, closes, start, end, ACCOUNT, RISK_DEFAULT, max_pos, exits[exit_name]["cost"],
            )
            port_out = {k: v for k, v in port.items() if k != "equity"}
            row[period] = {"trades": stats, "portfolio_1pct": port_out}
            if key == "published__stop10_tgt30":
                port2 = run_portfolio(
                    subset, calendar, closes, start, end, ACCOUNT, 0.02, 1, exits[exit_name]["cost"],
                )
                row[period]["portfolio_2pct_one_slot"] = {k: v for k, v in port2.items() if k != "equity"}
                port1 = run_portfolio(
                    subset, calendar, closes, start, end, ACCOUNT, 0.01, 1, exits[exit_name]["cost"],
                )
                row[period]["portfolio_1pct_one_slot"] = {k: v for k, v in port1.items() if k != "equity"}
        results.append(row)

    # SPY buy and hold over the same windows.
    spy_stats = {}
    for period, start, end in (
        ("IS", IS_START, IS_END),
        ("OOS", OOS_START, calendar.max()),
        ("FULL", IS_START, calendar.max()),
    ):
        spy_stats[period] = spy_buy_hold(spy, start, end, ACCOUNT, COST)

    by_name = {r["name"]: r for r in results}
    base = by_name["published__stop10_tgt30"]
    mom = by_name["momentum__stop10_tgt30"]
    decisions = []
    for row in results:
        if row["diagnostic"] or row["name"] == "published__stop10_tgt30":
            continue
        if row["selector"] not in ADOPT_SELECT | {"published", "momentum"} and row["exit"] not in ADOPT_EXITS:
            continue
        # Only the pre-specified adoption set.
        adopt_ok = (
            (row["selector"] == "published" and row["exit"] in ADOPT_EXITS)
            or (row["exit"] == "stop10_tgt30" and row["selector"] in ADOPT_SELECT)
        )
        if not adopt_ok:
            continue
        reasons = []
        ok = True
        for period in ("IS", "OOS"):
            passed, why = _better(
                row[period]["trades"], base[period]["trades"],
                row[period]["portfolio_1pct"], base[period]["portfolio_1pct"],
            )
            reasons.append(f"{period}: {why}")
            ok = ok and passed
        oos = row["OOS"]["trades"]
        beats_spy = row["OOS"]["portfolio_1pct"]["cagr"] > spy_stats["OOS"]["cagr"]
        beats_mom = (
            oos["expectancy"] is not None
            and mom["OOS"]["trades"]["expectancy"] is not None
            and oos["expectancy"] > mom["OOS"]["trades"]["expectancy"]
        )
        decisions.append({
            "name": row["name"],
            "passes_both_periods": ok,
            "beats_spy_oos_cagr": bool(beats_spy),
            "beats_momentum_oos_expectancy": bool(beats_mom),
            "reasons": reasons,
        })

    # Concentration of the published full-sample book.
    pub_trades = [t for t in trade_cache["published__stop10_tgt30"] if t["signal_date"] >= IS_START]
    conc = _concentration(pub_trades)

    gap = gap_study(prices)

    # Compact trade log for the published rule.
    OUT_DIR.mkdir(exist_ok=True)
    log_rows = []
    for t in trade_cache["published__stop10_tgt30"]:
        if t["signal_date"] < IS_START:
            continue
        log_rows.append({
            "signal_date": str(pd.Timestamp(t["signal_date"]).date()),
            "entry_date": str(pd.Timestamp(t["entry_date"]).date()),
            "exit_date": str(pd.Timestamp(t["exit_date"]).date()),
            "ticker": t["ticker"],
            "ret": round(t["ret"], 4),
            "reason": t["reason"],
            "hold_days": t["hold_days"],
            "rs6": round(t["rs6"], 3),
            "score": round(t["score"], 1),
            "period": "IS" if t["signal_date"] <= IS_END else "OOS",
        })
    pd.DataFrame(log_rows).to_csv(OUT_DIR / "published_trades.csv", index=False)

    payload = {
        "generated": time.strftime("%Y-%m-%d"),
        "cost_per_side": COST,
        "account": ACCOUNT,
        "risk": RISK_DEFAULT,
        "max_positions_default": MAX_POS_DEFAULT,
        "universe_note": (
            "Current S&P 500 (eligible only on/after Wikipedia date-added) plus current "
            "Nasdaq-100 (no free point-in-time membership). Removed index members are absent. "
            "Survivorship bias remains and inflates every result below."
        ),
        "prices_note": "Split- and dividend-adjusted OHLC from yfinance. Percentage stops are on that series.",
        "spy": spy_stats,
        "variants": _strip(results),
        "decisions": decisions,
        "concentration_published": conc,
        "gap_study": gap,
        "n_weeks": int(panel["date"].nunique()),
        "n_tickers_featured": int(len(features)),
    }
    out = OUT_DIR / "metrics.json"
    out.write_text(json.dumps(payload, indent=2, default=_json_default))
    print(f"[wrote] {out}")
    _print_summary(payload)
    return payload


def _concentration(trades: list[dict]) -> dict:
    if not trades:
        return {}
    df = pd.DataFrame(trades)
    # Sum of simple returns, not compounded. Shows who the average depends on.
    by = df.groupby("ticker")["ret"].sum().sort_values(ascending=False)
    total = float(by.sum())
    top5 = by.head(5)
    return {
        "n": int(len(df)),
        "tickers": int(by.size),
        "sum_of_trade_returns": total,
        "top5": {k: float(v) for k, v in top5.items()},
        "top5_share_of_sum": float(top5.sum() / total) if total != 0 else None,
        "winners_share": float(by[by > 0].sum() / total) if total != 0 else None,
    }


def _strip(results):
    out = []
    for row in results:
        clean = {k: v for k, v in row.items()}
        out.append(clean)
    return out


def _json_default(obj):
    if isinstance(obj, (np.floating,)):
        if not np.isfinite(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return str(obj)


def _print_summary(payload):
    print("\n=== SPY buy and hold ===")
    for period, row in payload["spy"].items():
        print(f"  {period:4} CAGR {fmt_pct(row['cagr'])}  maxDD {fmt_pct(row['max_dd'])}  "
              f"final ${row['final_equity']:.0f}")
    print("\n=== Variants (trade expectancy / PF / n / port CAGR / maxDD) ===")
    for row in payload["variants"]:
        print(f"\n{row['name']}")
        for period in ("IS", "OOS"):
            tr = row[period]["trades"]
            po = row[period]["portfolio_1pct"]
            print(
                f"  {period:4} n={tr['n']:4}  win {fmt_pct(tr['win_rate'])}  "
                f"avgW {fmt_pct(tr['avg_win'])}  avgL {fmt_pct(tr['avg_loss'])}  "
                f"PF {fmt_num(tr['profit_factor'])}  EV {fmt_pct(tr['expectancy'])}  "
                f"t {fmt_num(tr['t_stat'])}  CAGR {fmt_pct(po['cagr'])}  "
                f"DD {fmt_pct(po['max_dd'])}  taken {po['taken']}"
            )
    print("\n=== Adoption rule ===")
    for d in payload["decisions"]:
        flag = "PASS" if d["passes_both_periods"] else "reject"
        print(f"  {flag:6} {d['name']}  spy={d['beats_spy_oos_cagr']} mom={d['beats_momentum_oos_expectancy']}")
        for reason in d["reasons"]:
            print(f"         {reason}")
    print("\n=== Concentration (published, sum of trade returns) ===")
    print(json.dumps(payload["concentration_published"], indent=2))
    print("\n=== Gap study OOS ===")
    for name, splits in payload["gap_study"].items():
        if name == "note":
            continue
        oos = splits.get("OOS", {})
        print(f"  {name:24} n={oos.get('n')} mean={fmt_pct(oos.get('mean_open_to_close'))} "
              f"win={fmt_pct(oos.get('win_rate_close_above_open'))} t={fmt_num(oos.get('t_stat'))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    run()


if __name__ == "__main__":
    main()
