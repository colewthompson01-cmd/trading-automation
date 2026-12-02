"""Fat-tail book. Next open, a wide stop, no profit target, 1.5% risk.

The signal is the previous week's last close. A gap through the stop fills
at the open. Cash earns the T-bill rate. Tax follows the sleeve study.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research.early_preregister import (
    COST_SPY,
    COST_STOCK,
    MAX_NAMES,
    MAX_STOP_PCT,
    MAX_WEIGHT,
    MIN_POSITION,
    PCT_TRAIL,
    RISK_FRAC,
    SLEEVE,
)
from research.simulate import _Books, settle_tax
from research.simulate import TaxPolicy


@dataclass
class ETrade:
    ticker: str
    entry: pd.Timestamp
    exit: pd.Timestamp
    ret: float
    pnl: float
    spy_ret: float
    hold_days: int
    reason: str
    mfe: float
    still_open: bool


@dataclass
class EResult:
    equity: pd.Series
    mtm: float
    liq: float
    trades: list[ETrade]
    tax_paid: float
    avg_names: float
    time_in: float
    interest: float


@dataclass
class _Pos:
    j: int
    ticker: str
    shares: float
    entry_i: int
    entry_date: pd.Timestamp
    entry_fill: float
    entry_raw: float
    initial_stop: float
    stop: float
    high_water: float
    weeks: int = 0
    last_close: float = np.nan
    spy_entry: float = np.nan


def risk_shares(
    equity: float,
    entry_raw: float,
    stop_pct: float,
    cash: float,
    cost: float = COST_STOCK,
    risk: float = RISK_FRAC,
    max_weight: float = MAX_WEIGHT,
    min_position: float = MIN_POSITION,
) -> float:
    """Shares so a stop-out loses `risk` of equity, capped by weight and cash."""
    if not np.isfinite(equity) or equity <= 0:
        return 0.0
    if not np.isfinite(entry_raw) or entry_raw <= 0:
        return 0.0
    if not np.isfinite(stop_pct) or stop_pct <= 0 or stop_pct > MAX_STOP_PCT:
        return 0.0
    if not np.isfinite(cash) or cash <= 0:
        return 0.0
    unit = entry_raw * (1.0 + cost)
    shares = (equity * risk) / (entry_raw * stop_pct)
    shares = min(shares, (equity * max_weight) / unit, cash * 0.999 / unit)
    if shares * entry_raw < min_position:
        return 0.0
    return float(shares)


def stop_fill(op: float, lo: float, stop: float):
    """Resting stop. A gap through it fills at the open. None keeps the trade."""
    if not np.isfinite(op) or op <= 0 or not np.isfinite(stop):
        return None
    if op <= stop:
        return float(op), "gap"
    if np.isfinite(lo) and lo <= stop:
        return float(stop), "stop"
    return None


def plan_entries(
    dates: pd.DatetimeIndex,
    week_end: np.ndarray,
    signal: np.ndarray,
    rs: np.ndarray,
    stop_pct: np.ndarray,
    tickers: list[str],
    i0: int,
    i1: int,
    signal_start: pd.Timestamp,
    signal_end: pd.Timestamp,
) -> dict[int, list[tuple[int, float]]]:
    """Map each entry session to ranked (column, stop distance) pairs.

    The decision is the week-end close. The entry session is the next open.
    """
    out: dict[int, list[tuple[int, float]]] = {}
    n = len(dates)
    for w in np.flatnonzero(week_end):
        w = int(w)
        if dates[w] < signal_start or dates[w] > signal_end:
            continue
        entry = w + 1
        if entry < i0 or entry > i1 or entry >= n:
            continue
        cols = np.flatnonzero(signal[w])
        if len(cols) == 0:
            continue
        ranked = sorted(
            cols.tolist(),
            key=lambda j: (
                -(float(rs[w, j]) if np.isfinite(rs[w, j]) else -1e9),
                tickers[j],
            ),
        )
        picks = []
        for j in ranked:
            sp = float(stop_pct[w, j])
            if not np.isfinite(sp) or sp <= 0 or sp > MAX_STOP_PCT:
                continue
            picks.append((int(j), sp))
        if picks:
            out[entry] = picks
    return out


def _reason(kind: str, pos: _Pos, exit_mode: str) -> str:
    trailed = pos.stop > pos.initial_stop + 1e-8
    if not trailed:
        base = "stop"
    elif exit_mode == "pct":
        base = "trail"
    else:
        base = "ma"
    return f"{base}_gap" if kind == "gap" else base


def simulate(
    dates: pd.DatetimeIndex,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    entries: dict[int, list[tuple[int, float]]],
    ma10: np.ndarray,
    week_end: np.ndarray,
    rf: np.ndarray,
    spy_close: np.ndarray,
    tickers: list[str],
    i0: int,
    i1: int,
    exit_mode: str,
    policy: TaxPolicy,
    equity0: float = SLEEVE,
    cost: float = COST_STOCK,
    sizing: str = "risk",
) -> EResult:
    """exit_mode is 'ma', 'pct', or 'hold'. 'hold' never stops out.

    sizing 'risk' uses the 1.5% stop budget. sizing 'all' puts the cash in
    the entry, which is how the SPY comparison is bought.
    """
    cash = float(equity0)
    liq = float(equity0)
    pos: dict[int, _Pos] = {}
    books = _Books()
    trades: list[ETrade] = []
    curve = np.full(i1 - i0 + 1, np.nan)
    held_counts = []
    invested = []

    def mark_to(px: np.ndarray, i: int) -> float:
        val = cash
        for p in pos.values():
            price = px[i, p.j]
            if p.shares > 0 and np.isfinite(price) and price > 0:
                val += p.shares * float(price)
            elif p.shares > 0 and np.isfinite(p.last_close):
                val += p.shares * float(p.last_close)
        return val

    def close_pos(p: _Pos, qty: float, raw_px: float, i: int, reason: str, apply_cost: bool) -> None:
        nonlocal cash
        qty = min(qty, p.shares)
        if qty <= 0 or not np.isfinite(raw_px) or raw_px <= 0:
            return
        fill = float(raw_px) * (1.0 - cost) if apply_cost else float(raw_px)
        gain = qty * (fill - p.entry_fill)
        if (dates[i] - p.entry_date).days > policy.lt_days:
            books.lt += gain
        else:
            books.st += gain
        cash += qty * fill
        p.shares -= qty
        spy_exit = float(spy_close[i]) if np.isfinite(spy_close[i]) else np.nan
        spy_ret = (
            spy_exit / p.spy_entry - 1.0
            if np.isfinite(p.spy_entry) and p.spy_entry > 0 and np.isfinite(spy_exit)
            else np.nan
        )
        mfe = p.high_water / p.entry_raw - 1.0 if p.entry_raw > 0 else np.nan
        done = p.shares <= 1e-8
        trades.append(ETrade(
            p.ticker, p.entry_date, dates[i],
            fill / p.entry_fill - 1.0 if p.entry_fill > 0 else np.nan,
            qty * (fill - p.entry_fill),
            float(spy_ret) if np.isfinite(spy_ret) else float("nan"),
            int((dates[i] - p.entry_date).days),
            reason,
            float(mfe) if np.isfinite(mfe) else float("nan"),
            still_open=not apply_cost and done,
        ))
        if done:
            p.shares = 0.0

    def pay_tax(i: int) -> None:
        nonlocal cash
        if not policy.enabled:
            return
        tax = settle_tax(books, policy)
        cash -= tax
        if cash >= -1e-8:
            cash = max(cash, 0.0)
            return
        need = -cash
        equity = mark_to(close, i)
        if equity <= 0:
            return
        for p in list(pos.values()):
            if p.shares <= 0:
                continue
            price = close[i, p.j]
            if not np.isfinite(price) or price <= 0:
                price = p.last_close
            if not np.isfinite(price) or price <= 0:
                continue
            frac = (p.shares * float(price)) / equity
            qty = min(p.shares, (need * frac) / float(price))
            if qty > 0:
                close_pos(p, qty, float(price), i, "tax", True)
        cash = max(cash, 0.0)

    for i in range(i0, i1 + 1):
        if i > i0 and cash > 0 and np.isfinite(rf[i - 1]) and rf[i - 1] > 0:
            interest = cash * float(rf[i - 1])
            cash += interest
            books.interest += interest

        # Stops on positions already held. The trail uses the prior high or
        # the prior week's average, never today's high.
        for j, p in list(pos.items()):
            if p.shares <= 0:
                continue
            if exit_mode == "pct":
                p.stop = max(p.initial_stop, p.high_water * (1.0 - PCT_TRAIL))
            op = open_[i, p.j]
            lo = low[i, p.j]
            if exit_mode == "hold":
                hit = None
            elif not np.isfinite(op) or op <= 0:
                if np.isfinite(p.last_close) and p.last_close > 0:
                    close_pos(p, p.shares, float(p.last_close), i, "delist", True)
                continue
            else:
                hit = stop_fill(float(op), float(lo) if np.isfinite(lo) else np.nan, p.stop)
            if hit is not None:
                px, kind = hit
                close_pos(p, p.shares, px, i, _reason(kind, p, exit_mode), True)
        pos = {j: p for j, p in pos.items() if p.shares > 1e-8}

        # New entries at the open, after exits have freed a slot.
        for j, stop_pct in entries.get(i, []):
            if len(pos) >= MAX_NAMES or j in pos:
                continue
            op = open_[i, j]
            if not np.isfinite(op) or op <= 0:
                continue
            equity = mark_to(open_, i)
            if sizing == "all":
                unit = float(op) * (1.0 + cost)
                shares = cash * 0.999 / unit if unit > 0 and cash > 0 else 0.0
            else:
                shares = risk_shares(equity, float(op), stop_pct, cash, cost=cost)
            if shares <= 0:
                continue
            fill = float(op) * (1.0 + cost)
            cash -= shares * fill
            spy_e = float(spy_close[i]) if np.isfinite(spy_close[i]) else np.nan
            pos[j] = _Pos(
                j=j, ticker=tickers[j], shares=shares, entry_i=i, entry_date=dates[i],
                entry_fill=fill, entry_raw=float(op),
                initial_stop=float(op) * (1.0 - stop_pct),
                stop=float(op) * (1.0 - stop_pct),
                high_water=float(op),
                last_close=float(op),
                spy_entry=spy_e,
            )
            # The entry bar can stop the trade out. Today's high does not
            # loosen that stop first.
            if exit_mode != "hold":
                lo = low[i, j]
                hit = stop_fill(float(op), float(lo) if np.isfinite(lo) else np.nan, pos[j].stop)
                if hit is not None:
                    px, kind = hit
                    close_pos(pos[j], pos[j].shares, px, i, _reason(kind, pos[j], exit_mode), True)
        pos = {j: p for j, p in pos.items() if p.shares > 1e-8}

        for p in pos.values():
            hi = high[i, p.j]
            cl = close[i, p.j]
            if np.isfinite(hi) and hi > 0:
                p.high_water = max(p.high_water, float(hi))
            if np.isfinite(cl) and cl > 0:
                p.last_close = float(cl)
            if exit_mode == "ma" and week_end[i] and i > p.entry_i:
                p.weeks += 1
                level = ma10[i, p.j]
                if p.weeks >= 10 and np.isfinite(level) and level > 0:
                    p.stop = max(p.initial_stop, float(level))

        mtm = mark_to(close, i)
        if i < i1 and dates[i].year != dates[i + 1].year:
            pay_tax(i)
            mtm = mark_to(close, i)
        held = sum(1 for p in pos.values() if p.shares > 1e-8)
        held_counts.append(held)
        invested.append(1.0 if held else 0.0)
        curve[i - i0] = mtm

        if i == i1:
            if policy.enabled:
                for p in list(pos.values()):
                    if p.shares <= 0:
                        continue
                    price = close[i, p.j]
                    if not np.isfinite(price) or price <= 0:
                        price = p.last_close
                    if np.isfinite(price) and price > 0:
                        close_pos(p, p.shares, float(price), i, "liquidate", True)
                pay_tax(i)
                liq = cash
            else:
                for p in list(pos.values()):
                    if p.shares <= 0:
                        continue
                    price = close[i, p.j]
                    if not np.isfinite(price) or price <= 0:
                        price = p.last_close
                    if np.isfinite(price) and price > 0:
                        # A mark, not a sale. The pre-tax curve does not pay it.
                        close_pos(p, p.shares, float(price), i, "mark", False)
                liq = mtm

    equity = pd.Series(curve, index=dates[i0:i1 + 1])
    return EResult(
        equity=equity,
        mtm=float(curve[-1]) if len(curve) else float(equity0),
        liq=float(liq),
        trades=trades,
        tax_paid=float(books.tax_paid),
        avg_names=float(np.mean(held_counts)) if held_counts else 0.0,
        time_in=float(np.mean(invested)) if invested else 0.0,
        interest=float(books.interest),
    )


def weekly_ma(close: np.ndarray, week_end: np.ndarray, n: int = 10) -> np.ndarray:
    """Mean of the last n week-end closes, known at that week's close."""
    out = np.full(close.shape, np.nan)
    idx = np.flatnonzero(week_end)
    if len(idx) < n:
        return out
    we = close[idx]
    finite = np.isfinite(we)
    csum = np.cumsum(np.where(finite, we, 0.0), axis=0)
    ccnt = np.cumsum(finite, axis=0)
    for k, w in enumerate(idx):
        if k + 1 < n:
            continue
        prev = k - n
        total = csum[k] - (csum[prev] if prev >= 0 else 0.0)
        cnt = ccnt[k] - (ccnt[prev] if prev >= 0 else 0.0)
        good = cnt == n
        out[int(w), good] = total[good] / n
    return out


def trade_summary(trades: list[ETrade]) -> dict:
    if not trades:
        return {
            "n": 0, "win_rate": None, "avg_win": None, "avg_loss": None,
            "avg_ret": None, "avg_hold_days": None, "top5_share_of_net": None,
            "top5_share_of_gross": None, "still_open": 0, "gross_win": 0.0,
            "net_pnl": 0.0,
        }
    rets = np.array([t.ret for t in trades], dtype=float)
    pnls = np.array([t.pnl for t in trades], dtype=float)
    ok = np.isfinite(rets)
    rets = rets[ok]
    pnls_ok = pnls[np.isfinite(pnls)]
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    net = float(pnls_ok.sum()) if len(pnls_ok) else 0.0
    gross = float(pnls_ok[pnls_ok > 0].sum()) if len(pnls_ok) else 0.0
    top = np.sort(pnls_ok)[::-1][:5] if len(pnls_ok) else np.array([])
    top_sum = float(top.sum()) if len(top) else 0.0
    return {
        "n": int(len(rets)),
        "win_rate": float((rets > 0).mean()) if len(rets) else None,
        "avg_win": float(wins.mean()) if len(wins) else None,
        "avg_loss": float(losses.mean()) if len(losses) else None,
        "avg_ret": float(rets.mean()) if len(rets) else None,
        "avg_hold_days": float(np.mean([t.hold_days for t in trades])),
        "top5_share_of_net": (top_sum / net) if net > 0 else None,
        "top5_share_of_gross": (top_sum / gross) if gross > 0 else None,
        "still_open": int(sum(1 for t in trades if t.still_open)),
        "gross_win": gross,
        "net_pnl": net,
        "top5_pnl": top_sum,
    }
