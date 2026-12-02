"""Equal-weight small-cap book. Next open, spread-based slippage, tax.

The rules live in profile_preregister.py. This file does not choose a trait.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research.profile_preregister import (
    COST_SPY,
    SLEEVE,
    TAX_LT,
    TAX_LT_DAYS,
    TAX_ST,
)
from research.simulate import TaxPolicy, _Books, settle_tax

PRETAX = TaxPolicy(False, st=0.0, lt=0.0, qual_div=0.0, ord_div=0.0, interest=0.0)
AFTERTAX = TaxPolicy(
    True, st=TAX_ST, lt=TAX_LT, qual_div=TAX_LT, ord_div=TAX_ST,
    interest=TAX_ST, lt_days=TAX_LT_DAYS,
)


@dataclass
class Lot:
    shares: float
    basis: float
    date: pd.Timestamp


@dataclass
class Pos:
    lots: list[Lot] = field(default_factory=list)
    last: float = np.nan

    def shares(self) -> float:
        return sum(lot.shares for lot in self.lots)


@dataclass
class Closed:
    ticker: str
    pnl: float
    ret: float
    hold_days: int


def _sell(pos: Pos, qty: float, raw: float, cost: float, day: pd.Timestamp, books: _Books, policy: TaxPolicy) -> tuple[float, float]:
    """Returns cash in, and the pnl on the shares sold."""
    fill = float(raw) * (1.0 - cost)
    left = min(qty, pos.shares())
    pnl = 0.0
    cash = 0.0
    while left > 1e-12 and pos.lots:
        lot = pos.lots[0]
        take = min(lot.shares, left)
        gain = take * (fill - lot.basis)
        if (day - lot.date).days > policy.lt_days:
            books.lt += gain
        else:
            books.st += gain
        pnl += gain
        cash += take * fill
        lot.shares -= take
        left -= take
        if lot.shares <= 1e-12:
            pos.lots.pop(0)
    return cash, pnl


def _buy(pos: Pos, dollars: float, raw: float, cost: float, day: pd.Timestamp) -> float:
    fill = float(raw) * (1.0 + cost)
    if fill <= 0 or dollars <= 0:
        return 0.0
    shares = dollars / fill
    pos.lots.append(Lot(shares, fill, day))
    return dollars


def run_book(
    dates: pd.DatetimeIndex,
    opens: dict[str, np.ndarray],
    closes: dict[str, np.ndarray],
    orders: dict[int, list[tuple[str, float]]],
    rf: np.ndarray,
    i0: int,
    i1: int,
    policy: TaxPolicy,
    equity0: float = SLEEVE,
) -> dict:
    """orders[i] is the list of (ticker, one-way cost) to hold from the open of i.

    A full rebalance. Names that remain are resized, not sold and bought again.
    """
    cash = float(equity0)
    pos: dict[str, Pos] = {}
    books = _Books()
    closed: list[Closed] = []
    # cost basis and proceeds by ticker, so a completed position has one return
    spent: dict[str, float] = {}
    got: dict[str, float] = {}
    opened: dict[str, pd.Timestamp] = {}
    held_cost: dict[str, float] = {}
    curve = np.full(i1 - i0 + 1, np.nan)
    held_n = []
    liq = float(equity0)

    def mark(px: dict[str, np.ndarray], i: int) -> float:
        val = cash
        for t, p in pos.items():
            sh = p.shares()
            if sh <= 0:
                continue
            arr = px.get(t)
            price = np.nan
            if arr is not None and i < len(arr):
                price = float(arr[i])
            if not np.isfinite(price) or price <= 0:
                price = p.last
            if np.isfinite(price) and price > 0:
                val += sh * price
        return val

    def finish(ticker: str, day: pd.Timestamp) -> None:
        if ticker not in opened:
            return
        cost = spent.get(ticker, 0.0)
        proceeds = got.get(ticker, 0.0)
        if cost > 0:
            closed.append(Closed(
                ticker, proceeds - cost, proceeds / cost - 1.0,
                int((day - opened[ticker]).days),
            ))
        spent.pop(ticker, None)
        got.pop(ticker, None)
        opened.pop(ticker, None)

    for i in range(i0, i1 + 1):
        day = dates[i]
        if i > i0 and cash > 0 and np.isfinite(rf[i - 1]) and rf[i - 1] > 0:
            interest = cash * float(rf[i - 1])
            cash += interest
            books.interest += interest

        # A name with no open is sold at the last close, or at zero.
        for t in list(pos):
            if pos[t].shares() <= 0:
                continue
            op = opens.get(t)
            price = float(op[i]) if op is not None and i < len(op) else np.nan
            if np.isfinite(price) and price > 0:
                continue
            last = pos[t].last
            raw = float(last) if np.isfinite(last) and last > 0 else 0.0
            if raw == 0.0:
                # No price at all. The remaining basis is a short-term loss.
                for lot in pos[t].lots:
                    books.st += -lot.shares * lot.basis
                pos[t].lots.clear()
                finish(t, day)
                continue
            cash_in, _ = _sell(pos[t], pos[t].shares(), raw, 0.0, day, books, policy)
            cash += cash_in
            got[t] = got.get(t, 0.0) + cash_in
            finish(t, day)
        pos = {t: p for t, p in pos.items() if p.shares() > 1e-10}

        if i in orders:
            names = orders[i]
            equity = mark(opens, i)
            n = len(names)
            target = {t: equity / n for t, _ in names} if n else {}
            cost_of = {t: c for t, c in names}
            # Sells.
            for t in list(pos):
                op = opens.get(t)
                price = float(op[i]) if op is not None and i < len(op) else np.nan
                if not np.isfinite(price) or price <= 0:
                    continue
                want = target.get(t, 0.0)
                held_dol = pos[t].shares() * price
                if held_dol > want + 1.0:
                    qty = (held_dol - want) / price
                    cash_in, _ = _sell(pos[t], qty, price, cost_of.get(t, COST_SPY), day, books, policy)
                    cash += cash_in
                    got[t] = got.get(t, 0.0) + cash_in
                    if pos[t].shares() <= 1e-10:
                        finish(t, day)
            pos = {t: p for t, p in pos.items() if p.shares() > 1e-10}
            # Buys, scaled to cash.
            need = []
            total_need = 0.0
            for t, _c in names:
                op = opens.get(t)
                price = float(op[i]) if op is not None and i < len(op) else np.nan
                if not np.isfinite(price) or price <= 0:
                    continue
                held = pos.get(t, Pos()).shares() * price
                if target[t] > held + 1.0:
                    need.append((t, target[t] - held, price))
                    total_need += target[t] - held
            scale = 1.0
            if total_need > cash > 0:
                scale = cash / total_need * 0.999
            elif cash <= 0:
                scale = 0.0
            for t, dollars, price in need:
                spend = _buy(pos.setdefault(t, Pos()), dollars * scale, price, cost_of[t], day)
                cash -= spend
                spent[t] = spent.get(t, 0.0) + spend
                opened.setdefault(t, day)
                held_cost[t] = cost_of[t]

        for t, p in pos.items():
            arr = closes.get(t)
            if arr is not None and i < len(arr) and np.isfinite(arr[i]) and arr[i] > 0:
                p.last = float(arr[i])
        mtm = mark(closes, i)
        if i < i1 and dates[i].year != dates[i + 1].year and policy.enabled:
            tax = settle_tax(books, policy)
            cash -= tax
            if cash < 0:
                # Pay the bill by selling at the close. One pass.
                need = -cash
                equity = mtm
                if equity > 0:
                    for t, p in list(pos.items()):
                        if p.shares() <= 0 or not np.isfinite(p.last) or p.last <= 0:
                            continue
                        frac = (p.shares() * p.last) / equity
                        qty = min(p.shares(), (need * frac) / p.last)
                        if qty > 0:
                            cash_in, _ = _sell(p, qty, p.last, held_cost.get(t, COST_SPY), day, books, policy)
                            cash += cash_in
                            got[t] = got.get(t, 0.0) + cash_in
                            if p.shares() <= 1e-10:
                                finish(t, day)
                cash = max(cash, 0.0)
            mtm = mark(closes, i)
        held_n.append(sum(1 for p in pos.values() if p.shares() > 1e-8))
        curve[i - i0] = mtm
        if i == i1:
            if policy.enabled:
                for t, p in list(pos.items()):
                    if p.shares() <= 0:
                        continue
                    raw = p.last if np.isfinite(p.last) and p.last > 0 else 0.0
                    if raw == 0.0:
                        for lot in p.lots:
                            books.st += -lot.shares * lot.basis
                        p.lots.clear()
                        finish(t, day)
                        continue
                    cash_in, _ = _sell(p, p.shares(), raw, held_cost.get(t, COST_SPY), day, books, policy)
                    cash += cash_in
                    got[t] = got.get(t, 0.0) + cash_in
                    finish(t, day)
                cash -= settle_tax(books, policy)
                liq = cash
            else:
                for t, p in list(pos.items()):
                    if p.shares() <= 0:
                        continue
                    raw = p.last if np.isfinite(p.last) and p.last > 0 else 0.0
                    # A mark, not a sale. No extra slippage, no tax.
                    if raw > 0:
                        got[t] = got.get(t, 0.0) + p.shares() * raw
                    finish(t, day)
                liq = mtm

    equity = pd.Series(curve, index=dates[i0:i1 + 1])
    return {
        "equity": equity,
        "mtm": float(curve[-1]) if len(curve) else equity0,
        "liq": float(liq),
        "trades": closed,
        "tax_paid": float(books.tax_paid),
        "avg_names": float(np.mean(held_n)) if held_n else 0.0,
    }
