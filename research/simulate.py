"""Share-level simulator.

Schedule.target.loc[t] is the weight vector to hold from the open of t.
It has to be known before that open. The simulator does not shift it again.
On a rebalance date the book trades toward those weights. Between rebalance
dates, shares stay put and weights drift. Dividends are reinvested on the
ex-date unless that morning is already a rebalance, in which case the cash
is part of the rebalance.

Costs are a worse fill. They are not charged a second time on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research.data_load import Market
from research.preregister import (
    BOND_SLEEVE,
    COMMODITY_SLEEVE,
    DAY_SESSION_FRAC,
    EQUITY0,
    EQUITY_BETA,
    EQUITY_SLEEVE,
    GOLD_SLEEVE,
    ORDINARY_DIV,
    OVERNIGHT_RT_COST,
    TAX_LT,
    TAX_LT_DAYS,
    TAX_ST,
    slippage,
)


@dataclass
class TaxPolicy:
    enabled: bool
    st: float = TAX_ST
    lt: float = TAX_LT
    qual_div: float = TAX_LT
    ord_div: float = TAX_ST
    interest: float = TAX_ST
    lt_days: int = TAX_LT_DAYS


PRETAX = TaxPolicy(enabled=False, st=0.0, lt=0.0, qual_div=0.0, ord_div=0.0, interest=0.0)
AFTERTAX = TaxPolicy(enabled=True)


@dataclass
class Schedule:
    name: str
    target: pd.DataFrame
    rebalance: pd.Series
    assets: list[str]


@dataclass
class Trade:
    ticker: str
    entry: pd.Timestamp
    exit: pd.Timestamp
    pnl: float
    ret: float
    hold_days: int
    closed: bool


@dataclass
class SimResult:
    name: str
    equity: pd.Series
    liq_wealth: float
    mtm_wealth: float
    exposure: pd.Series
    equity_beta: pd.Series
    sleeve: dict[str, float]
    trades: list[Trade]
    turnover: float
    tax_paid: float
    interest: float
    dividends: float


@dataclass
class _Lot:
    shares: float
    basis: float
    date: pd.Timestamp


@dataclass
class _Books:
    st: float = 0.0
    lt: float = 0.0
    qual_div: float = 0.0
    ord_div: float = 0.0
    interest: float = 0.0
    carry: float = 0.0
    tax_paid: float = 0.0


@dataclass
class _Pos:
    entry: pd.Timestamp | None = None
    cost: float = 0.0
    proceeds: float = 0.0
    dividends: float = 0.0
    lots: list[_Lot] = field(default_factory=list)

    def shares(self) -> float:
        return sum(lot.shares for lot in self.lots)


def settle_tax(books: _Books, policy: TaxPolicy) -> float:
    """Net the two gain baskets, apply the loss carry, return the tax."""
    st = books.st
    lt = books.lt
    if st < 0 and lt > 0:
        lt += st
        st = 0.0
        if lt < 0:
            st = lt
            lt = 0.0
    elif lt < 0 and st > 0:
        st += lt
        lt = 0.0
        if st < 0:
            lt = st
            st = 0.0
    if books.carry > 0:
        if st > 0:
            use = min(books.carry, st)
            st -= use
            books.carry -= use
        if lt > 0 and books.carry > 0:
            use = min(books.carry, lt)
            lt -= use
            books.carry -= use
    if st < 0:
        books.carry += -st
        st = 0.0
    if lt < 0:
        books.carry += -lt
        lt = 0.0
    tax = (
        policy.st * max(st, 0.0)
        + policy.lt * max(lt, 0.0)
        + policy.qual_div * books.qual_div
        + policy.ord_div * books.ord_div
        + policy.interest * books.interest
    )
    books.st = books.lt = 0.0
    books.qual_div = books.ord_div = books.interest = 0.0
    books.tax_paid += tax
    return float(tax)


class Book:
    def __init__(self, assets: list[str], equity0: float, policy: TaxPolicy):
        self.assets = assets
        self.policy = policy
        self.cash = float(equity0)
        self.pos = {a: _Pos() for a in assets}
        self.books = _Books()
        self.trades: list[Trade] = []
        self.traded = 0.0
        self.div_total = 0.0
        self.interest_total = 0.0

    def shares(self, a: str) -> float:
        return self.pos[a].shares()

    def mark(self, px: pd.Series) -> float:
        val = self.cash
        for a in self.assets:
            p = _px(px, a)
            sh = self.shares(a)
            if sh > 0 and p > 0:
                val += sh * p
        return val

    def accrue(self, rate: float) -> None:
        if self.cash > 0 and rate > 0:
            interest = self.cash * rate
            self.cash += interest
            self.books.interest += interest
            self.interest_total += interest
        elif self.cash < 0 and rate > 0:
            self.cash += self.cash * rate

    def credit_div(self, a: str, amount: float) -> None:
        if amount == 0:
            return
        self.div_total += amount
        if a in ORDINARY_DIV:
            self.books.ord_div += amount
        else:
            self.books.qual_div += amount
        self.pos[a].dividends += amount

    def buy(self, a: str, qty: float, fill: float, dt: pd.Timestamp) -> None:
        if qty <= 1e-12 or fill <= 0:
            return
        p = self.pos[a]
        if p.entry is None or p.shares() <= 1e-10:
            p.entry = dt
            p.cost = 0.0
            p.proceeds = 0.0
            p.dividends = 0.0
        p.lots.append(_Lot(qty, fill, dt))
        p.cost += qty * fill
        self.cash -= qty * fill
        self.traded += qty * fill

    def sell(self, a: str, qty: float, raw_px: float, dt: pd.Timestamp) -> None:
        p = self.pos[a]
        fill = raw_px * (1.0 - slippage(a))
        left = min(qty, p.shares())
        while left > 1e-10 and p.lots:
            lot = p.lots[0]
            take = min(lot.shares, left)
            gain = take * (fill - lot.basis)
            if (dt - lot.date).days > self.policy.lt_days:
                self.books.lt += gain
            else:
                self.books.st += gain
            lot.shares -= take
            left -= take
            p.proceeds += take * fill
            self.cash += take * fill
            self.traded += take * fill
            if lot.shares <= 1e-10:
                p.lots.pop(0)
        if p.shares() <= 1e-8 and p.entry is not None:
            self._finish(a, dt, closed=True)

    def _finish(self, a: str, dt: pd.Timestamp, closed: bool) -> None:
        p = self.pos[a]
        if p.entry is None or p.cost <= 0:
            p.entry = None
            p.lots.clear()
            return
        pnl = p.proceeds + p.dividends - p.cost
        self.trades.append(
            Trade(a, p.entry, dt, pnl, pnl / p.cost, (dt - p.entry).days, closed)
        )
        if closed:
            p.entry = None
            p.cost = p.proceeds = p.dividends = 0.0
            p.lots.clear()

    def snapshot_open(self, px: pd.Series, dt: pd.Timestamp) -> None:
        """Count positions still open, without selling them."""
        for a in self.assets:
            p = self.pos[a]
            if p.entry is None or p.shares() <= 1e-8:
                continue
            price = _px(px, a)
            if price <= 0:
                continue
            fill = price * (1.0 - slippage(a))
            proceeds = p.shares() * fill
            pnl = proceeds + p.dividends - p.cost
            # Open-trade return uses the same cost basis. Not a fill.
            self.trades.append(
                Trade(a, p.entry, dt, pnl, pnl / p.cost if p.cost else 0.0, (dt - p.entry).days, False)
            )

    def rebalance(self, px: pd.Series, target: pd.Series, dt: pd.Timestamp) -> None:
        equity = self.mark(px)
        if equity <= 0:
            raise RuntimeError(f"equity broke on {dt.date()}")
        if float(target.reindex(self.assets).fillna(0).sum()) > 1.0 + 1e-5:
            raise RuntimeError(
                f"weights sum to {float(target.reindex(self.assets).fillna(0).sum()):.4f} on {dt.date()}"
            )
        sells: list[tuple[str, float, float]] = []
        buys: list[tuple[str, float, float]] = []
        for a in self.assets:
            p = _px(px, a)
            held = self.shares(a)
            if p <= 0:
                continue
            tgt = float(target[a]) if a in target.index and pd.notna(target[a]) else 0.0
            want = max(0.0, tgt) * equity / p
            if want < held - 1e-6:
                sells.append((a, held - want, p))
            elif want > held + 1e-6:
                buys.append((a, want - held, p))
        for a, qty, p in sells:
            self.sell(a, qty, p, dt)
        needs = []
        total = 0.0
        for a, qty, p in buys:
            fill = p * (1.0 + slippage(a))
            need = qty * fill
            needs.append((a, qty, fill))
            total += need
        scale = 1.0
        if total > self.cash > 0:
            scale = self.cash / total * 0.999
        elif self.cash <= 0:
            scale = 0.0
        for a, qty, fill in needs:
            self.buy(a, qty * scale, fill, dt)

    def drip(self, a: str, amount: float, px: pd.Series, dt: pd.Timestamp) -> None:
        # The dividend has been recorded as income but not yet added to cash.
        # Add it, then spend it on shares of the same asset.
        p = _px(px, a)
        if p <= 0:
            self.cash += amount
            return
        self.cash += amount
        fill = p * (1.0 + slippage(a))
        self.buy(a, amount / fill, fill, dt)

    def pay_tax(self) -> None:
        self.cash -= settle_tax(self.books, self.policy)

    def exposure(self, px: pd.Series) -> tuple[float, float, dict[str, float]]:
        base = self.mark(px)
        sleeves = {"equity": 0.0, "bond": 0.0, "gold": 0.0, "commodity": 0.0}
        risky = 0.0
        beta = 0.0
        if base <= 0:
            return 0.0, 0.0, sleeves
        for a in self.assets:
            p = _px(px, a)
            sh = self.shares(a)
            if sh <= 0 or p <= 0:
                continue
            w = sh * p / base
            risky += w
            beta += w * EQUITY_BETA.get(a, 1.0 if a in EQUITY_SLEEVE else 0.0)
            if a in EQUITY_SLEEVE:
                sleeves["equity"] += w
            elif a in BOND_SLEEVE:
                sleeves["bond"] += w
            elif a in GOLD_SLEEVE:
                sleeves["gold"] += w
            elif a in COMMODITY_SLEEVE:
                sleeves["commodity"] += w
        return risky, beta, sleeves


def _px(px: pd.Series, a: str) -> float:
    if a not in px.index or pd.isna(px[a]):
        return 0.0
    p = float(px[a])
    return p if np.isfinite(p) and p > 0 else 0.0


def run(
    sched: Schedule,
    market: Market,
    start,
    end,
    policy: TaxPolicy,
    equity0: float = EQUITY0,
) -> SimResult:
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    dates = market.dates[(market.dates >= start) & (market.dates <= end)]
    if len(dates) < 5:
        raise RuntimeError(f"{sched.name}: window {start.date()} to {end.date()} is too short")

    assets = list(sched.assets)
    target = sched.target.reindex(dates)
    for a in assets:
        if a not in target.columns:
            target[a] = 0.0
    target = target[assets].astype(float).fillna(0.0)
    reb = sched.rebalance.reindex(dates).fillna(False).astype(bool).copy()
    reb.iloc[0] = True

    opens = market.open_raw.reindex(dates)[assets]
    closes = market.close_raw.reindex(dates)[assets]
    divs = market.div.reindex(dates)[assets].fillna(0.0)
    rf = market.rf_daily.reindex(dates).fillna(0.0).to_numpy()

    book = Book(assets, equity0, policy)
    eq_points: list[tuple[pd.Timestamp, float]] = []
    exp_points: list[float] = []
    beta_points: list[float] = []
    sleeve_sum = {"equity": 0.0, "bond": 0.0, "gold": 0.0, "commodity": 0.0, "bills": 0.0}

    mtm = float(equity0)
    liq = float(equity0)

    for i, dt in enumerate(dates):
        if i > 0:
            book.accrue(float(rf[i - 1]))
        px = opens.iloc[i]
        pending = {}
        for a in assets:
            sh = book.shares(a)
            d = float(divs.iloc[i][a])
            if sh > 1e-12 and d != 0.0:
                pending[a] = sh * d
                book.credit_div(a, pending[a])

        if bool(reb.iloc[i]):
            for a, amount in pending.items():
                book.cash += amount
            book.rebalance(px, target.iloc[i], dt)
        else:
            for a, amount in pending.items():
                book.drip(a, amount, px, dt)

        risky, beta, sleeves = book.exposure(px)
        exp_points.append(risky)
        beta_points.append(beta)
        for k, v in sleeves.items():
            sleeve_sum[k] += v
        sleeve_sum["bills"] += max(0.0, 1.0 - risky)

        year_end = i < len(dates) - 1 and dates[i].year != dates[i + 1].year
        if policy.enabled and year_end:
            book.pay_tax()

        last = i == len(dates) - 1
        if last:
            close_px = closes.iloc[i]
            mtm = book.mark(close_px)
            book.snapshot_open(close_px, dt)
            if policy.enabled:
                for a in assets:
                    sh = book.shares(a)
                    p = _px(close_px, a)
                    if sh > 0 and p > 0:
                        # Snapshot already recorded the open trade. Sell without
                        # a second trade row: temporarily skip by finishing lots
                        # through sell(), which would duplicate. Liquidate by
                        # moving shares to cash and taxing, leaving the snapshot
                        # as the only trade row.
                        _liquidate_silent(book, a, p, dt)
                book.pay_tax()
                liq = book.cash
            else:
                liq = mtm
            eq_points.append((dt, mtm))
        else:
            mtm = book.mark(px)
            liq = mtm
            eq_points.append((dt, mtm))

    equity_s = pd.Series(dict(eq_points)).sort_index()
    n = max(len(eq_points), 1)
    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    avg_eq = float(equity_s.mean())
    return SimResult(
        name=sched.name,
        equity=equity_s,
        liq_wealth=float(liq),
        mtm_wealth=float(mtm),
        exposure=pd.Series(exp_points, index=equity_s.index),
        equity_beta=pd.Series(beta_points, index=equity_s.index),
        sleeve={k: sleeve_sum[k] / n for k in sleeve_sum},
        trades=book.trades,
        turnover=(book.traded / avg_eq / years) if avg_eq else 0.0,
        tax_paid=float(book.books.tax_paid),
        interest=float(book.interest_total),
        dividends=float(book.div_total),
    )


def _liquidate_silent(book: Book, a: str, raw_px: float, dt: pd.Timestamp) -> None:
    """Turn shares into cash and realize tax gains. Does not append a trade."""
    p = book.pos[a]
    fill = raw_px * (1.0 - slippage(a))
    while p.lots:
        lot = p.lots.pop(0)
        gain = lot.shares * (fill - lot.basis)
        if (dt - lot.date).days > book.policy.lt_days:
            book.books.lt += gain
        else:
            book.books.st += gain
        book.cash += lot.shares * fill
        book.traded += lot.shares * fill
    p.entry = None
    p.lots.clear()


def run_close_to_open(
    name: str,
    market: Market,
    start,
    end,
    policy: TaxPolicy,
    mode: str,
    equity0: float = EQUITY0,
) -> SimResult:
    """Overnight (every session) or weekend (Friday close to Monday open).

    These do not fit the open-to-open share engine. The position is on only
    from a close to the next open. Bills earn the rest. Tax is short-term on
    every price gap. Dividends are qualified income when the hold covers the
    ex-date, which an overnight hold does, and a weekend hold does only when
    the ex-date is the next session.
    """
    from research.indicators import week_ends

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    dates = market.dates[(market.dates >= start) & (market.dates <= end)]
    if len(dates) < 5:
        raise RuntimeError(f"{name}: window too short")
    o = market.open_raw["SPY"].reindex(dates).to_numpy()
    c = market.close_raw["SPY"].reindex(dates).to_numpy()
    div = market.div["SPY"].reindex(dates).fillna(0.0).to_numpy()
    rf = market.rf_daily.reindex(dates).fillna(0.0).to_numpy()
    ends = week_ends(dates).to_numpy() if mode == "weekend" else np.ones(len(dates), dtype=bool)

    cash = float(equity0)
    books = _Books()
    trades: list[Trade] = []
    points = []
    div_total = 0.0
    interest_total = 0.0
    traded = 0.0
    # Exposure is 1 on the nights we are in, measured as the fraction of
    # sessions that carry the position. Stored on the close date.
    exposure = []

    for i, dt in enumerate(dates[:-1]):
        hold = bool(ends[i]) and np.isfinite(c[i]) and c[i] > 0 and np.isfinite(o[i + 1]) and o[i + 1] > 0
        if hold:
            gap = o[i + 1] / c[i] - 1.0
            div_ret = float(div[i + 1]) / c[i]
            ret = gap + div_ret - OVERNIGHT_RT_COST
            pnl = cash * ret
            # Price gap is a short-term capital result. The dividend is income.
            books.st += cash * (gap - OVERNIGHT_RT_COST)
            if div_ret != 0.0:
                amount = cash * div_ret
                books.qual_div += amount
                div_total += amount
            cash += pnl
            trades.append(Trade("SPY", dt, dates[i + 1], pnl, ret, (dates[i + 1] - dt).days, True))
            traded += cash  # one round trip of the account, roughly
            exposure.append(1.0)
            if mode == "overnight":
                day_int = cash * float(rf[i]) * DAY_SESSION_FRAC
                if day_int > 0:
                    cash += day_int
                    books.interest += day_int
                    interest_total += day_int
        else:
            interest = cash * float(rf[i])
            if interest > 0:
                cash += interest
                books.interest += interest
                interest_total += interest
            exposure.append(0.0)

        nxt = dates[i + 1]
        if policy.enabled and dt.year != nxt.year:
            cash -= settle_tax(books, policy)
        points.append((nxt, cash))

    mtm = cash
    if policy.enabled:
        cash -= settle_tax(books, policy)
    liq = cash if policy.enabled else mtm
    # The curve is marked at each next open, after that night's result.
    equity_s = pd.Series(dict(points)).sort_index()
    if equity_s.empty:
        raise RuntimeError(name)
    equity_s = equity_s[~equity_s.index.duplicated(keep="last")]
    # exposure[i] is the night that ends at dates[i + 1], which is where the curve is marked.
    exp = pd.Series(exposure, index=dates[1:][: len(exposure)])
    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    nights = int(sum(exposure))
    avg_eq = float(equity_s.mean())
    sleeve_eq = float(np.mean(exposure)) if len(exposure) else 0.0
    return SimResult(
        name=name,
        equity=equity_s,
        liq_wealth=float(liq),
        mtm_wealth=float(mtm),
        exposure=exp.reindex(equity_s.index).fillna(0.0),
        equity_beta=exp.reindex(equity_s.index).fillna(0.0),
        sleeve={"equity": sleeve_eq, "bond": 0.0, "gold": 0.0, "commodity": 0.0, "bills": 1.0 - sleeve_eq},
        trades=trades,
        turnover=(2.0 * nights / years),  # in and out once per hold
        tax_paid=float(books.tax_paid),
        interest=float(interest_total),
        dividends=float(div_total),
    )
