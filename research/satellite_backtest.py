"""Sleeve construction and the next-open ledger.

Signals use the close of the decision day. The book is bought at the next
session's open. Nothing in the signal window reads that open or any later bar.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research.satellite_data import Panel
from research.satellite_preregister import (
    BREAK_PROX,
    BREAK_VOL,
    COST_SPY,
    COST_STOCK,
    CROSS_STOCK_LOOKBACK,
    D_12M,
    D_1M,
    D_3M,
    D_6M,
    GH_LOOKBACK,
    IND_LOOKBACK,
    IND_STOCKS_EACH,
    IND_TOP_SECTORS,
    INSIDER_DRAWDOWN,
    INSIDER_HOLD,
    INSIDER_MIN_OWNERS,
    INSIDER_WINDOW_DAYS,
    MIN_DOLLAR_VOL,
    MIN_PRICE,
    N_NAMES,
    PEAD_HOLD,
    PEAD_MIN_REACT,
    RECLAIM_BOUNCE,
    RECLAIM_LOW_WINDOW,
    REV_A_LOOKBACK,
    REV_Q_LOOKBACK,
    SECTORS,
    SLEEVE,
    TAX_LT,
    TAX_LT_DAYS,
    TAX_ST,
    UPGRADE_LOOKBACK,
)
from research.simulate import _Books, settle_tax
from research.simulate import TaxPolicy

PRETAX = TaxPolicy(False, st=0.0, lt=0.0, qual_div=0.0, ord_div=0.0, interest=0.0)
AFTERTAX = TaxPolicy(True, st=TAX_ST, lt=TAX_LT, qual_div=TAX_LT, ord_div=TAX_ST, interest=TAX_ST, lt_days=TAX_LT_DAYS)

GICS_TO_ETF = {
    "Information Technology": "XLK",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Utilities": "XLU",
}


@dataclass
class Trade:
    ticker: str
    entry: pd.Timestamp
    exit: pd.Timestamp
    ret: float
    spy_ret: float
    hold_days: int


@dataclass
class PathResult:
    name: str
    equity: pd.Series
    liq: float
    mtm: float
    trades: list[Trade]
    tax_paid: float
    avg_names: float
    time_in: float


def _rolling_mean(a: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(n, min_periods=n).mean().to_numpy()


def _rolling_max(a: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(n, min_periods=n).max().to_numpy()


def _rolling_min(a: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(n, min_periods=n).min().to_numpy()


def _lag_return(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    base = a[:-n]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[n:] = np.where(base > 0, a[n:] / base - 1.0, np.nan)
    return out


def _month_ends(dates: pd.DatetimeIndex) -> np.ndarray:
    s = pd.Series(np.arange(len(dates)), index=dates)
    last = s.groupby([dates.year, dates.month]).max()
    return last.to_numpy()


def _eligible(panel: Panel, i: int, dvol: np.ndarray) -> np.ndarray:
    px = panel.close[i]
    return (
        panel.member[i]
        & np.isfinite(px)
        & (px >= MIN_PRICE)
        & np.isfinite(dvol[i])
        & (dvol[i] >= MIN_DOLLAR_VOL)
    )


def _top(mask: np.ndarray, score: np.ndarray, n: int, prefer_low: bool) -> np.ndarray:
    idx = np.flatnonzero(mask & np.isfinite(score))
    if len(idx) == 0:
        return idx
    order = np.argsort(score[idx])
    if not prefer_low:
        order = order[::-1]
    return idx[order[:n]]


def _schedule_from_signals(dates_len: int, decisions: list[tuple[int, dict[str, float]]]) -> list[tuple[int, dict[str, float]]]:
    """Move a close-of-i decision onto the next session's open."""
    out = []
    for i, weights in decisions:
        entry = i + 1
        if entry < dates_len:
            out.append((entry, weights))
    return out


def _weights(tickers: list[str], cols: np.ndarray) -> dict[str, float]:
    if len(cols) == 0:
        return {}
    w = 1.0 / len(cols)
    return {tickers[int(j)]: w for j in cols}


def _periodic(panel: Panel, ends: np.ndarray, picker) -> list[tuple[int, dict[str, float]]]:
    decisions = []
    for i in ends:
        cols = picker(int(i))
        decisions.append((int(i), _weights(panel.tickers, cols)))
    return _schedule_from_signals(len(panel.dates), decisions)


def prepare(panel: Panel) -> dict:
    """Indicators used by every rule. Computed once."""
    c = panel.adj_close
    h = panel.high
    # Highs are raw. Scale them onto the adjusted close so a split does not
    # look like a 52-week high or low. The ratio close/high is what matters.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(panel.close > 0, panel.adj_close / panel.close, np.nan)
    h_adj = h * scale
    l_adj = panel.low * scale
    dvol = _rolling_mean(panel.close * panel.volume, 20)
    return {
        "dvol": dvol,
        "ret_21": _lag_return(c, D_1M),
        "ret_63": _lag_return(c, D_3M),
        "ret_126": _lag_return(c, D_6M),
        "ret_252": _lag_return(c, D_12M),
        "ret_756": _lag_return(c, REV_Q_LOOKBACK),
        "ret_1260": _lag_return(c, REV_A_LOOKBACK),
        "sma50": _rolling_mean(c, 50),
        "sma200": _rolling_mean(c, 200),
        "hi252": _rolling_max(h_adj, GH_LOOKBACK),
        "lo252": _rolling_min(l_adj, GH_LOOKBACK),
        "lo63": _rolling_min(l_adj, RECLAIM_LOW_WINDOW),
        "vol50": _rolling_mean(panel.volume, 50),
        "vol_prior50": _rolling_mean(np.vstack([np.full((1, panel.volume.shape[1]), np.nan), panel.volume[:-1]]), 50),
    }


def _sector_of(panel: Panel) -> np.ndarray:
    return np.array([GICS_TO_ETF.get(s, "") for s in panel.sector], dtype=object)


def _etf_ret(px: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(px), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[n:] = np.where(px[:-n] > 0, px[n:] / px[:-n] - 1.0, np.nan)
    return out


def build_rev(panel: Panel, ind: dict, lookback_key: str, ends: np.ndarray) -> list[tuple[int, dict]]:
    ret = ind[lookback_key]

    def pick(i: int) -> np.ndarray:
        ok = _eligible(panel, i, ind["dvol"]) & np.isfinite(ret[i])
        return _top(ok, ret[i], N_NAMES, prefer_low=True)

    return _periodic(panel, ends, pick)


def build_reclaim(panel: Panel, ind: dict, ends: np.ndarray) -> list[tuple[int, dict]]:
    c = panel.adj_close

    def pick(i: int) -> np.ndarray:
        # A 52-week low printed inside the last quarter: the quarter's low
        # equals the year's low. Close is back above the 50-day, the 50-day
        # is still below the 200-day, and price has lifted at least 5%.
        sma50 = ind["sma50"][i]
        sma200 = ind["sma200"][i]
        lo = ind["lo252"][i]
        lo_q = ind["lo63"][i]
        ok = (
            _eligible(panel, i, ind["dvol"])
            & np.isfinite(sma50) & np.isfinite(sma200) & np.isfinite(lo) & np.isfinite(lo_q)
            & (c[i] > sma50)
            & (sma50 < sma200)
            & (np.abs(lo_q - lo) <= 1e-8 * np.maximum(lo, 1e-6))
            & (c[i] >= lo * (1.0 + RECLAIM_BOUNCE))
        )
        # Recent cross: below the 50-day at some point in the last month.
        window = c[max(0, i - D_1M):i]
        was_below = np.any(window < ind["sma50"][max(0, i - D_1M):i], axis=0) if len(window) else np.zeros(c.shape[1], dtype=bool)
        ok = ok & was_below
        return _top(ok, ind["ret_126"][i], N_NAMES, prefer_low=True)

    return _periodic(panel, ends, pick)


def build_gh52(panel: Panel, ind: dict, ends: np.ndarray) -> list[tuple[int, dict]]:
    with np.errstate(divide="ignore", invalid="ignore"):
        prox = panel.adj_close / ind["hi252"]

    def pick(i: int) -> np.ndarray:
        ok = _eligible(panel, i, ind["dvol"]) & np.isfinite(prox[i]) & (prox[i] > 0)
        return _top(ok, prox[i], N_NAMES, prefer_low=False)

    return _periodic(panel, ends, pick)


def build_ind_mom(panel: Panel, ind: dict, ends: np.ndarray) -> list[tuple[int, dict]]:
    sec_of = _sector_of(panel)
    etf_ret = {s: _etf_ret(panel.sector_px[s][0], IND_LOOKBACK) for s in SECTORS}
    stock_ret = ind["ret_126"]

    def pick(i: int) -> np.ndarray:
        ranks = []
        for s in SECTORS:
            r = etf_ret[s][i]
            if np.isfinite(r):
                ranks.append((r, s))
        if not ranks:
            return np.array([], dtype=int)
        ranks.sort(reverse=True)
        chosen = [s for _, s in ranks[:IND_TOP_SECTORS]]
        cols = []
        for s in chosen:
            ok = _eligible(panel, i, ind["dvol"]) & (sec_of == s) & np.isfinite(stock_ret[i])
            cols.append(_top(ok, stock_ret[i], IND_STOCKS_EACH, prefer_low=False))
        if not cols:
            return np.array([], dtype=int)
        return np.unique(np.concatenate(cols)) if any(len(c) for c in cols) else np.array([], dtype=int)

    return _periodic(panel, ends, pick)


def build_breakout(panel: Panel, ind: dict, ends: np.ndarray) -> list[tuple[int, dict]]:
    sec_of = _sector_of(panel)
    sma200 = {s: _rolling_mean(panel.sector_px[s][0], 200) for s in SECTORS}
    etf_1m = {s: _etf_ret(panel.sector_px[s][0], D_1M) for s in SECTORS}
    spy_ret = _etf_ret(panel.spy_close, D_6M)
    with np.errstate(divide="ignore", invalid="ignore"):
        near = panel.adj_close / ind["hi252"]
    # Prior-50-day average volume, excluding today, so the signal day can be the spike.
    vol_lag = pd.DataFrame(panel.volume).shift(1).rolling(50, min_periods=50).mean().to_numpy()

    def pick(i: int) -> np.ndarray:
        sector_ok = np.zeros(len(panel.tickers), dtype=bool)
        for s in SECTORS:
            hot = (
                np.isfinite(sma200[s][i])
                and np.isfinite(panel.sector_px[s][0][i])
                and panel.sector_px[s][0][i] > sma200[s][i]
                and np.isfinite(etf_1m[s][i])
                and etf_1m[s][i] > 0
            )
            if hot:
                sector_ok |= sec_of == s
        ok = (
            _eligible(panel, i, ind["dvol"])
            & sector_ok
            & np.isfinite(near[i]) & (near[i] >= BREAK_PROX)
            & np.isfinite(vol_lag[i]) & (panel.volume[i] > BREAK_VOL * vol_lag[i])
            & np.isfinite(ind["sma50"][i]) & (panel.adj_close[i] > ind["sma50"][i])
            & np.isfinite(ind["ret_126"][i]) & np.isfinite(spy_ret[i])
        )
        score = ind["ret_126"][i] - spy_ret[i]
        return _top(ok, score, N_NAMES, prefer_low=False)

    return _periodic(panel, ends, pick)


def build_sector_cross(panel: Panel, ind: dict, ends: np.ndarray) -> list[tuple[int, dict]]:
    sec_of = _sector_of(panel)
    sma200 = {s: _rolling_mean(panel.sector_px[s][0], 200) for s in SECTORS}
    etf_1m = {s: _etf_ret(panel.sector_px[s][0], D_1M) for s in SECTORS}

    def pick(i: int) -> np.ndarray:
        if i < D_1M:
            return np.array([], dtype=int)
        crossed = []
        for s in SECTORS:
            now = panel.sector_px[s][0][i]
            then = panel.sector_px[s][0][i - D_1M]
            sma_now = sma200[s][i]
            sma_then = sma200[s][i - D_1M]
            if not all(np.isfinite(x) for x in (now, then, sma_now, sma_then)):
                continue
            if now > sma_now and then <= sma_then and np.isfinite(etf_1m[s][i]):
                crossed.append((etf_1m[s][i], s))
        if not crossed:
            return np.array([], dtype=int)
        crossed.sort(reverse=True)
        s = crossed[0][1]
        ok = (
            _eligible(panel, i, ind["dvol"])
            & (sec_of == s)
            & np.isfinite(ind["sma50"][i])
            & (panel.adj_close[i] > ind["sma50"][i])
            & np.isfinite(ind["ret_63"][i])
        )
        return _top(ok, ind["ret_63"][i], N_NAMES, prefer_low=False)

    return _periodic(panel, ends, pick)


def events_to_schedule(panel: Panel, events: list[tuple[str, int, int]]) -> list[tuple[int, dict]]:
    """events are (ticker, entry_open_iloc, exit_open_iloc). Cap at five names."""
    events = sorted(events, key=lambda e: (e[1], e[0]))
    accepted: list[tuple[str, int, int]] = []
    for ticker, entry, exit_ in events:
        if exit_ <= entry:
            continue
        active = [p for p in accepted if p[1] <= entry < p[2]]
        if len(active) >= N_NAMES:
            continue
        if any(p[0] == ticker and p[1] <= entry < p[2] for p in accepted):
            continue
        accepted.append((ticker, entry, exit_))
    # Rebalance on every entry and exit morning.
    points = sorted({p[1] for p in accepted} | {p[2] for p in accepted})
    sched = []
    for t in points:
        if t >= len(panel.dates):
            continue
        held = [p[0] for p in accepted if p[1] <= t < p[2]]
        # unique, preserve order
        seen = []
        for h in held:
            if h not in seen:
                seen.append(h)
        w = 1.0 / len(seen) if seen else 0.0
        sched.append((t, {h: w for h in seen}))
    return sched


def build_insider(panel: Panel, ind: dict, buys: pd.DataFrame) -> list[tuple[int, dict]]:
    if buys is None or buys.empty:
        return []
    dates = panel.dates
    # Cluster on filing dates. The completion day is the filing that makes
    # the count of distinct owners in the trailing 10 calendar days reach 2.
    b = buys[buys["ticker"].isin(panel.col)].copy()
    if b.empty:
        return []
    b = b.dropna(subset=["filing"])
    events = []
    ret = ind["ret_126"]
    for ticker, g in b.groupby("ticker"):
        g = g.sort_values("filing")
        filings = g["filing"].to_numpy()
        owners = g["RPTOWNERCIK"].astype(str).to_numpy()
        last_fire = pd.Timestamp("1900-01-01")
        j = panel.col[ticker]
        for k in range(len(g)):
            day = pd.Timestamp(filings[k])
            if day < last_fire + pd.Timedelta(days=INSIDER_WINDOW_DAYS):
                continue
            window = (filings <= np.datetime64(day)) & (filings >= np.datetime64(day - pd.Timedelta(days=INSIDER_WINDOW_DAYS)))
            n_owners = len(set(owners[window]))
            if n_owners < INSIDER_MIN_OWNERS:
                continue
            # Signal uses the close of the filing day if it is a session,
            # otherwise the next session. Buy the open after that close.
            loc = dates.searchsorted(day.normalize())
            if loc >= len(dates):
                continue
            if dates[loc] != day.normalize():
                # filing on a holiday or weekend: the close we can see is the next session,
                # and we buy the open after that. loc is already that session.
                signal_i = loc
            else:
                signal_i = loc
            if signal_i < D_6M or signal_i + 1 >= len(dates):
                continue
            if not panel.member[signal_i, j]:
                continue
            r = ret[signal_i, j]
            if not np.isfinite(r) or r > INSIDER_DRAWDOWN:
                continue
            px = panel.close[signal_i, j]
            dv = ind["dvol"][signal_i, j]
            if not np.isfinite(px) or px < MIN_PRICE or not np.isfinite(dv) or dv < MIN_DOLLAR_VOL:
                continue
            entry = signal_i + 1
            exit_ = min(entry + INSIDER_HOLD, len(dates) - 1)
            events.append((ticker, entry, exit_, n_owners))
            last_fire = day
    # Prefer larger clusters when several finish the same day. events_to_schedule
    # is first-come; sort by owners descending within a day.
    events.sort(key=lambda e: (e[1], -e[3], e[0]))
    return events_to_schedule(panel, [(t, a, b_) for t, a, b_, _ in events])


def build_pead(panel: Panel, ind: dict, earn: pd.DataFrame) -> list[tuple[int, dict]]:
    if earn is None or earn.empty:
        return []
    dates = panel.dates
    e = earn[earn["ticker"].isin(panel.col)].dropna(subset=["earn_date", "surprise", "reported"])
    e = e[e["surprise"] > 0]
    events = []
    for row in e.itertuples(index=False):
        j = panel.col[row.ticker]
        # The timestamp is the announcement. Trade the open after the next
        # session, so the announcement bar itself is never the fill.
        day = pd.Timestamp(row.earn_date).normalize()
        loc = int(dates.searchsorted(day))
        # session that contains or follows the announcement date
        if loc >= len(dates):
            continue
        react = loc if dates[loc] > day else min(loc + 1, len(dates) - 1)
        # If the announcement date is a session, the reaction bar is the next
        # session (AMC and BMO both get one full session of observation).
        if dates[loc] == day:
            react = loc + 1
        if react <= 0 or react >= len(dates) - 1:
            continue
        prev = react - 1
        c0 = panel.adj_close[prev, j]
        c1 = panel.adj_close[react, j]
        if not np.isfinite(c0) or not np.isfinite(c1) or c0 <= 0:
            continue
        if c1 / c0 - 1.0 < PEAD_MIN_REACT:
            continue
        if react < D_6M:
            continue
        r = ind["ret_126"][react, j]
        if not np.isfinite(r) or r >= 0:
            continue
        if not panel.member[react, j]:
            continue
        px = panel.close[react, j]
        dv = ind["dvol"][react, j]
        if not np.isfinite(px) or px < MIN_PRICE or not np.isfinite(dv) or dv < MIN_DOLLAR_VOL:
            continue
        entry = react + 1
        exit_ = min(entry + PEAD_HOLD, len(dates) - 1)
        events.append((row.ticker, entry, exit_))
    return events_to_schedule(panel, events)


def build_upgrade(panel: Panel, ind: dict, ups: pd.DataFrame, ends: np.ndarray) -> list[tuple[int, dict]]:
    if ups is None or ups.empty:
        return _periodic(panel, ends, lambda i: np.array([], dtype=int))
    u = ups[ups["ticker"].isin(panel.col) & ups["action"].isin(["up", "upgrade"])].copy()
    u["day"] = pd.to_datetime(u["when"]).dt.normalize()
    by_ticker: dict[str, np.ndarray] = {}
    for ticker, g in u.groupby("ticker"):
        by_ticker[ticker] = np.sort(g["day"].dropna().unique())

    def pick(i: int) -> np.ndarray:
        day = panel.dates[i]
        start = day - pd.Timedelta(days=31)
        cols = []
        for ticker, days in by_ticker.items():
            if not np.any((days >= np.datetime64(start)) & (days <= np.datetime64(day))):
                continue
            j = panel.col[ticker]
            if not _eligible(panel, i, ind["dvol"])[j]:
                continue
            r = ind["ret_126"][i, j]
            if np.isfinite(r) and r < 0:
                cols.append(j)
        if not cols:
            return np.array([], dtype=int)
        cols = np.array(cols)
        return _top(np.ones(len(panel.tickers), dtype=bool), _score_from(ind["ret_126"][i], cols, len(panel.tickers)), N_NAMES, prefer_low=True)

    return _periodic(panel, ends, pick)


def _score_from(ret_row: np.ndarray, cols: np.ndarray, n: int) -> np.ndarray:
    score = np.full(n, np.nan)
    score[cols] = ret_row[cols]
    return score


def build_all(panel: Panel, ind: dict, insider: pd.DataFrame, earn: pd.DataFrame, ups: pd.DataFrame) -> dict[str, list]:
    dates = panel.dates
    months = _month_ends(dates)
    # Quarter-end and year-end are month-ends in those months.
    q_ends = np.array([i for i in months if dates[i].month in (3, 6, 9, 12)])
    y_ends = np.array([i for i in months if dates[i].month == 12])
    return {
        "REV36_Q": build_rev(panel, ind, "ret_756", q_ends),
        "REV60_A": build_rev(panel, ind, "ret_1260", y_ends),
        "RECLAIM": build_reclaim(panel, ind, q_ends),
        "INSIDER": build_insider(panel, ind, insider),
        "PEAD_DOWN": build_pead(panel, ind, earn),
        "UPGRADE": build_upgrade(panel, ind, ups, months),
        "IND_MOM": build_ind_mom(panel, ind, months),
        "GH52": build_gh52(panel, ind, months),
        "BREAKOUT": build_breakout(panel, ind, months),
        "SECTOR_CROSS": build_sector_cross(panel, ind, months),
    }


@dataclass
class _Lot:
    shares: float
    basis: float
    date: pd.Timestamp


@dataclass
class _Pos:
    lots: list[_Lot] = field(default_factory=list)
    cost: float = 0.0
    proceeds: float = 0.0
    entry: pd.Timestamp | None = None

    def shares(self) -> float:
        return sum(lot.shares for lot in self.lots)


def simulate(
    dates: pd.DatetimeIndex,
    price_open: dict[str, np.ndarray],
    price_close: dict[str, np.ndarray],
    schedule: list[tuple[int, dict[str, float]]],
    rf: np.ndarray,
    spy_close: np.ndarray,
    cost_of,
    policy: TaxPolicy,
    equity0: float = SLEEVE,
) -> PathResult:
    """price_* arrays are total-return prices aligned to `dates`."""
    n = len(dates)
    target_at = {i: w for i, w in schedule if 0 <= i < n}
    cash = float(equity0)
    pos: dict[str, _Pos] = {}
    books = _Books()
    trades: list[Trade] = []
    curve = np.full(n, np.nan)
    names_held = []
    invested = []

    def px(store, ticker, i, prev=None):
        arr = store.get(ticker)
        if arr is None or i < 0 or i >= len(arr):
            return prev
        v = float(arr[i])
        if np.isfinite(v) and v > 0:
            return v
        return prev

    def mark(store, i) -> float:
        val = cash
        for t, p in pos.items():
            sh = p.shares()
            if sh <= 0:
                continue
            price = px(store, t, i)
            if price:
                val += sh * price
        return val

    last_close: dict[str, float] = {}

    for i in range(n):
        if i > 0 and cash > 0 and np.isfinite(rf[i - 1]) and rf[i - 1] > 0:
            interest = cash * float(rf[i - 1])
            cash += interest
            books.interest += interest

        # A name whose open is gone is sold at the last close we had.
        _CASH[0] = cash
        for t in list(pos):
            if pos[t].shares() <= 0:
                continue
            if px(price_open, t, i) is None and last_close.get(t):
                _sell(pos[t], t, pos[t].shares(), last_close[t], dates[i], books, policy, trades, spy_close, i, cost_of(t))
        cash = _CASH[0]

        if i in target_at:
            equity = mark(price_open, i)
            cash = _rebalance(
                pos, target_at[i], price_open, i, equity, dates[i], books, policy,
                trades, spy_close, cost_of, cash,
            )

        for t, p in pos.items():
            c = px(price_close, t, i)
            if c:
                last_close[t] = c
        mtm = mark(price_close, i)
        # Year-end tax after the close mark is recorded for the path, then
        # the cash leaves. The next day's mark includes it.
        year_end = i < n - 1 and dates[i].year != dates[i + 1].year
        if policy.enabled and year_end:
            tax = settle_tax(books, policy)
            cash -= tax
            if cash < 0:
                cash = _raise(pos, price_close, i, -cash, dates[i], books, policy, trades, spy_close, cost_of, cash)
            mtm = mark(price_close, i)
        if i == n - 1:
            if policy.enabled:
                for t in list(pos):
                    sh = pos[t].shares()
                    price = px(price_close, t, i) or last_close.get(t)
                    if sh > 0 and price:
                        _sell(pos[t], t, sh, price, dates[i], books, policy, trades, spy_close, i, cost_of(t))
                        cash = _sync_cash(pos[t], cash)
                cash -= settle_tax(books, policy)
                liq = cash
            else:
                liq = mtm
            curve[i] = mtm
        else:
            liq = mtm
            curve[i] = mtm
        held = sum(1 for p in pos.values() if p.shares() > 1e-8)
        names_held.append(held)
        invested.append(1.0 if held else 0.0)
        _ = liq

    equity = pd.Series(curve, index=dates)
    return PathResult(
        name="",
        equity=equity,
        liq=float(liq),
        mtm=float(mtm),
        trades=trades,
        tax_paid=float(books.tax_paid),
        avg_names=float(np.mean(names_held)) if names_held else 0.0,
        time_in=float(np.mean(invested)) if invested else 0.0,
    )


# The sell helper adds proceeds to a cell so the caller can keep one cash number.
_CASH = [0.0]


def _sync_cash(p: _Pos, cash: float) -> float:
    return _CASH[0]


def _sell(p, ticker, qty, raw_px, dt, books, policy, trades, spy_close, i, cost):
    fill = raw_px * (1.0 - cost)
    entry_date = p.entry
    entry_cost = p.cost
    left = min(qty, p.shares())
    sold_proceeds = 0.0
    while left > 1e-10 and p.lots:
        lot = p.lots[0]
        take = min(lot.shares, left)
        gain = take * (fill - lot.basis)
        if (dt - lot.date).days > policy.lt_days:
            books.lt += gain
        else:
            books.st += gain
        lot.shares -= take
        left -= take
        sold_proceeds += take * fill
        if lot.shares <= 1e-10:
            p.lots.pop(0)
    p.proceeds += sold_proceeds
    _CASH[0] += sold_proceeds
    if p.shares() <= 1e-8 and entry_date is not None and entry_cost > 0:
        spy0 = spy_close[max(0, i - 1)] if i > 0 else spy_close[i]
        # SPY over the same calendar span. Entry spy is stored on the position.
        spy_entry = getattr(p, "spy_entry", spy0)
        spy_exit = spy_close[i] if np.isfinite(spy_close[i]) else spy0
        spy_ret = spy_exit / spy_entry - 1.0 if spy_entry and np.isfinite(spy_entry) and spy_entry > 0 and np.isfinite(spy_exit) else np.nan
        trades.append(Trade(
            ticker, entry_date, dt,
            (p.proceeds - entry_cost) / entry_cost,
            float(spy_ret) if np.isfinite(spy_ret) else float("nan"),
            (dt - entry_date).days,
        ))
        p.entry = None
        p.cost = 0.0
        p.proceeds = 0.0
        p.lots.clear()


def _buy(p, qty, fill, dt, spy_px):
    if qty <= 0 or fill <= 0:
        return 0.0
    if p.entry is None or p.shares() <= 1e-10:
        p.entry = dt
        p.cost = 0.0
        p.proceeds = 0.0
        p.spy_entry = spy_px
    p.lots.append(_Lot(qty, fill, dt))
    p.cost += qty * fill
    return qty * fill


def _rebalance(pos, weights, price_open, i, equity, dt, books, policy, trades, spy_close, cost_of, cash):
    _CASH[0] = cash
    # Sells first.
    for t in list(pos):
        price = None
        arr_price = price_open.get(t)
        if arr_price is not None and i < len(arr_price) and np.isfinite(arr_price[i]) and arr_price[i] > 0:
            price = float(arr_price[i])
        if price is None:
            continue
        want_w = float(weights.get(t, 0.0))
        want = want_w * equity / price if price else 0.0
        held = pos[t].shares()
        if want < held - 1e-8:
            _sell(pos[t], t, held - want, price, dt, books, policy, trades, spy_close, i, cost_of(t))
    cash = _CASH[0]
    # Buys, scaled to cash.
    orders = []
    need = 0.0
    for t, w in weights.items():
        if w <= 0:
            continue
        arr = price_open.get(t)
        if arr is None or i >= len(arr) or not np.isfinite(arr[i]) or arr[i] <= 0:
            continue
        price = float(arr[i])
        held = pos.setdefault(t, _Pos()).shares()
        want = w * equity / price
        if want > held + 1e-8:
            fill = price * (1.0 + cost_of(t))
            qty = want - held
            orders.append((t, qty, fill))
            need += qty * fill
    scale = 1.0
    if need > cash > 0:
        scale = cash / need * 0.999
    elif cash <= 0:
        scale = 0.0
    spy_px = float(spy_close[i]) if np.isfinite(spy_close[i]) else float("nan")
    for t, qty, fill in orders:
        spent = _buy(pos[t], qty * scale, fill, dt, spy_px)
        cash -= spent
    _CASH[0] = cash
    return cash


def _raise(pos, price_close, i, dollars, dt, books, policy, trades, spy_close, cost_of, cash):
    """Sell pro-rata to cover a tax bill. One pass; a shortfall stays as less cash."""
    _CASH[0] = cash
    equity = cash
    prices = {}
    for t, p in pos.items():
        arr = price_close.get(t)
        if p.shares() > 0 and arr is not None and np.isfinite(arr[i]) and arr[i] > 0:
            prices[t] = float(arr[i])
            equity += p.shares() * prices[t]
    if equity <= 0:
        return cash
    for t, price in prices.items():
        frac = (pos[t].shares() * price) / equity
        qty = min(pos[t].shares(), (dollars * frac) / price)
        if qty > 0:
            _sell(pos[t], t, qty, price, dt, books, policy, trades, spy_close, i, cost_of(t))
    return _CASH[0]


def run_book(panel: Panel, name: str, schedule, policy: TaxPolicy) -> PathResult:
    opens = {t: panel.adj_open[:, panel.col[t]] for t in panel.tickers}
    closes = {t: panel.adj_close[:, panel.col[t]] for t in panel.tickers}
    # Restrict the price dict to names the schedule actually uses, plus we
    # look up by ticker. Building full dicts is fine.
    res = simulate(
        panel.dates, opens, closes, schedule, panel.rf, panel.spy_close,
        lambda t: COST_STOCK, policy,
    )
    res.name = name
    return res


def run_spy(panel: Panel, policy: TaxPolicy) -> PathResult:
    opens = {"SPY": panel.spy_open}
    closes = {"SPY": panel.spy_close}
    res = simulate(
        panel.dates, opens, closes, [(0, {"SPY": 1.0})], panel.rf, panel.spy_close,
        lambda t: COST_SPY, policy,
    )
    res.name = "SPY"
    return res
