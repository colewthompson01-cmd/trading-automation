"""Round-3 sleeve engine.

Swing entries are decided on the last close of the week and bought at the
next open. Stops and targets are resting orders: a gap through the stop
fills at the open, and a bar that trades both the stop and the target is a
stop. Feature rows for the walk-forward model use only information available
at that same close. The label is the later open-to-open return, and any
training row whose label window reaches into the test year is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research.indicators import week_ends
from research.satellite_backtest import (
    AFTERTAX,
    PRETAX,
    PathResult,
    Trade,
    _Books,
    _lag_return,
    _month_ends,
    _rolling_mean,
    events_to_schedule,
    run_book,
    run_spy,
)
from research.satellite_data import Panel
from research.satellite_backtest import GICS_TO_ETF
from research.satellite_preregister import SECTORS
from research.simulate import settle_tax
from research.sleeve2_preregister import (
    BASE_MAX,
    COST_STOCK,
    DEAD_DAYS,
    MAX_NAMES,
    MIN_DOLLAR_VOL,
    MIN_PRICE,
    ML_DEPTH,
    ML_EMBARGO,
    ML_HORIZON,
    ML_LEAF,
    ML_LR,
    ML_TREES,
    MOM_WINDOW,
    PEAD_HOLD,
    PEAD_SURPRISE_CAP,
    PEAD_SURPRISE_MIN,
    PROX_MIN,
    PYRAMID_ADD,
    PYRAMID_AT,
    RS_PCT_MIN,
    SCORE_MIN,
    SLEEVE,
    STOP,
    TARGET,
    TIME_STOP,
    TOP_SECTORS,
    VOL_MULT,
)


def resolve_bar(o: float, h: float, l: float, stop: float, target: float):
    """Resting stop and target. None means the position stays open."""
    if not np.isfinite(o):
        return None
    if o <= stop:
        return o, "stop_gap"
    if o >= target:
        return o, "target_gap"
    if np.isfinite(l) and l <= stop:
        return stop, "stop"
    if np.isfinite(h) and h >= target:
        return target, "target"
    return None


def _rsi(close: np.ndarray, n: int = 14) -> np.ndarray:
    delta = np.diff(close, axis=0, prepend=np.nan)
    gain = np.where(np.isfinite(delta), np.maximum(delta, 0.0), np.nan)
    loss = np.where(np.isfinite(delta), np.maximum(-delta, 0.0), np.nan)
    ag = pd.DataFrame(gain).rolling(n, min_periods=n).mean().to_numpy()
    al = pd.DataFrame(loss).rolling(n, min_periods=n).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = ag / np.where(al > 0, al, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _tr(high, low, close) -> np.ndarray:
    prev = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    parts = np.stack([high - low, np.abs(high - prev), np.abs(low - prev)], axis=0)
    return np.nanmax(parts, axis=0)


def build_features(panel: Panel) -> dict:
    c = panel.adj_close
    h = panel.high
    lo = panel.low
    cl = panel.close
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(cl > 0, c / cl, np.nan)
    h_adj = h * scale
    l_adj = lo * scale
    dvol = _rolling_mean(cl * panel.volume, 20)
    sma50 = _rolling_mean(c, 50)
    sma200 = _rolling_mean(c, 200)
    ret20 = _lag_return(c, 20)
    ret126 = _lag_return(c, 126)
    ret252 = _lag_return(c, 252)
    rsi = _rsi(c, 14)
    tr = _tr(h_adj, l_adj, c)
    atr_recent = pd.DataFrame(tr).rolling(10, min_periods=10).mean().to_numpy()
    atr_prior = pd.DataFrame(tr).shift(10).rolling(20, min_periods=20).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        atr_comp = atr_recent / np.where(atr_prior > 0, atr_prior, np.nan)
    hi252 = pd.DataFrame(h_adj).rolling(252, min_periods=252).max().to_numpy()
    hi20 = pd.DataFrame(h_adj).rolling(20, min_periods=20).max().to_numpy()
    lo20 = pd.DataFrame(l_adj).rolling(20, min_periods=20).min().to_numpy()
    vol_prior = pd.DataFrame(panel.volume).shift(1).rolling(50, min_periods=50).mean().to_numpy()
    spy126 = _lag_return(panel.spy_close.reshape(-1, 1), 126)[:, 0]
    spy252 = _lag_return(panel.spy_close.reshape(-1, 1), 252)[:, 0]
    etf_ret = {}
    for s in SECTORS:
        px = panel.sector_px[s][0]
        etf_ret[s] = _lag_return(px.reshape(-1, 1), 126)[:, 0]
    sec_of = np.array([GICS_TO_ETF.get(s, "") for s in panel.sector], dtype=object)
    rets = np.log(np.where(c > 0, c, np.nan))
    rets = np.diff(rets, axis=0, prepend=np.nan)
    vol63 = pd.DataFrame(rets).rolling(63, min_periods=63).std().to_numpy() * np.sqrt(252)
    return {
        "dvol": dvol, "sma50": sma50, "sma200": sma200,
        "ret20": ret20, "ret126": ret126, "ret252": ret252,
        "rsi": rsi, "atr_comp": atr_comp, "hi252": hi252,
        "hi20": hi20, "lo20": lo20, "vol_prior": vol_prior,
        "spy126": spy126, "spy252": spy252, "etf_ret": etf_ret,
        "sec_of": sec_of, "vol63": vol63,
    }


def _score_row(f: dict, i: int) -> np.ndarray:
    """Published swing score at one close. NaN where it cannot be computed."""
    sma200 = f["sma200"][i]
    sma50 = f["sma50"][i]
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = (sma50 - sma200) / np.where(sma200 > 0, sma200, np.nan)
    trend = np.clip(spread / 0.20 * 100.0, 0.0, 100.0)
    rs6 = f["ret126"][i] - f["spy126"][i]
    rs6s = np.clip((rs6 + 0.05) / 0.35 * 100.0, 0.0, 100.0)
    ret4 = f["ret20"][i]
    quiet = np.where(
        ret4 <= 0.02, 100.0,
        np.where(ret4 <= 0.08, 100.0 - (ret4 - 0.02) / 0.06 * 70.0,
                 np.maximum(0.0, 30.0 - (ret4 - 0.08) / 0.07 * 30.0)),
    )
    atr = np.clip((1.2 - f["atr_comp"][i]) / 0.6 * 100.0, 0.0, 100.0)
    rsi = f["rsi"][i]
    rsi_s = np.where((rsi >= 40) & (rsi <= 55), 100.0,
             np.where(((rsi >= 35) & (rsi < 40)) | ((rsi > 55) & (rsi <= 62)), 60.0,
             np.where((rsi > 62) & (rsi <= 68), 20.0, 0.0)))
    rs1 = f["ret252"][i] - f["spy252"][i]
    rs1s = np.clip((rs1 + 0.05) / 0.50 * 100.0, 0.0, 100.0)
    rs1s = np.where(np.isfinite(rs1), rs1s, 50.0)
    score = (trend * 0.25 + rs6s * 0.20 + quiet * 0.20 + atr * 0.15
             + rsi_s * 0.10 + rs1s * 0.10)
    return score


def _base_mask(panel: Panel, f: dict, i: int, score: np.ndarray) -> np.ndarray:
    c = panel.adj_close[i]
    return (
        panel.member[i]
        & np.isfinite(c) & (panel.close[i] >= MIN_PRICE)
        & np.isfinite(f["dvol"][i]) & (f["dvol"][i] >= MIN_DOLLAR_VOL)
        & np.isfinite(f["sma200"][i]) & (c > f["sma200"][i])
        & np.isfinite(f["sma50"][i]) & (f["sma50"][i] > f["sma200"][i])
        & np.isfinite(f["rsi"][i]) & (f["rsi"][i] < 68)
        & np.isfinite(f["ret20"][i]) & (f["ret20"][i] < 0.15)
        & np.isfinite(score) & (score >= SCORE_MIN)
    )


def _rs_percentile(f: dict, panel: Panel, i: int) -> np.ndarray:
    rs = f["ret126"][i] - f["spy126"][i]
    mask = panel.member[i] & np.isfinite(rs)
    out = np.full(rs.shape, np.nan)
    idx = np.flatnonzero(mask)
    if len(idx) < 30:
        return out
    order = rs[idx].argsort().argsort().astype(float)
    out[idx] = order / (len(idx) - 1) * 100.0
    return out


def _top_sectors(f: dict, i: int) -> set[str]:
    ranks = []
    for s in SECTORS:
        r = f["etf_ret"][s][i]
        if np.isfinite(r):
            ranks.append((float(r), s))
    ranks.sort(reverse=True)
    return {s for _, s in ranks[:TOP_SECTORS]}


def _ranked(score: np.ndarray, mask: np.ndarray) -> list[int]:
    idx = np.flatnonzero(mask & np.isfinite(score))
    if len(idx) == 0:
        return []
    order = idx[np.argsort(-score[idx])]
    return [int(j) for j in order]


def week_picks(panel: Panel, f: dict, kind: str) -> dict[int, list[int]]:
    """kind is 'pit' or 'plus'. Map week-end iloc -> best-first column list."""
    weeks = np.flatnonzero(week_ends(panel.dates).to_numpy())
    out = {}
    for i in weeks:
        i = int(i)
        score = _score_row(f, i)
        mask = _base_mask(panel, f, i, score)
        if kind == "plus":
            pct = _rs_percentile(f, panel, i)
            with np.errstate(divide="ignore", invalid="ignore"):
                prox = panel.adj_close[i] / f["hi252"][i]
                base = (f["hi20"][i] - f["lo20"][i]) / panel.adj_close[i]
            hot = _top_sectors(f, i)
            in_hot = np.array([s in hot for s in f["sec_of"]], dtype=bool)
            mask = (
                mask
                & np.isfinite(pct) & (pct >= RS_PCT_MIN)
                & np.isfinite(prox) & (prox >= PROX_MIN)
                & np.isfinite(base) & (base <= BASE_MAX) & (base > 0)
                & np.isfinite(f["vol_prior"][i])
                & (panel.volume[i] > VOL_MULT * f["vol_prior"][i])
                & in_hot
            )
        out[i] = _ranked(score, mask)
    return out


@dataclass
class _Slot:
    j: int
    ticker: str
    shares: float
    initial_shares: float
    entry_i: int
    entry_open: float
    stop: float
    target: float
    pyramided: bool = False
    exit_next: bool = False
    cost_basis: float = 0.0
    spent: float = 0.0
    proceeds: float = 0.0
    entry_date: pd.Timestamp | None = None
    spy_entry: float = np.nan


def simulate_swing(
    panel: Panel,
    picks: dict[int, list[int]],
    start: str,
    end: str,
    *,
    pyramid: bool,
    dead_money: bool,
    policy,
) -> PathResult:
    dates = panel.dates
    a = int(dates.searchsorted(pd.Timestamp(start)))
    b = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    cash = float(SLEEVE)
    book = _Books()
    positions: list[_Slot] = []
    trades: list[Trade] = []
    curve = []
    held_counts = []
    week = set(picks)

    def price(arr, i, j):
        if i < 0 or i >= len(dates):
            return None
        v = float(arr[i, j])
        return v if np.isfinite(v) and v > 0 else None

    def sell(slot: _Slot, raw_px: float, i: int, reason: str, qty: float | None = None):
        nonlocal cash
        if slot.shares <= 0 or not np.isfinite(raw_px) or raw_px <= 0:
            return
        qty = slot.shares if qty is None else min(float(qty), slot.shares)
        if qty <= 0:
            return
        fill = raw_px * (1.0 - COST_STOCK)
        basis_ps = slot.cost_basis / slot.shares if slot.shares else fill
        gain = qty * (fill - basis_ps)
        held_days = int((dates[i] - slot.entry_date).days) if slot.entry_date is not None else 0
        if held_days > 365:
            book.lt += gain
        else:
            book.st += gain
        cash += qty * fill
        slot.proceeds += qty * fill
        slot.cost_basis -= basis_ps * qty
        slot.shares -= qty
        _ = reason
        if slot.shares > 1e-6:
            return
        slot.shares = 0.0
        spy_exit = float(panel.spy_close[min(i, len(dates) - 1)])
        spy_ret = (spy_exit / slot.spy_entry - 1.0) if slot.spy_entry and np.isfinite(slot.spy_entry) and slot.spy_entry > 0 and np.isfinite(spy_exit) else np.nan
        ret = (slot.proceeds / slot.spent - 1.0) if slot.spent > 0 else np.nan
        trades.append(Trade(
            slot.ticker, slot.entry_date, dates[min(i, len(dates) - 1)],
            float(ret), float(spy_ret) if np.isfinite(spy_ret) else float("nan"), held_days,
        ))

    for i in range(a, b + 1):
        if i > a and cash > 0 and np.isfinite(panel.rf[i - 1]) and panel.rf[i - 1] > 0:
            interest = cash * float(panel.rf[i - 1])
            cash += interest
            book.interest += interest
        # Queued exits, then gap stops, then pyramids, then new entries, then intraday.
        still = []
        for slot in positions:
            o = price(panel.adj_open, i, slot.j)
            if slot.exit_next and o is not None:
                sell(slot, o, i, "time")
                continue
            if o is None:
                # Series ended. Exit at the last close we can see.
                c = price(panel.adj_close, i - 1, slot.j) if i > 0 else None
                if c is not None:
                    sell(slot, c, i, "delist")
                continue
            if o <= slot.stop:
                sell(slot, o, i, "stop_gap")
                continue
            if o >= slot.target:
                sell(slot, o, i, "target_gap")
                continue
            still.append(slot)
        positions = still

        if pyramid:
            still = []
            for slot in positions:
                if slot.pyramided or not getattr(slot, "queue_add", False):
                    still.append(slot)
                    continue
                o = price(panel.adj_open, i, slot.j)
                add = slot.initial_shares * PYRAMID_ADD
                cost = add * o * (1.0 + COST_STOCK) if o else np.inf
                if o is not None and cost <= cash and add > 0:
                    cash -= cost
                    slot.shares += add
                    slot.cost_basis += cost
                    slot.spent += cost
                    slot.pyramided = True
                slot.queue_add = False
                still.append(slot)
            positions = still

        if (i - 1) in week and i - 1 >= a:
            held = {slot.j for slot in positions}
            slots = MAX_NAMES - len(positions)
            new = [j for j in picks.get(i - 1, []) if j not in held][: max(slots, 0)]
            if new and cash > 1:
                each = cash / len(new)
                for j in new:
                    o = price(panel.adj_open, i, j)
                    if o is None:
                        continue
                    fill = o * (1.0 + COST_STOCK)
                    shares = each / fill
                    if shares * fill > cash:
                        shares = cash / fill * 0.999
                    if shares <= 0 or cash < shares * fill:
                        continue
                    spent = shares * fill
                    cash -= spent
                    positions.append(_Slot(
                        j=j, ticker=panel.tickers[j], shares=shares, initial_shares=shares,
                        entry_i=i, entry_open=o, stop=o * (1.0 - STOP), target=o * (1.0 + TARGET),
                        cost_basis=spent, spent=spent, entry_date=dates[i],
                        spy_entry=float(panel.spy_open[i]) if np.isfinite(panel.spy_open[i]) else np.nan,
                    ))

        still = []
        for slot in positions:
            h = price(panel.high, i, slot.j)
            l = price(panel.low, i, slot.j)
            # Stops are on the adjusted scale. Use adjusted high/low.
            # panel.high is raw. Rebuild the adjusted bar from the close scale.
            c_raw = price(panel.close, i, slot.j)
            c_adj = price(panel.adj_close, i, slot.j)
            scale = (c_adj / c_raw) if c_raw and c_adj else 1.0
            hh = h * scale if h else np.nan
            ll = l * scale if l else np.nan
            o = price(panel.adj_open, i, slot.j)
            hit = resolve_bar(o if o else np.nan, hh, ll, slot.stop, slot.target)
            # The open was already checked. resolve_bar will see it again.
            # A gap exit would double-sell. Skip if the open already passed the level
            # and we are still here, which means the open did not breach (we continued).
            if hit is not None and o is not None and hit[0] == o and (o <= slot.stop or o >= slot.target):
                hit = None
            if hit is not None:
                # Intraday stop/target only. Recompute without treating a
                # non-gap open as an exit.
                if np.isfinite(ll) and ll <= slot.stop:
                    sell(slot, slot.stop, i, "stop")
                    continue
                if np.isfinite(hh) and hh >= slot.target:
                    sell(slot, slot.target, i, "target")
                    continue
            still.append(slot)
        positions = still

        for slot in positions:
            c = price(panel.adj_close, i, slot.j)
            held = i - slot.entry_i
            if c is None:
                continue
            if held >= TIME_STOP:
                slot.exit_next = True
            elif dead_money and held >= DEAD_DAYS and c < slot.entry_open:
                slot.exit_next = True
            if pyramid and (not slot.pyramided) and c >= slot.entry_open * (1.0 + PYRAMID_AT):
                slot.queue_add = True

        def marked() -> float:
            val = cash
            for slot in positions:
                c = price(panel.adj_close, i, slot.j)
                if c and slot.shares > 0:
                    val += slot.shares * c
            return val

        def _cover_tax():
            nonlocal cash
            need = -cash
            valued = []
            for slot in positions:
                px = price(panel.adj_close, i, slot.j)
                if px and slot.shares > 0:
                    valued.append((slot, px, slot.shares * px))
            gross = sum(v for _, _, v in valued)
            if gross <= 0:
                return
            for slot, px, v in valued:
                qty = (need * (v / gross)) / (px * (1.0 - COST_STOCK))
                sell(slot, px, i, "tax", qty)
            positions[:] = [slot for slot in positions if slot.shares > 1e-6]

        mtm = marked()
        if i < b and dates[i].year != dates[i + 1].year and policy.enabled:
            tax = settle_tax(book, policy)
            cash -= tax
            if cash < -1e-6:
                _cover_tax()
            mtm = marked()
        curve.append((dates[i], mtm))
        held_counts.append(len(positions))

    # The last partial year is taxed at the window boundary. Open shares are
    # sold at that close first, so the gain is in the bill. The curve above
    # stays the pre-sale mark; pretax wealth uses that mark.
    if positions:
        last_i = b
        for slot in list(positions):
            c = price(panel.adj_close, last_i, slot.j)
            if c and slot.shares > 0:
                sell(slot, c, last_i, "window")
    if policy.enabled:
        cash -= settle_tax(book, policy)
    equity = pd.Series({d: v for d, v in curve})
    if policy.enabled:
        liq = cash
    else:
        liq = float(equity.iloc[-1]) if len(equity) else cash
    return PathResult(
        name="",
        equity=equity,
        liq=float(liq),
        mtm=float(equity.iloc[-1]) if len(equity) else float(SLEEVE),
        trades=[t for t in trades if np.isfinite(t.ret)],
        tax_paid=float(book.tax_paid),
        avg_names=float(np.mean(held_counts)) if held_counts else 0.0,
        time_in=float(np.mean([1.0 if n else 0.0 for n in held_counts])) if held_counts else 0.0,
    )


def build_pead_strong(panel: Panel, f: dict, earn: pd.DataFrame) -> list:
    if earn is None or earn.empty:
        return []
    dates = panel.dates
    e = earn[earn["ticker"].isin(set(panel.tickers))].copy()
    e = e[e["surprise"].between(PEAD_SURPRISE_MIN, PEAD_SURPRISE_CAP)]
    e = e[e["reported"].notna()]
    events = []
    col = panel.col
    for row in e.itertuples(index=False):
        if row.ticker not in col:
            continue
        j = col[row.ticker]
        day = pd.Timestamp(row.earn_date)
        if day.tzinfo is not None:
            day = day.tz_convert("America/New_York").tz_localize(None)
        day = day.normalize()
        loc = int(dates.searchsorted(np.datetime64(day)))
        if loc >= len(dates):
            continue
        react = loc + 1 if loc < len(dates) and dates[loc].normalize() == day else loc
        if react <= 0 or react >= len(dates) - 1:
            continue
        c0 = panel.adj_close[react - 1, j]
        c1 = panel.adj_close[react, j]
        if not (np.isfinite(c0) and np.isfinite(c1) and c0 > 0 and c1 / c0 - 1.0 > 0):
            continue
        if not panel.member[react, j]:
            continue
        if not np.isfinite(panel.close[react, j]) or panel.close[react, j] < MIN_PRICE:
            continue
        dv = f["dvol"][react, j]
        if not np.isfinite(dv) or dv < MIN_DOLLAR_VOL:
            continue
        entry = react + 1
        exit_ = min(entry + PEAD_HOLD, len(dates) - 1)
        events.append((row.ticker, entry, exit_))
    return events_to_schedule(panel, events)


def build_low_vol(panel: Panel, f: dict) -> list:
    from research.satellite_backtest import _periodic
    months = _month_ends(panel.dates)

    def pick(i: int) -> np.ndarray:
        vol = f["vol63"][i]
        ok = (
            panel.member[i]
            & np.isfinite(panel.close[i]) & (panel.close[i] >= MIN_PRICE)
            & np.isfinite(f["dvol"][i]) & (f["dvol"][i] >= MIN_DOLLAR_VOL)
            & np.isfinite(vol)
        )
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            return idx
        order = idx[np.argsort(vol[idx])]
        return order[:MAX_NAMES]

    return _periodic(panel, months, pick)


def build_mom_trend(panel: Panel, f: dict) -> list:
    from research.satellite_backtest import _periodic
    months = _month_ends(panel.dates)

    def pick(i: int) -> np.ndarray:
        vol = f["vol63"][i]
        c = panel.adj_close[i]
        ok = (
            panel.member[i]
            & np.isfinite(c) & (panel.close[i] >= MIN_PRICE)
            & np.isfinite(f["dvol"][i]) & (f["dvol"][i] >= MIN_DOLLAR_VOL)
            & np.isfinite(f["sma200"][i]) & (c > f["sma200"][i])
            & np.isfinite(f["ret126"][i])
            & np.isfinite(vol)
        )
        idx = np.flatnonzero(ok)
        if len(idx) < 10:
            return np.array([], dtype=int)
        med = np.median(vol[idx])
        ok2 = ok & (vol <= med)
        idx = np.flatnonzero(ok2)
        if len(idx) == 0:
            return idx
        order = idx[np.argsort(-f["ret126"][i, idx])]
        return order[:MAX_NAMES]

    return _periodic(panel, months, pick)


def build_halloween(panel: Panel) -> list:
    """In SPY from the first session of November through the first session of May."""
    dates = panel.dates
    sched = []
    prev_in = False
    for i, dt in enumerate(dates):
        inn = dt.month in (11, 12, 1, 2, 3, 4)
        if inn != prev_in:
            sched.append((i, {"SPY": 1.0} if inn else {}))
            prev_in = inn
    return sched


def build_ml_picks(panel: Panel, f: dict) -> dict[int, list[int]]:
    """Walk-forward gradient boosting. Fixed hyperparameters. No search."""
    from sklearn.ensemble import GradientBoostingRegressor

    weeks = [int(i) for i in np.flatnonzero(week_ends(panel.dates).to_numpy())]
    rows = []
    for i in weeks:
        if i + 1 + ML_HORIZON >= len(panel.dates):
            continue
        score = _score_row(f, i)
        mask = _base_mask(panel, f, i, score)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        entry = panel.adj_open[i + 1, idx]
        exit_ = panel.adj_open[i + 1 + ML_HORIZON, idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(entry > 0, exit_ / entry - 1.0, np.nan)
        pct = _rs_percentile(f, panel, i)
        with np.errstate(divide="ignore", invalid="ignore"):
            prox = panel.adj_close[i, idx] / f["hi252"][i, idx]
            base = (f["hi20"][i, idx] - f["lo20"][i, idx]) / panel.adj_close[i, idx]
            volr = panel.volume[i, idx] / f["vol_prior"][i, idx]
        hot = _top_sectors(f, i)
        sec_flag = np.array([1.0 if f["sec_of"][j] in hot else 0.0 for j in idx])
        x = np.column_stack([
            score[idx], pct[idx], prox, base, volr, sec_flag,
            f["rsi"][i, idx], f["ret20"][i, idx], f["ret126"][i, idx],
            f["atr_comp"][i, idx],
        ])
        good = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        for k in np.flatnonzero(good):
            rows.append((i, int(idx[k]), x[k], float(y[k]), i + 1 + ML_HORIZON))
    if len(rows) < 500:
        return {i: [] for i in weeks}

    by_year: dict[int, list[int]] = {}
    for i in weeks:
        entry_i = i + 1
        if entry_i >= len(panel.dates):
            continue
        by_year.setdefault(int(panel.dates[entry_i].year), []).append(i)

    picks = {i: [] for i in weeks}
    # Pre-stack for fancy indexing.
    feat = np.vstack([r[2] for r in rows])
    label = np.array([r[3] for r in rows])
    signal_i = np.array([r[0] for r in rows])
    exit_i = np.array([r[4] for r in rows])
    col_i = np.array([r[1] for r in rows])

    for year, test_weeks in sorted(by_year.items()):
        if year < 2004:
            continue
        year_start = int(panel.dates.searchsorted(pd.Timestamp(f"{year}-01-01")))
        train = exit_i < year_start
        # Embargo is already in exit_i < year_start, since the label consumes
        # ML_HORIZON sessions. ML_EMBARGO is that horizon. Keep the name honest.
        _ = ML_EMBARGO
        if int(train.sum()) < 800:
            continue
        model = GradientBoostingRegressor(
            max_depth=ML_DEPTH, n_estimators=ML_TREES, learning_rate=ML_LR,
            min_samples_leaf=ML_LEAF, subsample=0.8, random_state=0,
        )
        model.fit(feat[train], label[train])
        for i in test_weeks:
            if int(panel.dates[min(i + 1, len(panel.dates) - 1)].year) != year:
                continue
            score = _score_row(f, i)
            mask = _base_mask(panel, f, i, score)
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                continue
            pct = _rs_percentile(f, panel, i)
            with np.errstate(divide="ignore", invalid="ignore"):
                prox = panel.adj_close[i, idx] / f["hi252"][i, idx]
                base = (f["hi20"][i, idx] - f["lo20"][i, idx]) / panel.adj_close[i, idx]
                volr = panel.volume[i, idx] / f["vol_prior"][i, idx]
            hot = _top_sectors(f, i)
            sec_flag = np.array([1.0 if f["sec_of"][j] in hot else 0.0 for j in idx])
            x = np.column_stack([
                score[idx], pct[idx], prox, base, volr, sec_flag,
                f["rsi"][i, idx], f["ret20"][i, idx], f["ret126"][i, idx],
                f["atr_comp"][i, idx],
            ])
            ok = np.all(np.isfinite(x), axis=1)
            if not np.any(ok):
                continue
            pred = np.full(len(idx), -np.inf)
            pred[ok] = model.predict(x[ok])
            order = np.argsort(-pred)
            picks[i] = [int(idx[k]) for k in order if np.isfinite(pred[k])]
    _ = (signal_i, col_i)
    return picks


def slice_schedule(schedule, dates, start, end):
    a = int(dates.searchsorted(pd.Timestamp(start)))
    b = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    in_force = {}
    mapped = []
    has_zero = False
    for i, w in schedule:
        if i < a:
            in_force = w
        elif i <= b:
            mapped.append((i - a, w))
            if i == a:
                has_zero = True
    if not has_zero:
        mapped.insert(0, (0, in_force))
    return a, b, mapped
