"""Point-in-time features, winner labels, and the train-only rule pick.

Nothing in the ranking reads a price from 2018 or later. The test applies
the lists this module returns. It does not rank again.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.early_preregister import (
    CONJ_MIN,
    FORWARD,
    MAX_MULTIPLE,
    MENU,
    MIN_DOLLAR_VOL,
    MIN_FORWARD,
    MIN_NAMES_FOR_RS,
    MIN_PRICE,
    MIN_RUN_DAYS,
    N_MIN,
    WIN_THRESHOLD,
)
from research.indicators import week_ends
from research.satellite_backtest import GICS_TO_ETF
from research.satellite_data import Panel
from research.satellite_preregister import SECTORS


def forward_max(close: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Max of close[t+1 : t+1+window], NaN when fewer than min_periods exist.

    Today's close is not in the window. A later print cannot move an earlier
    value except through this forward look, and this function is only used
    to label winners, never as a feature.
    """
    arr = np.asarray(close, dtype=float)
    single = arr.ndim == 1
    if single:
        arr = arr.reshape(-1, 1)
    rev = pd.DataFrame(arr[::-1])
    incl = rev.rolling(window, min_periods=min_periods).max().to_numpy()[::-1]
    out = np.full(arr.shape, np.nan)
    out[:-1] = incl[1:]
    return out[:, 0] if single else out


def find_episodes(close: np.ndarray, fwd: np.ndarray, threshold: float) -> list[dict]:
    """Non-overlapping runs. The trough is the last print at the low."""
    close = np.asarray(close, dtype=float)
    fwd = np.asarray(fwd, dtype=float)
    n = len(close)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(close > 0, fwd / close - 1.0, np.nan)
    seed = (
        np.isfinite(gain)
        & (gain >= threshold)
        & (gain <= MAX_MULTIPLE)
        & np.isfinite(close)
        & (close > 0)
    )
    episodes = []
    t = 0
    while t < n:
        if not seed[t]:
            t += 1
            continue
        u = t
        while u + 1 < n and seed[u + 1]:
            u += 1
        segment = close[t:u + 1]
        # Last occurrence of the minimum. A flat base launches on its last day.
        trough = u - int(np.nanargmin(segment[::-1]))
        end = min(n, trough + 1 + FORWARD)
        if end - (trough + 1) < MIN_RUN_DAYS:
            t = u + 1
            continue
        future = close[trough + 1:end]
        if not np.isfinite(future).any():
            t = u + 1
            continue
        peak = trough + 1 + int(np.nanargmax(future))
        if peak - trough < MIN_RUN_DAYS:
            t = max(u + 1, trough + 1)
            continue
        c0 = float(close[trough])
        c1 = float(close[peak])
        if not np.isfinite(c0) or c0 <= 0 or not np.isfinite(c1):
            t = u + 1
            continue
        g = c1 / c0 - 1.0
        if g > MAX_MULTIPLE:
            # A bad print. Step one day so the real run after it can still be seen.
            t = trough + 1
            continue
        if g < threshold:
            t = max(peak, u + 1)
            continue
        plus25 = None
        plus50 = None
        level25 = 1.25 * c0
        level50 = 1.50 * c0
        for k in range(trough + 1, peak + 1):
            px = close[k]
            if not np.isfinite(px):
                continue
            if plus25 is None and px >= level25:
                plus25 = k
            if plus50 is None and px >= level50:
                plus50 = k
            if plus25 is not None and plus50 is not None:
                break
        episodes.append({
            "trough": int(trough),
            "plus25": None if plus25 is None else int(plus25),
            "plus50": None if plus50 is None else int(plus50),
            "peak": int(peak),
            "gain": float(g),
            "open_ended": bool(trough + FORWARD >= n),
        })
        t = peak
    return episodes


def _rolling_mean(a: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(n, min_periods=n).mean().to_numpy()


def _rolling_max(a: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(n, min_periods=n).max().to_numpy()


def _rolling_std(a: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(n, min_periods=n).std().to_numpy()


def _prior_max(a: np.ndarray, n: int) -> np.ndarray:
    """Max of the prior n bars, excluding today."""
    return pd.DataFrame(a).shift(1).rolling(n, min_periods=n).max().to_numpy()


def _expanding_prior_max(a: np.ndarray, min_hist: int) -> np.ndarray:
    """Max of every bar before today, NaN until min_hist prior bars exist."""
    # shift so today is excluded, then expanding max.
    prior = pd.DataFrame(a).shift(1)
    mx = prior.expanding(min_periods=min_hist).max().to_numpy()
    return mx


def week_end_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    return week_ends(pd.DatetimeIndex(dates)).to_numpy()


def compute_technicals(
    adj_close: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    volume: np.ndarray,
    week_end: np.ndarray,
) -> dict:
    """Features that belong to one price series. No cross-section, no events."""
    c = adj_close
    prev = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(np.isfinite(c) & np.isfinite(prev) & (c > prev), volume, 0.0)
        down = np.where(np.isfinite(c) & np.isfinite(prev) & (c < prev), volume, 0.0)
        direction = np.where(np.isfinite(c) & np.isfinite(prev), np.sign(c - prev), 0.0)
        logret = np.where((c > 0) & (prev > 0), np.log(c / prev), np.nan)
    up_sum = _rolling_mean(up, 20) * 20.0
    down_sum = _rolling_mean(down, 20) * 20.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ud = np.where(down_sum > 0, up_sum / down_sum, np.where(up_sum > 0, np.inf, np.nan))
    obv = np.cumsum(np.where(np.isfinite(volume), direction * np.nan_to_num(volume, nan=0.0), 0.0), axis=0)
    obv_ma = _rolling_mean(obv, 50)
    vol_prior = pd.DataFrame(volume).shift(1).rolling(50, min_periods=50).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = np.where(vol_prior > 0, volume / vol_prior, np.nan)
    hi252_prior = _prior_max(high_adj, 252)
    hi756_prior = _prior_max(high_adj, 756)
    ath_prior = _expanding_prior_max(high_adj, 756)
    hi252_incl = _rolling_max(high_adj, 252)
    sma50 = _rolling_mean(c, 50)
    sma200 = _rolling_mean(c, 200)
    std20 = _rolling_std(logret, 20)
    std126 = _rolling_std(logret, 126)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_x = np.where(std126 > 0, std20 / std126, np.nan)
        dist_high = np.where(hi252_incl > 0, c / hi252_incl, np.nan)
    tr_parts = np.stack([
        high_adj - low_adj,
        np.abs(high_adj - prev),
        np.abs(low_adj - prev),
    ], axis=0)
    tr = np.nanmax(tr_parts, axis=0)
    atr = _rolling_mean(tr, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        atr_pct = np.where(c > 0, atr / c, np.nan)
    ret126 = np.full(c.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        base = c[:-126]
        ret126[126:] = np.where(base > 0, c[126:] / base - 1.0, np.nan)

    up_weeks = _up_weeks(c, week_end)
    return {
        "ret126": ret126,
        "dist_high": dist_high,
        "vol_ratio": vol_ratio,
        "ud_ratio": ud,
        "vol_expand_ratio": vol_x,
        "atr_pct": atr_pct,
        "up_weeks": up_weeks,
        "sma50": sma50,
        "sma200": sma200,
        "new_high_252": np.isfinite(hi252_prior) & np.isfinite(c) & (c >= hi252_prior),
        "new_high_756": np.isfinite(hi756_prior) & np.isfinite(c) & (c >= hi756_prior),
        "ath": np.isfinite(ath_prior) & np.isfinite(c) & (c >= ath_prior),
        "near_high": np.isfinite(dist_high) & (dist_high >= 0.98),
        "ma_stack": np.isfinite(c) & np.isfinite(sma50) & np.isfinite(sma200) & (c > sma50) & (sma50 > sma200),
        "vol_2x": np.isfinite(vol_ratio) & (vol_ratio >= 2.0),
        "vol_1_5": np.isfinite(vol_ratio) & (vol_ratio >= 1.5),
        "accum": (np.isfinite(ud) & (ud >= 1.5)) | np.isinf(ud),
        "obv_up": np.isfinite(obv) & np.isfinite(obv_ma) & (obv > obv_ma),
        "vol_expand": np.isfinite(vol_x) & (vol_x >= 1.25),
        "up_weeks_3": up_weeks >= 3,
    }


def _up_weeks(close: np.ndarray, week_end: np.ndarray) -> np.ndarray:
    """How many of the last four completed weeks closed up. Held through the week."""
    n, m = close.shape
    out = np.full((n, m), np.nan)
    idx = np.flatnonzero(week_end)
    if len(idx) < 5:
        return out
    we = close[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        wret = we[1:] / we[:-1] - 1.0
    # wret[k] is the return of week-end idx[k+1] versus idx[k].
    count = np.full((len(idx), m), np.nan)
    up = np.isfinite(wret) & (wret > 0)
    finite = np.isfinite(wret)
    csum = np.cumsum(up, axis=0)
    cfin = np.cumsum(finite, axis=0)
    for k in range(len(idx) - 1):
        # four returns ending at this week: wret[k-3:k+1] if k >= 3
        if k < 3:
            continue
        total = csum[k] - (csum[k - 4] if k >= 4 else 0)
        got = cfin[k] - (cfin[k - 4] if k >= 4 else 0)
        # window wret[k-3]..wret[k] is 4 observations. csum[k] - csum[k-4] excludes
        # index k-4 and includes k-3..k. When k == 3, csum[3] is four points (0..3). Good.
        good = got == 4
        count[k + 1, good] = total[good]
    out[idx] = count
    # Carry the completed count forward so a mid-week snapshot does not use the future.
    last = np.full(m, np.nan)
    for i in range(n):
        if week_end[i] and np.isfinite(out[i]).any():
            row = out[i]
            take = np.isfinite(row)
            last = np.where(take, row, last)
            out[i] = last
        else:
            out[i] = last
    return out


def _rs_percentile(ret: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    n, m = ret.shape
    out = np.full((n, m), np.nan)
    for i in range(n):
        mask = eligible[i] & np.isfinite(ret[i])
        idx = np.flatnonzero(mask)
        if len(idx) < MIN_NAMES_FOR_RS:
            continue
        order = ret[i, idx].argsort().argsort().astype(float)
        out[i, idx] = order / (len(idx) - 1) * 100.0
    return out


def _sector_tables(panel: Panel, ret126_stock: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-two flag, sector rank (1 is strongest), and the ETF return used."""
    n = len(panel.dates)
    m = len(panel.tickers)
    sec_of = np.array([GICS_TO_ETF.get(s, "") for s in panel.sector], dtype=object)
    etf_ret = {}
    for s in SECTORS:
        px = panel.sector_px[s][0]
        r = np.full(n, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            r[126:] = np.where(px[:-126] > 0, px[126:] / px[:-126] - 1.0, np.nan)
        etf_ret[s] = r
    top2 = np.zeros((n, m), dtype=bool)
    rank = np.full((n, m), np.nan)
    sec_index = {s: k for k, s in enumerate(SECTORS)}
    col_sec = np.array([sec_index.get(s, -1) for s in sec_of], dtype=int)
    rets = np.column_stack([etf_ret[s] for s in SECTORS])  # (n, 9)
    for i in range(n):
        vals = rets[i]
        finite = np.isfinite(vals)
        if int(finite.sum()) < 2:
            continue
        order = np.argsort(np.where(finite, -vals, np.inf))
        rnk = np.full(len(SECTORS), np.nan)
        place = 1.0
        for k in order:
            if not finite[k]:
                break
            rnk[k] = place
            place += 1.0
        leaders = rnk <= 2
        js = np.flatnonzero(col_sec >= 0)
        if len(js):
            mapped = col_sec[js]
            top2[i, js] = leaders[mapped]
            rank[i, js] = rnk[mapped]
    _ = ret126_stock
    return top2, rank, rets


def _event_flags(panel: Panel, volume_ratio: np.ndarray, earn: pd.DataFrame, ups: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """Earnings-gap and upgrade flags. Both are False where the feed is silent."""
    n = len(panel.dates)
    m = len(panel.tickers)
    dates = panel.dates
    gap_day = np.zeros((n, m), dtype=bool)
    info = {"earn_rows": 0, "earn_names": 0, "upgrade_rows": 0, "upgrade_names": 0, "gap_days": 0}
    if earn is not None and not earn.empty and "earn_date" in earn.columns:
        e = earn[earn["ticker"].isin(panel.col)].dropna(subset=["earn_date"])
        info["earn_rows"] = int(len(e))
        info["earn_names"] = int(e["ticker"].nunique())
        for row in e.itertuples(index=False):
            j = panel.col.get(row.ticker)
            if j is None:
                continue
            day = pd.Timestamp(row.earn_date)
            if pd.isna(day):
                continue
            if getattr(day, "tzinfo", None) is not None:
                day = day.tz_localize(None)
            # Before 16:00 New York the news can gap that session's open.
            # At 16:00 or later it can gap the next session. Midnight means
            # the feed stored a date and no clock, so the dated session is used.
            after_close = day.hour > 16 or (day.hour == 16 and day.minute >= 0)
            day_n = day.normalize()
            loc = int(dates.searchsorted(day_n))
            if loc >= n:
                continue
            if dates[loc] == day_n:
                react = loc + 1 if after_close else loc
            else:
                react = loc
            if react <= 0 or react >= n:
                continue
            prev_c = panel.adj_close[react - 1, j]
            op = panel.adj_open[react, j]
            if not np.isfinite(prev_c) or prev_c <= 0 or not np.isfinite(op):
                continue
            if op / prev_c - 1.0 < 0.05:
                continue
            vr = volume_ratio[react, j]
            if not np.isfinite(vr) or vr < 2.0:
                continue
            gap_day[react, j] = True
    # A gap flags the reaction day and the next four sessions. Five sessions,
    # all of them after the gap is known.
    earn_gap = np.zeros((n, m), dtype=bool)
    for i in range(n):
        lo = max(0, i - 4)
        if gap_day[lo:i + 1].any():
            earn_gap[i] = gap_day[lo:i + 1].any(axis=0)
    info["gap_days"] = int(gap_day.sum())

    upgrade = np.zeros((n, m), dtype=bool)
    if ups is not None and not ups.empty and "when" in ups.columns:
        u = ups[ups["ticker"].isin(panel.col)].copy()
        if "action" in u.columns:
            u = u[u["action"].astype(str).str.lower().eq("up")]
        info["upgrade_rows"] = int(len(u))
        info["upgrade_names"] = int(u["ticker"].nunique()) if len(u) else 0
        # Bucket by ticker then mark a 20-calendar-day window after the print.
        ordinal = dates.to_numpy()
        for ticker, g in u.groupby("ticker"):
            j = panel.col.get(ticker)
            if j is None:
                continue
            when = pd.to_datetime(g["when"], errors="coerce")
            # The cache stores New York clock times, usually already naive.
            if getattr(when.dt, "tz", None) is not None:
                when = when.dt.tz_convert("America/New_York").dt.tz_localize(None)
            when = when.dropna().dt.normalize().to_numpy()
            for stamp in when:
                if pd.isna(stamp):
                    continue
                start = np.datetime64(pd.Timestamp(stamp).normalize())
                end = np.datetime64(pd.Timestamp(stamp).normalize() + pd.Timedelta(days=20))
                lo = int(np.searchsorted(ordinal, start, side="left"))
                hi = int(np.searchsorted(ordinal, end, side="right"))
                if lo < hi:
                    upgrade[lo:hi, j] = True
    return earn_gap, upgrade, info


def compute_features(panel: Panel, earn: pd.DataFrame, ups: pd.DataFrame) -> dict:
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(panel.close > 0, panel.adj_close / panel.close, np.nan)
    high_adj = panel.high * scale
    low_adj = panel.low * scale
    week = week_end_mask(panel.dates)
    tech = compute_technicals(panel.adj_close, high_adj, low_adj, panel.volume, week)
    dvol = _rolling_mean(panel.close * panel.volume, 20)
    eligible = (
        panel.member
        & np.isfinite(panel.close)
        & (panel.close >= MIN_PRICE)
        & np.isfinite(dvol)
        & (dvol >= MIN_DOLLAR_VOL)
        & np.isfinite(panel.adj_close)
        & (panel.adj_close > 0)
    )
    rs = _rs_percentile(tech["ret126"], eligible)
    top2, rank, etf_ret = _sector_tables(panel, tech["ret126"])
    earn_gap, upgrade, info = _event_flags(panel, tech["vol_ratio"], earn, ups)
    fwd = forward_max(panel.adj_close, FORWARD, FORWARD)
    with np.errstate(divide="ignore", invalid="ignore"):
        fwd_gain = np.where(panel.adj_close > 0, fwd / panel.adj_close - 1.0, np.nan)
    label = np.where(np.isfinite(fwd_gain), fwd_gain >= WIN_THRESHOLD, np.nan)
    # Edge forward max is only for finding runs that are still open at the
    # sample end. It is not the precision label.
    fwd_edge = forward_max(panel.adj_close, FORWARD, MIN_FORWARD)
    feat = {
        **tech,
        "eligible": eligible,
        "member": panel.member,
        "dvol": dvol,
        "rs_pct": rs,
        "rs90": np.isfinite(rs) & (rs >= 90.0),
        "rs80": np.isfinite(rs) & (rs >= 80.0),
        "sector_top2": top2,
        "sector_rank": rank,
        "etf_ret": etf_ret,
        "earn_gap": earn_gap,
        "upgrade_20d": upgrade,
        "label": label.astype(float),
        "fwd_gain": fwd_gain,
        "fwd_edge": fwd_edge,
        "week_end": week,
        "high_adj": high_adj,
        "low_adj": low_adj,
        "events": info,
    }
    return feat


def all_episodes(panel: Panel, feat: dict, threshold: float) -> list[dict]:
    # Same forward window for every threshold. The cutoff is applied inside
    # find_episodes. The short window at the sample edge is what lets a run
    # that has already cleared the bar, but has not had 252 sessions yet, be
    # described. It is not the precision label.
    out = []
    dates = panel.dates
    for j, ticker in enumerate(panel.tickers):
        for ep in find_episodes(panel.adj_close[:, j], feat["fwd_edge"][:, j], threshold):
            tr = ep["trough"]
            p25 = ep["plus25"]
            ep["ticker"] = ticker
            ep["j"] = j
            ep["trough_date"] = str(dates[tr].date())
            ep["peak_date"] = str(dates[ep["peak"]].date())
            ep["plus25_date"] = None if p25 is None else str(dates[p25].date())
            ep["plus50_date"] = None if ep["plus50"] is None else str(dates[ep["plus50"]].date())
            ep["days"] = int(ep["peak"] - tr)
            ep["member_trough"] = bool(panel.member[tr, j])
            ep["member_plus25"] = bool(panel.member[p25, j]) if p25 is not None else False
            ep["eligible_trough"] = bool(feat["eligible"][tr, j])
            ep["eligible_plus25"] = bool(feat["eligible"][p25, j]) if p25 is not None else False
            out.append(ep)
    return out


def measure(
    flag: np.ndarray,
    label: np.ndarray,
    eligible: np.ndarray,
    weeks: np.ndarray,
    fwd_gain: np.ndarray | None = None,
) -> dict:
    """Precision of a boolean flag on a set of week-end rows."""
    empty = {
        "n": 0, "n_base": 0, "precision": None, "base_rate": None, "lift": None,
        "winners": 0, "median_gain": None, "base_median_gain": None,
    }
    if len(weeks) == 0:
        return empty
    lab = label[weeks]
    elig = eligible[weeks]
    sig = flag[weeks] & elig & np.isfinite(lab)
    base = elig & np.isfinite(lab)
    n = int(sig.sum())
    n_base = int(base.sum())
    winners = int(np.nansum(lab[sig])) if n else 0
    prec = float(np.nanmean(lab[sig])) if n else None
    base_rate = float(np.nanmean(lab[base])) if n_base else None
    lift = None
    if prec is not None and base_rate is not None and base_rate > 0:
        lift = float(prec / base_rate)
    med = None
    base_med = None
    if fwd_gain is not None:
        g = fwd_gain[weeks]
        if n:
            gs = g[sig]
            gs = gs[np.isfinite(gs)]
            med = float(np.median(gs)) if len(gs) else None
        if n_base:
            gb = g[base]
            gb = gb[np.isfinite(gb)]
            base_med = float(np.median(gb)) if len(gb) else None
    return {
        "n": n,
        "n_base": n_base,
        "precision": prec,
        "base_rate": base_rate,
        "lift": lift,
        "winners": winners,
        "median_gain": med,
        "base_median_gain": base_med,
    }


def rank_menu(stats: dict[str, dict], n_min: int = N_MIN) -> list[str]:
    """Highest lift first. A feature under n_min signals is not ranked."""
    rows = []
    for name in MENU:
        st = stats.get(name)
        if st is None or st["n"] < n_min or st["lift"] is None or not np.isfinite(st["lift"]):
            continue
        rows.append((-(st["lift"]), -(st["precision"] or -1.0), name))
    rows.sort()
    return [name for _, _, name in rows]


def shrink_conjunction(names: list[str], n_of, n_min: int = CONJ_MIN) -> list[str]:
    """Drop the weakest feature until the conjunction is common enough to test."""
    chosen = list(names)
    while len(chosen) > 1 and n_of(chosen) < n_min:
        chosen = chosen[:-1]
    return chosen


def combine(feat: dict, names: list[str]) -> np.ndarray:
    flag = feat["eligible"].copy()
    for name in names:
        flag = flag & feat[name]
    return flag


def snapshot(feat: dict, i: int, j: int) -> dict:
    """Technical state on one session. Every field is known at that close."""
    def _f(key):
        v = feat[key][i, j]
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else float(v)
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        return v

    return {
        "rs_pct": _f("rs_pct"),
        "dist_high": _f("dist_high"),
        "new_high_252": bool(feat["new_high_252"][i, j]),
        "new_high_756": bool(feat["new_high_756"][i, j]),
        "ath": bool(feat["ath"][i, j]),
        "ma_stack": bool(feat["ma_stack"][i, j]),
        "vol_ratio": _f("vol_ratio"),
        "ud_ratio": _f("ud_ratio"),
        "obv_up": bool(feat["obv_up"][i, j]),
        "earn_gap": bool(feat["earn_gap"][i, j]),
        "sector_rank": _f("sector_rank"),
        "sector_top2": bool(feat["sector_top2"][i, j]),
        "vol_expand_ratio": _f("vol_expand_ratio"),
        "up_weeks": _f("up_weeks"),
        "upgrade_20d": bool(feat["upgrade_20d"][i, j]),
        "eligible": bool(feat["eligible"][i, j]),
        "member": bool(feat["member"][i, j]),
    }


def early_recall(episodes: list[dict], flag: np.ndarray, week_end: np.ndarray, eligible: np.ndarray, i_lo: int, i_hi: int) -> dict:
    """Share of runs whose early window contains an eligible week with the flag.

    The early window is the trough through the +50% close, or through +25%
    when the stock never printed +50% as its own day. A run that was never
    eligible in that window counts as a miss in `caught_of_all` and is left
    out of `caught_of_tradable`.
    """
    weeks = np.flatnonzero(week_end)
    caught = 0
    tradable_caught = 0
    total = 0
    tradable = 0
    for ep in episodes:
        tr = ep["trough"]
        if tr < i_lo or tr > i_hi:
            continue
        total += 1
        deadline = ep["plus50"]
        if deadline is None:
            deadline = ep["plus25"] if ep["plus25"] is not None else ep["peak"]
        in_win = weeks[(weeks >= tr) & (weeks <= deadline)]
        j = ep["j"]
        eligible_weeks = [int(w) for w in in_win if eligible[w, j]]
        hit = any(flag[w, j] for w in eligible_weeks)
        if eligible_weeks:
            tradable += 1
            if hit:
                tradable_caught += 1
                caught += 1
        # An ineligible run is a miss for the "of all" rate. It cannot be a hit.
    return {
        "runs": total,
        "caught": caught,
        "recall": (caught / total) if total else None,
        "tradable_runs": tradable,
        "tradable_caught": tradable_caught,
        "tradable_recall": (tradable_caught / tradable) if tradable else None,
    }
