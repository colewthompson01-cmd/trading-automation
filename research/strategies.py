"""Pre-registered strategies. Parameters come from preregister.py, not from a search."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.data_load import Market
from research.indicators import (
    bill_compound,
    ibs,
    month_ends,
    monthly_sma_signal,
    momentum_12_1,
    next_open_hold,
    sma,
    trailing_return,
    week_ends,
    wilder_rsi,
)
from research.preregister import (
    FABER_MONTHS,
    GEM_DEFENSE,
    GEM_RISK,
    GTAA_ASSETS,
    GTAA_WEIGHT,
    IBS_ENTRY,
    IBS_EXIT,
    IBS_MAX_DAYS,
    RSI_ENTRY,
    RSI_EXIT,
    SAT_GTAA_CORE,
    SAT_TQQQ_CORE,
    SAT_TQQQ_SLEEVE,
    SECTOR_SLOT,
    SECTOR_TOP_N,
    SECTORS,
    SMA_TREND,
    TSMOM_ASSETS,
    TSMOM_WEIGHT,
)
from research.simulate import Schedule


def _frame(dates, columns) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=dates, columns=columns, dtype=float)


def _activate(decision: pd.DataFrame | pd.Series) -> tuple[pd.DataFrame | pd.Series, pd.Series]:
    """Move a close-of-t decision onto the next open and hold it until the next one."""
    landed = decision.shift(1)
    if isinstance(landed, pd.DataFrame):
        reb = landed.notna().any(axis=1)
        held = landed.ffill().fillna(0.0)
    else:
        reb = landed.notna()
        held = landed.ffill().fillna(0.0)
    return held, reb


def _always(dates, weights: dict[str, float], name: str, when: pd.Series | None = None) -> Schedule:
    cols = list(weights)
    target = pd.DataFrame(0.0, index=dates, columns=cols)
    for k, v in weights.items():
        target[k] = v
    if when is None:
        reb = pd.Series(False, index=dates)
        reb.iloc[0] = True
    else:
        reb = when.reindex(dates).fillna(False)
    return Schedule(name, target, reb, cols)


def spy_bh(market: Market) -> Schedule:
    return _always(market.dates, {"SPY": 1.0}, "SPY_BH")


def sixty40(market: Market) -> Schedule:
    reb = month_ends(market.dates).shift(1, fill_value=False)
    # First session of the sample is forced on later. Monthly rebalance is the
    # session after each month-end close, matching the other monthly rules.
    return _always(market.dates, {"SPY": 0.60, "IEF": 0.40}, "SIXTY40", when=reb)


def spy50(market: Market) -> Schedule:
    reb = month_ends(market.dates).shift(1, fill_value=False)
    return _always(market.dates, {"SPY": 0.50}, "SPY50", when=reb)


def _binary_weekly(market: Market, signal_close: pd.Series, asset: str, name: str) -> Schedule:
    """signal_close is 1/0/NaN at the close. Sample it on the last session of the week."""
    decision = signal_close.where(week_ends(market.dates))
    held, reb = _activate(decision)
    target = pd.DataFrame({asset: held}, index=market.dates)
    return Schedule(name, target, reb, [asset])


def sma200_w(market: Market) -> Schedule:
    c = market.close_adj["SPY"]
    trend = sma(c, SMA_TREND)
    signal = (c > trend).astype(float).where(trend.notna())
    return _binary_weekly(market, signal, "SPY", "SMA200_W")


def tqqq_w(market: Market) -> Schedule:
    c = market.close_adj["QQQ"]
    trend = sma(c, SMA_TREND)
    signal = (c > trend).astype(float).where(trend.notna())
    return _binary_weekly(market, signal, "TQQQ", "TQQQ_W")


def _monthly_asset_weights(market: Market, weights_on_close: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    held, reb = _activate(weights_on_close)
    return held, reb


def gtaa_weights(market: Market) -> pd.DataFrame:
    """Month-end Faber weights. NaN until the 10-month average exists. 0.20 or 0."""
    dates = market.dates
    decision = _frame(dates, GTAA_ASSETS)
    signals = {}
    for a in GTAA_ASSETS:
        signals[a] = monthly_sma_signal(market.close_adj[a], dates, FABER_MONTHS)
    ends = month_ends(dates)
    for dt in dates[ends]:
        if any(pd.isna(signals[a].loc[dt]) for a in GTAA_ASSETS):
            continue
        for a in GTAA_ASSETS:
            decision.loc[dt, a] = GTAA_WEIGHT if signals[a].loc[dt] == 1.0 else 0.0
    return decision


def gtaa(market: Market) -> Schedule:
    decision = gtaa_weights(market)
    held, reb = _monthly_asset_weights(market, decision)
    return Schedule("GTAA", held, reb, GTAA_ASSETS)


def gem(market: Market) -> Schedule:
    dates = market.dates
    cols = GEM_RISK + [GEM_DEFENSE]
    r = {a: trailing_return(market.close_adj[a]) for a in GEM_RISK}
    r_bill = bill_compound(market.rf_daily)
    decision = _frame(dates, cols)
    for dt in dates[month_ends(dates)]:
        if any(pd.isna(r[a].loc[dt]) for a in GEM_RISK) or pd.isna(r_bill.loc[dt]):
            continue
        if r["SPY"].loc[dt] >= r["EFA"].loc[dt]:
            winner, wr = "SPY", float(r["SPY"].loc[dt])
        else:
            winner, wr = "EFA", float(r["EFA"].loc[dt])
        row = {a: 0.0 for a in cols}
        row[winner if wr > float(r_bill.loc[dt]) else GEM_DEFENSE] = 1.0
        decision.loc[dt] = row
    held, reb = _monthly_asset_weights(market, decision)
    return Schedule("GEM", held, reb, cols)


def tsmom(market: Market) -> Schedule:
    dates = market.dates
    r = {a: trailing_return(market.close_adj[a]) for a in TSMOM_ASSETS}
    decision = _frame(dates, TSMOM_ASSETS)
    for dt in dates[month_ends(dates)]:
        if any(pd.isna(r[a].loc[dt]) for a in TSMOM_ASSETS):
            continue
        for a in TSMOM_ASSETS:
            decision.loc[dt, a] = TSMOM_WEIGHT if float(r[a].loc[dt]) > 0.0 else 0.0
    held, reb = _monthly_asset_weights(market, decision)
    return Schedule("TSMOM", held, reb, TSMOM_ASSETS)


def sector_mom(market: Market) -> Schedule:
    dates = market.dates
    scores = {a: momentum_12_1(market.close_adj[a]) for a in SECTORS}
    decision = _frame(dates, SECTORS)
    for dt in dates[month_ends(dates)]:
        ranked = []
        for a in SECTORS:
            val = scores[a].loc[dt]
            if pd.notna(val) and float(val) > 0.0:
                ranked.append((a, float(val)))
        if len(ranked) == 0 and any(pd.isna(scores[a].loc[dt]) for a in SECTORS):
            # Not enough history yet. Leave NaN so we do not force a rebalance to cash
            # before the rule can be computed. Once every score exists, an all-cash
            # month is a real decision and is written as zeros.
            if any(pd.isna(scores[a].loc[dt]) for a in SECTORS):
                continue
        if any(pd.isna(scores[a].loc[dt]) for a in SECTORS):
            continue
        ranked.sort(key=lambda x: (-x[1], x[0]))
        row = {a: 0.0 for a in SECTORS}
        for a, _score in ranked[:SECTOR_TOP_N]:
            row[a] = SECTOR_SLOT
        decision.loc[dt] = row
    held, reb = _monthly_asset_weights(market, decision)
    return Schedule("SECTOR_MOM", held, reb, SECTORS)


def _state_daily(dates, in_market: pd.Series, asset: str, name: str) -> Schedule:
    """in_market is the desired position known at the close. Trade the next open."""
    held = in_market.shift(1).fillna(0.0)
    target = pd.DataFrame({asset: held}, index=dates)
    reb = pd.Series(True, index=dates)
    return Schedule(name, target, reb, [asset])


def rsi2(market: Market) -> Schedule:
    c = market.close_adj["SPY"]
    rsi = wilder_rsi(c)
    trend = sma(c, SMA_TREND)
    dates = market.dates
    decision = pd.Series(0.0, index=dates)
    in_pos = False
    for i, dt in enumerate(dates):
        rv = rsi.iloc[i]
        tv = trend.iloc[i]
        if not np.isfinite(rv) or not np.isfinite(tv):
            decision.iloc[i] = 1.0 if in_pos else 0.0
            continue
        if not in_pos:
            if rv < RSI_ENTRY and c.iloc[i] > tv:
                in_pos = True
                decision.iloc[i] = 1.0
            else:
                decision.iloc[i] = 0.0
        else:
            if rv > RSI_EXIT:
                in_pos = False
                decision.iloc[i] = 0.0
            else:
                decision.iloc[i] = 1.0
    return _state_daily(dates, decision, "SPY", "RSI2")


def ibs_spy(market: Market) -> Schedule:
    c = market.close_adj["SPY"]
    # IBS uses the raw bar. Adjusted high/low/close scale by the same factor
    # inside a session only if the adjustment is a level shift of that day's
    # print. Raw OHLC keeps the bar's internal position, which is the definition.
    raw_c = market.close_raw["SPY"]
    bar = ibs(market.high_raw["SPY"], market.low_raw["SPY"], raw_c)
    trend = sma(c, SMA_TREND)
    dates = market.dates
    decision = pd.Series(0.0, index=dates)
    in_pos = False
    bars = 0
    for i, dt in enumerate(dates):
        bv = bar.iloc[i]
        tv = trend.iloc[i]
        if not np.isfinite(bv) or not np.isfinite(tv):
            decision.iloc[i] = 1.0 if in_pos else 0.0
            continue
        if not in_pos:
            if bv < IBS_ENTRY and c.iloc[i] > tv:
                in_pos = True
                bars = 0
                decision.iloc[i] = 1.0
            else:
                decision.iloc[i] = 0.0
        else:
            bars += 1
            if bv > IBS_EXIT or bars >= IBS_MAX_DAYS:
                in_pos = False
                decision.iloc[i] = 0.0
            else:
                decision.iloc[i] = 1.0
    return _state_daily(dates, decision, "SPY", "IBS")


def tom(market: Market) -> Schedule:
    """Long the open of the month's last session and the first three sessions.

    The calendar is known before those opens. This is the McConnell-Xu window
    in open-to-open form: buy the last open, sell the fourth session's open.
    """
    dates = market.dates
    held = pd.Series(0.0, index=dates)
    grouped = pd.Series(dates, index=dates).groupby([dates.year, dates.month]).groups
    for _key, idx in grouped.items():
        days = list(idx)
        for d in days[:3]:
            held.loc[d] = 1.0
        held.loc[days[-1]] = 1.0
    target = pd.DataFrame({"SPY": held}, index=dates)
    reb = held.ne(held.shift(1)).fillna(True)
    return Schedule("TOM", target, reb, ["SPY"])


def sat_gtaa(market: Market) -> Schedule:
    g = gtaa_weights(market)
    held_g, reb = _activate(g)
    cols = ["SPY", "EFA", "IEF", "DBC", "VNQ"]
    target = pd.DataFrame(0.0, index=market.dates, columns=cols)
    # 70% core SPY plus 30% of whatever GTAA holds. GTAA's own SPY sleeve stacks.
    target["SPY"] = SAT_GTAA_CORE + (1.0 - SAT_GTAA_CORE) * held_g["SPY"]
    for a in ("EFA", "IEF", "DBC", "VNQ"):
        target[a] = (1.0 - SAT_GTAA_CORE) * held_g[a]
    # Before GTAA has a signal, held_g is 0 and the book would be 70% SPY.
    # That is a real, conservative default (core only) and it is what the
    # ffill of NaN produces. Leave it.
    return Schedule("SAT_GTAA", target.fillna(0.0), reb, cols)


def sat_tqqq(market: Market) -> Schedule:
    base = tqqq_w(market)
    on = base.target["TQQQ"]
    target = pd.DataFrame(0.0, index=market.dates, columns=["SPY", "TQQQ"])
    target["SPY"] = SAT_TQQQ_CORE
    target["TQQQ"] = SAT_TQQQ_SLEEVE * on
    return Schedule("SAT_TQQQ", target, base.rebalance, ["SPY", "TQQQ"])


def _listed_bh(market: Market, ticker: str, name: str) -> Schedule:
    px = market.open_raw[ticker]
    valid = px.notna() & (px > 0)
    target = pd.DataFrame(0.0, index=market.dates, columns=[ticker])
    target.loc[valid, ticker] = 1.0
    # Enter the first session the ETF exists. The window start forces a
    # rebalance too, so a later window still buys on day one if it is listed.
    entered = valid & ~valid.shift(1, fill_value=False)
    return Schedule(name, target, entered, [ticker])


def pbp_bh(market: Market) -> Schedule:
    return _listed_bh(market, "PBP", "PBP_BH")


def xyld_bh(market: Market) -> Schedule:
    return _listed_bh(market, "XYLD", "XYLD_BH")


def constant_spy(market: Market, weight: float, name: str = "CMIX") -> Schedule:
    """Constant mix, rebalanced monthly. A benchmark, not a family member."""
    reb = month_ends(market.dates).shift(1, fill_value=False)
    return _always(market.dates, {"SPY": float(weight)}, name, when=reb)


def equal_weight(market: Market, assets: list[str], name: str) -> Schedule:
    reb = month_ends(market.dates).shift(1, fill_value=False)
    w = 1.0 / len(assets)
    return _always(market.dates, {a: w for a in assets}, name, when=reb)


BUILDERS = {
    "SPY_BH": spy_bh,
    "SIXTY40": sixty40,
    "SPY50": spy50,
    "SMA200_W": sma200_w,
    "GTAA": gtaa,
    "GEM": gem,
    "TSMOM": tsmom,
    "SECTOR_MOM": sector_mom,
    "RSI2": rsi2,
    "IBS": ibs_spy,
    "TOM": tom,
    "TQQQ_W": tqqq_w,
    "SAT_GTAA": sat_gtaa,
    "SAT_TQQQ": sat_tqqq,
    "PBP_BH": pbp_bh,
    "XYLD_BH": xyld_bh,
}


def build_all(market: Market) -> dict[str, Schedule]:
    return {name: fn(market) for name, fn in BUILDERS.items()}
