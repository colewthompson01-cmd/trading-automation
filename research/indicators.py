"""Causal indicators and calendars. Every function uses only data at or before t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.preregister import FABER_MONTHS, MOM_LOOKBACK, MOM_SKIP, RSI_N, SMA_TREND


def wilder_rsi(close: pd.Series, n: int = RSI_N) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Flat price: avg_loss is 0 and avg_gain is 0. That is not an oversold print.
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    rsi = rsi.mask(both_zero, 50.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    return rsi


def sma(close: pd.Series, n: int = SMA_TREND) -> pd.Series:
    return close.rolling(n, min_periods=n).mean()


def ibs(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    span = high - low
    out = (close - low) / span.replace(0.0, np.nan)
    return out.fillna(0.5)


def month_ends(dates: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(dates, index=dates)
    last = s.groupby([dates.year, dates.month]).transform("max")
    return pd.Series(s.eq(last).to_numpy(), index=dates)


def week_starts(dates: pd.DatetimeIndex) -> pd.Series:
    iso = dates.isocalendar()
    key = list(zip(iso["year"].astype(int), iso["week"].astype(int)))
    flag = np.zeros(len(dates), dtype=bool)
    seen: set[tuple[int, int]] = set()
    for i, k in enumerate(key):
        if k not in seen:
            seen.add(k)
            flag[i] = True
    return pd.Series(flag, index=dates)


def week_ends(dates: pd.DatetimeIndex) -> pd.Series:
    iso = dates.isocalendar()
    key = list(zip(iso["year"].astype(int), iso["week"].astype(int)))
    flag = np.zeros(len(dates), dtype=bool)
    for i, k in enumerate(key):
        if i == len(key) - 1 or key[i + 1] != k:
            flag[i] = True
    return pd.Series(flag, index=dates)


def trailing_return(close: pd.Series, lookback: int = MOM_LOOKBACK) -> pd.Series:
    return close / close.shift(lookback) - 1.0


def momentum_12_1(close: pd.Series) -> pd.Series:
    """Return from t-252 to t-21, known at the close of t."""
    return close.shift(MOM_SKIP) / close.shift(MOM_LOOKBACK) - 1.0


def monthly_sma_signal(close: pd.Series, dates: pd.DatetimeIndex, months: int = FABER_MONTHS) -> pd.Series:
    """1 when the month-end close is above the SMA of the last `months` month-end closes.

    The value sits on the month-end date. Other dates are NaN. Includes the
    current month-end close in the average, which is Faber's rule and is known
    at that close.
    """
    ends = month_ends(dates)
    month_close = close.where(ends)
    # rolling on a series that is NaN intra-month would break the window.
    mc = close.loc[ends]
    sma_m = mc.rolling(months, min_periods=months).mean()
    sig = (mc > sma_m).astype(float)
    sig = sig.where(sma_m.notna())
    out = pd.Series(np.nan, index=dates, dtype=float)
    out.loc[sig.index] = sig
    return out


def bill_compound(rf_daily: pd.Series, lookback: int = MOM_LOOKBACK) -> pd.Series:
    """Compounded T-bill return over `lookback` trading days, known at t."""
    growth = (1.0 + rf_daily.fillna(0.0)).rolling(lookback, min_periods=lookback).apply(
        lambda x: float(np.prod(x)), raw=True
    )
    return growth - 1.0


def next_open_hold(decision_on_close: pd.Series) -> pd.Series:
    """Shift a close-of-t decision onto the next session, then forward-fill.

    decision_on_close is NaN on dates that are not decision dates.
    The next session (one shift) receives that value. Forward-fill keeps it
    until the next decision lands.
    """
    return decision_on_close.shift(1).ffill()
