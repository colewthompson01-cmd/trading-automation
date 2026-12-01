"""Frozen rules for the stock sleeve. Written before that sleeve's results.

He already holds the index. This file asks a different question from
preregister.py: does a 5-name sleeve, funded with $5,000, beat SPY on that
sleeve's own compound return out of sample? A smaller drawdown is not the
goal and it is not a pass. It is reported.

Confirmed only if, on 2016-01-01 through the last price date, all of these:

1. Pre-tax sleeve CAGR > SPY CAGR over the same dates.
2. The same inequality in both 2016-2019 and 2020-end.
3. t-stat of excess return (sleeve minus SPY) on the strategy's own holding
   period (a month, a quarter, or a year — not a finer split of the same bet)
   >= the two-sided 5% Bonferroni critical value across FAMILY.
4. At least 20 holding periods with a non-zero stock weight.
5. After the tax model, sleeve terminal wealth > SPY terminal wealth.
   Short holds are taxed at 29%. Holds over 365 days, and SPY's final sale,
   are taxed at 20%. Adjusted prices put dividends inside the price, so a
   sale taxes them at the gain rate. That is harsher on a sleeve that turns
   over than on SPY, which is the conservative direction for this account.

Drawdown, hit rate, and how often the sleeve lagged are reported and do not
enter the pass rule.

Common construction. Five names, equal weight, $5,000 starting capital.
A name is eligible only if it was in the S&P 500 on the signal date
(point-in-time membership), the close was at least $5, and 20-day average
dollar volume was at least $10 million. Signal at the period's last close.
Buy the next session's open. A name that leaves the index during the hold is
kept until the scheduled exit if a price still exists; if the price ends, the
position exits at the last close. Missing delisted prices bias a loser
strategy up, because the names that went to zero are the ones the free feed
drops. That bias is measured and written next to the result, not adjusted
away after the fact.

Stock slippage is 10 bp a side. SPY slippage is 1 bp a side. Fidelity stock
commissions are $0.

Not tested, on purpose. "Oversold quality" needs point-in-time fundamentals.
Current ROE or margin from a free quote is a look into the future. No
quality ratio is used. Analyst data and earnings surprises are tested only
to the extent the free feed actually has history; coverage is reported and
is not a reason to change a rule.

The call expression is not a ninth strategy and it is not in the Bonferroni
count. After the share results exist, the single highest OOS pre-tax CAGR in
FAMILY is replayed with calls. The option rules below are fixed now. The
choice of which signal gets them is not, and the report says so.
"""

from __future__ import annotations

SLEEVE = 5_000.0
N_NAMES = 5
MIN_PRICE = 5.0
MIN_DOLLAR_VOL = 10_000_000.0
COST_STOCK = 0.0010
COST_SPY = 0.0001
TAX_ST = 0.29
TAX_LT = 0.20
TAX_LT_DAYS = 365

OOS_START = "2016-01-01"
OOS_A_END = "2019-12-31"
OOS_B_START = "2020-01-01"
IS_END = "2015-12-31"
FAMILY_ALPHA = 0.05

# Formation windows in trading days.
D_1M = 21
D_3M = 63
D_6M = 126
D_12M = 252
D_36M = 756
D_60M = 1260

# De Bondt-Thaler losers. Quarterly book is the sleeve he can run.
# Annual 5-year book is the paper's horizon, one cohort, no overlap.
REV_Q_LOOKBACK = D_36M
REV_A_LOOKBACK = D_60M

# 52-week low that has reclaimed the 50-day while the 200-day is still above
# the 50-day. The low has to have printed in the last quarter, and the close
# has to be at least 5% off that low.
RECLAIM_LOW_WINDOW = D_3M
RECLAIM_BOUNCE = 0.05

# Insider cluster. Filing date is the information date, not the transaction
# date. Two distinct owners, open-market purchases (code P, acquired), filings
# within 10 calendar days. The stock is down at least 20% over the prior six
# months. Hold 63 trading days. At most five names; a full sleeve skips a new
# cluster.
INSIDER_WINDOW_DAYS = 10
INSIDER_MIN_OWNERS = 2
INSIDER_DRAWDOWN = -0.20
INSIDER_HOLD = D_3M

# PEAD on a beaten-down name. Surprise percent > 0. The prior six-month return
# is negative. The announcement session is not traded: the buy is the open
# after the first session that follows the earnings timestamp, and that
# session itself has to have closed up. Hold 60 trading days.
PEAD_HOLD = 60
PEAD_MIN_REACT = 0.0

# Analyst upgrade on a name with a negative six-month return. Action "up"
# only. The upgrade has to have landed in the last 21 days. Buy next month.
UPGRADE_LOOKBACK = D_6M

# Moskowitz-Grinblatt style, on the nine original SPDR sectors. Top two
# sectors by six-month return. Top three stocks in each by their own six-month
# return. Six names when all qualify. Monthly.
IND_TOP_SECTORS = 2
IND_STOCKS_EACH = 3
IND_LOOKBACK = D_6M

# George-Hwang. Rank by close / 252-day high. Take the five closest to the high.
GH_LOOKBACK = D_12M

# Breakout. Near a 52-week high, volume above 1.5x the 50-day average, stock
# above its 50-day, sector ETF above its 200-day and up over the last month.
# Rank by six-month return minus SPY. Five names. Monthly.
BREAK_PROX = 0.98
BREAK_VOL = 1.5

# Sector just crossed above its 200-day (it was not above a month ago).
# The sector with the strongest one-month return wins. Five stocks in it,
# ranked by three-month return, each above its own 50-day.
CROSS_STOCK_LOOKBACK = D_3M

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]

# Share strategies in the multiple-test family. Order is fixed.
FAMILY = [
    "REV36_Q",
    "REV60_A",
    "RECLAIM",
    "INSIDER",
    "PEAD_DOWN",
    "UPGRADE",
    "IND_MOM",
    "GH52",
    "BREAKOUT",
    "SECTOR_CROSS",
]

# Calls. Applied later to one share strategy. Not a family member.
CALL_DTE_DAYS = 105
CALL_DELTA = 0.70
CALL_IV_ADD = 0.03
CALL_SLIP = 0.05
CALL_FEE = 0.65
CALL_MIN_T_LEFT = 21  # calendar days; exit the call if less remains


def holding_period(name: str) -> str:
    """Which excess-return series the t-stat is allowed to use.

    Months inside one unchanged book are not separate bets. The t-stat uses
    the rebalance horizon: a year for the five-year loser book, a quarter for
    the other reversal books, and a month otherwise.
    """
    if name == "REV60_A":
        return "annual"
    if name in ("REV36_Q", "RECLAIM"):
        return "quarterly"
    return "monthly"


def min_periods(name: str) -> int:
    """Independent holds required before a t-stat can confirm anything.

    An annual book has one hold a year, so eleven out-of-sample years cannot
    produce 20 holds. Eight is the floor there. It still has to clear the
    same critical value, which a short series almost never does.
    """
    if name == "REV60_A":
        return 8
    if holding_period(name) == "quarterly":
        return 16
    return 20
