"""Round-3 sleeve rules. Written before this round's results.

Question. On a $5,000 sleeve, does any pre-specified rule compound faster
than SPY out of sample, after costs and after tax?

Confirmed only if all of these hold on 2016-01-01 through the last price:

1. Pre-tax CAGR above SPY over the same dates.
2. The same inequality in 2016-2019 and in 2020-end.
3. t-stat of monthly sleeve-minus-SPY >= the two-sided 5% Bonferroni
   critical value across FAMILY. Months are the holding period for every
   rule here except where a position is open across months; the t-stat is
   still on month-end wealth, which is what the account experiences.
4. At least 20 months with a return.
5. After-tax terminal wealth above SPY. Holds of 365 days or less are
   taxed at 29%. Longer holds and SPY's final sale are taxed at 20%.

A rule that beats SPY on the point estimate in both halves and after tax,
but misses the t-stat, is reported as low confidence. It is not a pass.
Anything else is no edge. Drawdown is reported and is not a gate.

ML_RANK has one extra gate, fixed now: its out-of-sample CAGR must also
beat SWING_PIT. A model that only ties the score it was trained to replace
is not an upgrade.

Not in the family, and not a pass, even if the number looks large:
  CRYPTO_PROXY. The basket is today's liquid crypto-linked stocks. Names
  that died are absent. It is a description of that list, not a test.

Not tested, because a free point-in-time panel was not in hand:
  Russell 1000 membership. The universe is the S&P 500 point-in-time file
  plus the delisted prices already used in the sleeve study.
  Short interest. No historical short-interest file was downloaded.
  Accounting quality (gross profit, ROE). Current fundamentals look ahead.
  IPO and spinoff dates. Index inclusion is not an IPO date.
  A fresh options expression. The Alpaca window and the Black-Scholes
  replay in the prior section both lost money at this size. This round
  does not re-open that search.

Universe filters common to every stock rule: in the index on the signal
date, price at least $15, 20-day average dollar volume at least $10 million.
Signal at the week's or month's last close. Buy the next open. Stock
slippage 10 bp a side. SPY slippage 1 bp.
"""

from __future__ import annotations

SLEEVE = 5_000.0
FAMILY = [
    "SWING_PIT",
    "SWING_PLUS",
    "SWING_EXIT",
    "PEAD_STRONG",
    "LOW_VOL",
    "HALLOWEEN",
    "MOM_TREND",
    "ML_RANK",
]
FAMILY_ALPHA = 0.05

MIN_PRICE = 15.0
MIN_DOLLAR_VOL = 10_000_000.0
COST_STOCK = 0.001
MAX_NAMES = 5

# Published swing shape. Stop and target are resting orders. A gap through
# the stop fills at the open. If the same bar trades both, the stop fills.
STOP = 0.10
TARGET = 0.30
TIME_STOP = 120          # trading sessions, then sell the next open
SCORE_MIN = 60.0

# SWING_PLUS entry gates. Percentile is versus members that day, not +40%.
RS_PCT_MIN = 80.0
PROX_MIN = 0.80          # close / 252-day high
BASE_MAX = 0.25          # (20-day high - 20-day low) / close
VOL_MULT = 1.20
TOP_SECTORS = 2

# SWING_EXIT only. Dead money and one pyramid. Entries stay the PIT screen.
DEAD_DAYS = 20
PYRAMID_AT = 0.10        # first close at least 10% above the entry open
PYRAMID_ADD = 0.50       # add half the original share count, once
# The original stop and target do not move when the add is filled.

PEAD_SURPRISE_MIN = 5.0  # percent
PEAD_SURPRISE_CAP = 300.0
PEAD_HOLD = 15

LOW_VOL_WINDOW = 63
MOM_WINDOW = 126

# Walk-forward ranker. Hyperparameters are fixed. They are not searched.
ML_DEPTH = 2
ML_TREES = 80
ML_LR = 0.05
ML_LEAF = 40
ML_HORIZON = 20          # label is the open-to-open return over this many sessions
ML_EMBARGO = 20

OOS_START = "2016-01-01"
OOS_A_END = "2019-12-31"
OOS_B_START = "2020-01-01"
IS_END = "2015-12-31"
IS_START = "2004-01-02"

CRYPTO = ["MSTR", "COIN", "MARA", "RIOT"]
