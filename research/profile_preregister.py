"""Small-cap profile books. Written before any of these returns were computed.

The traits come from TOP_GAINERS_REPORT.md. That report looked at the
winners of 2016-2026 and then counted the traits. This file does not get to
treat 2016-2026 as a test. A number from that window is a description of the
same names the traits were read off. It cannot confirm anything.

Out of sample is 1 January 2010 through 31 December 2015, and only if the
prices and the filings actually exist before the run. Calendar 2005-2009 is
not a test. The SEC financial-statement data sets that carry point-in-time
revenue begin in 2009. A January 2005 rebalance has no filing, dated before
that morning, from which this revenue-growth trait can be read. No proxy is
substituted. If the 2010-2015 tape, once loaded, has a median rebalance with
fewer than 40 names that pass the tradable screen and have a revenue figure,
that window is too thin and nothing confirms.

Confirmation is also withheld when the listing tape cannot include the dead
small caps. The tape here is the December 2026 Nasdaq-trader list of NYSE,
Nasdaq, and NYSE American common stocks, plus former S&P 500 names. A small
cap that died and was never in the S&P is absent. That absence biases a
long-only book up. The statistics are still computed. A variant that clears
every numerical gate below is reported as "not confirmed: survivor tape."
The numerical gates are not relaxed after the fact, and the survivor gate is
not added after the fact.

Numerical gates, all required, on the out-of-sample window only:

1. Pre-tax CAGR above SPY, above IWM, and above the random eligible
   small-cap book on the same rebalance calendar.
2. The same three inequalities in 2010-2012 and in 2013-2015, each half
   restarted at $5,000.
3. t-stat of monthly sleeve-minus-SPY at least the two-sided 5% Bonferroni
   critical value across FAMILY. At least 20 months.
4. After-tax terminal wealth above SPY. Holds of 365 days or less are taxed
   at 29%. Longer holds, and the benchmarks' final sale, are taxed at 20%.

Drawdown, the worst year, the share of round trips that gained 100% or more,
and the share of net dollar profit sitting in the five tickers with the
largest total dollar profit are reported and are not gates.

Family. Eight books. Every one requires all four profile traits. The
variations are the pharma exclusion, the trend filter, and the calendar.

  market cap under $2 billion, and a share count must exist or the name fails
  63-day realized volatility at least 60%
  close at least 30% under the 252-day high
  annual revenue growth at least 20% on the last SEC filing whose filing
  date is strictly before the signal date. Same revenue definition as the
  top-gainer report. A growth rate whose absolute value is 10 or more is
  dropped there as a broken tag, and it is dropped here too.

  XPHARMA drops SIC 2833, 2834, 2835, and 2836.
  TREND requires the signal close above the 50-day average.

Signal is the period's last close. The buy is the next session's open.
Annual periods end in December, so the January book is bought on the first
open of the year, which is the rebalance that matches the top-gainer study.
Quarterly periods end in March, June, September, and December. The last hold
is marked at the last price in the file, 1 December 2026. It is not a full
period.

The descriptive report's one-day-pop rule looks at the rest of the year. It
is not a buy rule and it is not applied here. The tradable screen, known at
the signal close, is the rest of that report's screen: traded price at least
$5, average dollar volume at least $10 million or market cap at least $1
billion, no SPAC (name, SIC 6770, or a $9.20-$10.80 band with daily moves
under 2% over the prior 60 sessions), no reverse split of 1-for-5 or worse
in the prior 60 sessions, no traded print under $1 in that window, US
incorporation when the filing names a country, one share class per CIK
(higher dollar volume kept).

Fifteen names, equal weight, fractional shares. The $5,000 is the whole
sleeve. If more than 15 pass, keep the 15 with the highest revenue growth,
then the highest 63-day volatility, then the ticker. If fewer pass, hold
those and leave the rest in cash. Cash earns the T-bill rate. If none pass,
the sleeve is in bills.

Slippage depends on the 20-day average dollar volume known at the signal,
and it is charged on the way in and the way out:

  at least $50 million: 50 bp a side
  at least $10 million and under $50 million: 75 bp
  under $10 million, including a name that entered on market cap alone: 100 bp

SPY and IWM pay 1 bp a side. No commission.

A name whose prices end during the hold is sold at the last close. If that
close does not exist, the position is worth zero. Missing delistings that
never appear in the tape are not given a fake -100% entry. They are counted
in the coverage table instead.

The random book is not in FAMILY and cannot pass. At each rebalance it draws
15 names, or fewer if fewer exist, from the tradable screen with market cap
under $2 billion, ignoring the volatility, high, revenue, pharma, and trend
tests. The draw uses numpy's Generator with seed 20160302, once, in
rebalance-date order. One annual random book and one quarterly random book.
"""

from __future__ import annotations

SLEEVE = 5_000.0
FAMILY_ALPHA = 0.05

MIN_PRICE = 5.0
MIN_DOLLAR_VOL = 10_000_000.0
MIN_MARKET_CAP = 1_000_000_000.0
MAX_PROFILE_CAP = 2_000_000_000.0
MIN_VOL = 0.60
MAX_DIST_HIGH = 0.70  # at least 30% under the 252-day high
MIN_REV_YOY = 0.20

N_HOLD = 15
MIN_NAMES_OOS = 40  # median rebalance, else the window is too thin to confirm

PHARMA_SIC = {2833, 2834, 2835, 2836}
SPAC_SIC = {6770}
# Already stated above: the 60 sessions ending on the signal, and a split of
# 1-for-5 or worse. Yahoo stores a 1-for-5 as 0.2.
REVERSE_LOOKBACK = 60
REVERSE_SPLIT_MAX = 0.2

COST_SPY = 0.0001
COST_WIDE = 0.0100
COST_MID = 0.0075
COST_TIGHT = 0.0050
ADV_TIGHT = 50_000_000.0

TAX_ST = 0.29
TAX_LT = 0.20
TAX_LT_DAYS = 365

RANDOM_SEED = 20160302

# Traits were fit on 2016-2026. That window is description.
IS_START = "2016-01-01"
IS_END = "2026-12-01"

# The only out-of-sample window this file will score.
OOS_START = "2010-01-01"
OOS_END = "2015-12-31"
OOS_A_END = "2012-12-31"
OOS_B_START = "2013-01-01"

# Declared untestable before the run. No revenue filing exists for it.
UNTESTABLE_START = "2005-01-01"
UNTESTABLE_END = "2009-12-31"

FAMILY = [
    "ANN_ALL",
    "ANN_XPHARMA",
    "ANN_TREND",
    "ANN_XPHARMA_TREND",
    "QTR_ALL",
    "QTR_XPHARMA",
    "QTR_TREND",
    "QTR_XPHARMA_TREND",
]


def variant(name: str) -> dict:
    """Calendar, pharma exclusion, and trend filter. No other knobs."""
    return {
        "quarterly": name.startswith("QTR"),
        "drop_pharma": "XPHARMA" in name,
        "trend": name.endswith("TREND"),
    }


def slippage(adv: float) -> float:
    if adv != adv or adv < MIN_DOLLAR_VOL:
        return COST_WIDE
    if adv < ADV_TIGHT:
        return COST_MID
    return COST_TIGHT
