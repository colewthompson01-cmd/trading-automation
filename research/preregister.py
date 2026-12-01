"""Frozen rules and the pass/fail bar.

Written before any result was looked at. Thresholds, asset lists, costs, tax
rates, and the verdict rule are constants on purpose. A later change to this
file is a new experiment, not a continuation of this one.

The question this file locks in
-------------------------------
Does any pre-specified, retail-tradable strategy beat SPY on a risk-adjusted
basis out of sample, after costs, on a $14,500 taxable account that can only
act after the close or before the open?

Verdict (all of these, on the family below)
--------------------------------------------
Confirmed edge only if, on OOS (2016-01-01 through the last download):

1. Monthly Sharpe (excess of T-bill) is higher than SPY's.
2. Max drawdown is at least 5 percentage points shallower than SPY's.
3. CAGR is no more than 3 percentage points below SPY's.
4. In BOTH 2016-2019 and 2020-end: Sharpe > 0, and max drawdown is not more
   than 10 percentage points worse than SPY's in that subperiod.
5. t-stat of monthly (strategy - SPY) >= the two-sided Bonferroni 5% critical
   value across the family, and the mean excess is positive.
6. Lifestyle tier is A (monthly/weekly) or B (daily after the close, next open).
   Tier C is measured and cannot be recommended.
7. Max drawdown is not worse than -40% (leverage that deep is not a core holding).
8. After-tax terminal wealth, after a final liquidation, is at least 90% of
   SPY's after-tax liquidation wealth, OR both of these: after-tax max
   drawdown is at least 10 points shallower than SPY's AND after-tax CAGR is
   within 2 points of SPY's.

If nothing confirms, the report says so and ranks by OOS Sharpe. It also
reports a constant-mix SPY/T-bill book with the same average risky weight, so
a higher Sharpe that comes only from holding cash is not called timing skill.

Windows. Each window starts in cash at $14,500. No loss carryover across windows.
  IS          first valid date through 2015-12-31   (description only, not selection)
  OOS         2016-01-01 through the download end   (selection)
  OOS_A       2016-01-01 through 2019-12-31
  OOS_B       2020-01-01 through the download end
  Y2018_2022  and Y2023_END are reported so they can be set next to the swing
  study. They are not a second chance to pass.

Execution. Indicator strategies decide on the close and trade the next session's
open. Calendar strategies (turn of the month, weekend, overnight) are known
before the open they trade. Stops are not used unless a strategy defines one.
No same-bar fill of a signal that used that bar's close.

Costs. Fidelity stock and ETF commissions are $0. Slippage is charged on each
fill: 1 bp a side for equity ETFs, 2 bp for GLD, DBC, and VNQ, 5 bp for TQQQ.
Bills are synthetic from ^IRX (no BIL spread). Option approximation: 15% of
the credit, with a $0.05 per share minimum, plus $0.65 per leg to open.
Overnight and weekend pay 1 bp a side (2 bp round trip) on SPY.

Taxes (after-tax book only). Federal 24% + state 5% = 29% short-term and on
ordinary interest. Federal 15% + state 5% = 20% long-term and on qualified
dividends. A gain is long-term when the lot is held more than 365 calendar
days. Losses offset gains and carry forward. Bond ETF, REIT, commodity, and
option-income ETF distributions are taxed as ordinary. Equity ETF dividends
are taxed as qualified and are still taxed when reinvested. Pre-tax is the
statistical book (rates at zero, dividends still reinvested). After-tax CAGR
uses wealth after a final liquidation. Drawdown and Sharpe use the
mark-to-market curve, including year-end tax payments but not the final
liquidation, because that bill is not a market drawdown he would have lived
through mid-stream.

Account. $14,500. Fractional ETF shares. One option spread at a time, width
chosen so the width in dollars is at most 2% of equity. That is his "about
1-2% risk" constraint applied to a defined-risk spread. Core index exposure
is allowed to be the whole account: the 1-2% rule is for an active trade, not
a ban on holding the market.

Data substitution, still before any strategy result was computed. PUTW, the
WisdomTree put-write ETF named in the first draft of this list, has no quote
on the free feed (Yahoo returns "quote not found"). PBP, the Invesco S&P 500
BuyWrite ETF listed since December 2007, takes that slot. It is a covered-call
fund, not a put-write. The put-write record is the Cboe PUT index, which is
informational because one cash-secured SPX put does not fit this account.
Cboe BXM is loaded from Cboe's own daily file because the free Yahoo series
for ^BXM had a single row.

Not in the family, on purpose. Post-earnings drift (large-cap drift is gone,
and free point-in-time surprise data is not good enough). Individual-stock
momentum (survivorship, and the swing study already lost to SPY). 0DTE and
opening-range (no option quotes; the prior audit rejected them). Naked short
options (not allowed on the account). Intraday or screen-watching systems.
Sell-in-May, the January effect, and a parameter search over RSI or moving-average
length. Those are not tested and then quietly dropped. They are not tested.
"""

from __future__ import annotations

EQUITY0 = 14_500.0

IS_END = "2015-12-31"
OOS_START = "2016-01-01"
OOS_A_END = "2019-12-31"
OOS_B_START = "2020-01-01"
SPLIT_2018 = "2018-01-01"
SPLIT_2022_END = "2022-12-31"
SPLIT_2023 = "2023-01-01"

# Slippage per side.
COST_EQUITY = 0.0001
COST_WIDE = 0.0002
COST_LEVERED = 0.0005
OVERNIGHT_RT_COST = 0.0002  # 1 bp each side

# Option approximation.
OPT_SLIP_FRAC = 0.15
OPT_SLIP_MIN = 0.05          # dollars per share
OPT_COMMISSION_LEG = 0.65
OPT_MIN_CREDIT = 0.15        # skip if the model credit is thinner than this
OPT_HOLD_DAYS = 21
OPT_SHORT_OTM = 0.03         # short strike ~3% below spot
OPT_RISK_FRAC = 0.02
OPT_VIX_MIN = 12.0
OPT_VIX_MAX = 35.0
OPT_Q = 0.013                # dividend yield used only inside Black-Scholes
OPT_T_YEARS = OPT_HOLD_DAYS / 252.0

# Connors / IBS, as published and commonly replicated. Not re-tuned.
RSI_N = 2
RSI_ENTRY = 5.0
RSI_EXIT = 65.0
SMA_TREND = 200
IBS_ENTRY = 0.20
IBS_EXIT = 0.80
IBS_MAX_DAYS = 5

MOM_LOOKBACK = 252           # ~12 trading months
MOM_SKIP = 21                # skip the last month (Jegadeesh-Titman 12-1)
FABER_MONTHS = 10
GTAA_WEIGHT = 0.20           # 5 assets
TSMOM_WEIGHT = 0.25          # 4 assets
SECTOR_TOP_N = 3
SECTOR_SLOT = 1.0 / 3.0

SAT_GTAA_CORE = 0.70
SAT_TQQQ_CORE = 0.96
SAT_TQQQ_SLEEVE = 0.04       # a 50% TQQQ loss is about a 2% account loss

TAX_ST = 0.29
TAX_LT = 0.20
TAX_LT_DAYS = 365
DAY_SESSION_FRAC = 6.5 / 24.0  # overnight strategy's intraday cash accrual

# Drawdown / return gates. Drawdowns are negative numbers.
DD_IMPROVE = 0.05
CAGR_GIVEUP = 0.03
SUB_DD_SLACK = 0.10
CORE_DD_FLOOR = -0.40
AT_WEALTH_RATIO = 0.90
AT_DD_IMPROVE = 0.10
AT_CAGR_GIVEUP = 0.02
FAMILY_ALPHA = 0.05

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
GTAA_ASSETS = ["SPY", "EFA", "IEF", "DBC", "VNQ"]
TSMOM_ASSETS = ["SPY", "EFA", "IEF", "GLD"]
GEM_RISK = ["SPY", "EFA"]
GEM_DEFENSE = "AGG"

# Distributions taxed as ordinary income. Everything else held is qualified equity.
ORDINARY_DIV = {"IEF", "AGG", "VNQ", "DBC", "GLD", "PBP", "XYLD"}

EQUITY_BETA = {
    "TQQQ": 3.0,
}
# Tickers counted as "equity sleeve" when reporting exposure. TQQQ counts as notional.
EQUITY_SLEEVE = set(SECTORS) | {"SPY", "QQQ", "EFA", "TQQQ", "PBP", "XYLD", "VNQ"}
BOND_SLEEVE = {"IEF", "AGG"}
GOLD_SLEEVE = {"GLD"}
COMMODITY_SLEEVE = {"DBC"}

WIDE_TICKERS = {"GLD", "DBC", "VNQ"}
LEVERED_TICKERS = {"TQQQ"}

# name -> (tier, one-line rule). Family order is the multiple-test family.
FAMILY = [
    "SMA200_W",
    "GTAA",
    "GEM",
    "TSMOM",
    "SECTOR_MOM",
    "RSI2",
    "IBS",
    "TOM",
    "WEEKEND",
    "TQQQ_W",
    "VRP_OVERLAY",
    "SAT_GTAA",
    "SAT_TQQQ",
    "PBP_BH",
    "XYLD_BH",
]

TIER = {
    "SMA200_W": "A",
    "GTAA": "A",
    "GEM": "A",
    "TSMOM": "A",
    "SECTOR_MOM": "A",
    "RSI2": "B",
    "IBS": "B",
    "TOM": "A",
    "WEEKEND": "B",
    "TQQQ_W": "A",
    "VRP_OVERLAY": "A",
    "SAT_GTAA": "A",
    "SAT_TQQQ": "A",
    "PBP_BH": "A",
    "XYLD_BH": "A",
    "OVERNIGHT": "C",
    "PUT_INDEX": "C",
    "BXM_INDEX": "C",
    "SPY_BH": "A",
    "SIXTY40": "A",
    "SPY50": "A",
}

INFORMATIONAL = ["OVERNIGHT", "PUT_INDEX", "BXM_INDEX"]
BASELINES = ["SPY_BH", "SIXTY40", "SPY50"]


def slippage(ticker: str) -> float:
    if ticker in LEVERED_TICKERS:
        return COST_LEVERED
    if ticker in WIDE_TICKERS:
        return COST_WIDE
    return COST_EQUITY
