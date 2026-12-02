"""Early-winner rules. Written before this round's out-of-sample results.

Question. On a $5,000 sleeve that already has an index hold beside it, can a
weekly technical rule buy big winners in the first part of the move, and does
riding them with a wide stop beat SPY after costs and tax?

A big winner is a stock whose adjusted close rises at least 150% within 252
trading days. The 200% count is description only. It is not a second test.

The run's trough is the last day at the low of a contiguous stretch of days
from which that 150% gain was available. A flat base is dated on its last day
at the low, which is the launch, not the first day the later rally enters the
one-year window. The "+25%" day is the first later close at least 25% above
that trough. The "+50%" day is the same idea at 50%. A run shorter than 10
trading days is dropped. A run of more than 20x is dropped as a bad print.
The Yahoo splice repair from the sleeve study is applied before any of this.

Universe. Same point-in-time S&P 500 file as the sleeve study, same delisted
price fill, same 10 bp stock / 1 bp SPY slippage, same tax (29% at or under
365 days, 20% after). Eligible on the signal date means in the index, raw
close at least $5, 20-day average dollar volume at least $10 million. A name
that is not in the index yet is not bought. Named examples that ran before
inclusion are described and then left out of the book. Options are not tested.

What is allowed to choose a rule. Week-end signals from 2010-01-01 through
2016-12-31. The one-year outcome of the last of those signals finishes inside
2017. Nothing in 2018 or later chooses a threshold, a feature, or an exit.
The train book may keep a position into 2017. It is sold at the last session
of 2017. The test book starts fresh at the first session of 2018.

Feature menu, all known at the close, all frozen:

  rs90            126-day return at or above the 90th percentile of eligible
                  names that day
  new_high_252    close at or above the prior 252-day high
  new_high_756    close at or above the prior 756-day high
  ath             close at or above every prior high, and at least 756 prior
                  sessions exist
  ma_stack        close above the 50-day average and the 50-day above the 200-day
  vol_2x          volume at least 2x the prior 50-day average
  accum           20-day up-volume / down-volume at least 1.5
  obv_up          on-balance volume above its 50-day average
  earn_gap        a 5% or larger open gap on at least 2x volume, on the
                  earnings reaction session, and still on for the next four
                  sessions. The reaction session is the announcement session
                  when the New York timestamp is before 16:00, and the next
                  session when it is 16:00 or later. A timestamp with no clock
                  is treated as known that session.
  sector_top2     the name's sector ETF is one of the top two of the original
                  nine SPDRs by 126-day return
  vol_expand      20-day realized vol at least 1.25x the 126-day realized vol
  up_weeks_3      at least 3 of the last 4 completed weeks closed up
  upgrade_20d     an analyst action "up" in the last 20 calendar days

Nearness to the high, an 80th percentile, and a 1.5x volume print are computed
for the tables and are not allowed to become rules.

Selection. On the train weeks, rank the menu by precision / base rate. Precision
is the share of eligible stock-weeks with the feature whose max adjusted close
over the next 252 sessions is at least 150% above the signal close. A feature
needs 150 such stock-weeks to be ranked. Take the top three. The one-feature
rule is the first. The two- and three-feature rules are conjunctions. If a
conjunction has fewer than 40 train stock-weeks, drop the last feature until
it does or only one remains. A duplicate of a simpler rule is not retested.

The user-shaped rule is always in the family, even if it is rare. It is a new
252-day high, rs90, a top-two sector, and an earnings gap. If the earnings gap
has fewer than 150 train stock-weeks, the volume print (vol_2x) takes its
place and the report says so. Estimate revisions beyond that free feed are
not in the data and are not filled in from a current snapshot.

Exits, frozen, no profit target. Signal at the week's last close, buy the next
open. Risk 1.5% of equity per entry. At most six names. At most 25% of equity
in one name. A ticket under $100 is skipped. Cash earns the T-bill rate.

  MA exit. Initial stop is 2.5 times the 20-day ATR under the entry, and at
  least 12% under it. A stop wider than 80% is skipped as a bad print. After
  ten weekly closes in the trade, the stop becomes the higher of that initial
  stop and the 10-week average. A gap through the stop fills at the open.

  Percent exit. Initial stop 20% under the entry. Thereafter a 25% trail off
  the highest high through the prior session. Same gap rule.

The percent exit is applied only to the entry rule with the highest pre-tax
train CAGR under the MA exit. Ties break toward fewer features, then the name.

Walk-forward is one more rule. For entries in calendar year Y, the menu is
re-ranked on week-ends from 2010-01-01 onward whose 252-session outcome is
fully known before Y, and only the single best feature is traded, with the
MA exit. That ranking cannot see year Y.

The family is the MA versions of the one-, two-, and three-feature rules, the
user-shaped rule, the percent-exit variant, and the walk-forward. A conjunction
that collapsed into a rule already in the family is removed before the test.
The Bonferroni count is the family that is actually run.

Confirmed only if, on the first session of 2018 through the last price, all of
these hold:

1. Pre-tax CAGR above SPY over the same dates.
2. The same inequality on a fresh $5,000 in 2018-2021 and again in 2022-end.
3. t-stat of monthly sleeve-minus-SPY at least the two-sided 5% Bonferroni
   critical value across the family that was run. At least 20 months.
4. After-tax terminal wealth above SPY. The pre-tax path does not pay the
   final sale. The after-tax path does, and it pays tax at each year-end.

A rule that beats SPY on the point estimate in both halves and after tax, but
misses the t-stat, is low confidence. It is not a pass. Anything else is no
edge. Drawdown, win rate, the share of profit in the top five trades, and how
many years lagged SPY are reported and are not gates. A fat-tail book is
supposed to make its money from a few names. That concentration is discussed
in the report. It is not a second hurdle added after the fact.

A scanner is written only for a rule that confirms. It is not wired into a
workflow.
"""

from __future__ import annotations

SLEEVE = 5_000.0
FAMILY_ALPHA = 0.05

MIN_PRICE = 5.0
MIN_DOLLAR_VOL = 10_000_000.0
COST_STOCK = 0.0010
COST_SPY = 0.0001
TAX_ST = 0.29
TAX_LT = 0.20
TAX_LT_DAYS = 365

# Windows. Selection cannot see a label that uses a price after 2017.
DESCRIBE_START = "2010-01-01"
TRAIN_SIGNAL_START = "2010-01-01"
TRAIN_SIGNAL_END = "2016-12-31"
TRAIN_LIQUIDATE = "2017-12-31"
TEST_START = "2018-01-01"
TEST_A_END = "2021-12-31"
TEST_B_START = "2022-01-01"

WIN_THRESHOLD = 1.50
WIN_STRICT = 2.00
FORWARD = 252
MIN_FORWARD = 21
MIN_RUN_DAYS = 10
MAX_MULTIPLE = 20.0  # gain above this is a bad print, not a run

N_MIN = 150
CONJ_MIN = 40
MIN_NAMES_FOR_RS = 30

RISK_FRAC = 0.015
MAX_NAMES = 6
MAX_WEIGHT = 0.25
MIN_POSITION = 100.0
ATR_MULT = 2.5
ATR_N = 20
MIN_STOP_PCT = 0.12
MAX_STOP_PCT = 0.80
PCT_INIT = 0.20
PCT_TRAIL = 0.25
MA_WEEKS = 10
MA_DAYS = 50  # documented alias only; the trail is ten weekly closes

# Eligible to be chosen by the train ranking. Order is the tie-break order.
MENU = [
    "rs90",
    "new_high_252",
    "new_high_756",
    "ath",
    "ma_stack",
    "vol_2x",
    "accum",
    "obv_up",
    "earn_gap",
    "sector_top2",
    "vol_expand",
    "up_weeks_3",
    "upgrade_20d",
]

# Computed, tabulated, never selected.
DIAGNOSTIC = ["rs80", "near_high", "vol_1_5"]

NAMED = [
    # (ticker, window start, window end). The window picks which run to show.
    ("MU", "2024-01-01", "2026-12-31"),
    ("SNDK", "2025-01-01", "2026-12-31"),
    ("PLTR", "2023-01-01", "2024-12-31"),
    ("TSLA", "2019-06-01", "2021-02-01"),
]

MIN_MONTHS = 20
