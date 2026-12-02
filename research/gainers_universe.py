"""Who is allowed into the top-gainer list.

This is a description of calendar-year returns, not a trading rule. The
filters are the screen a $5 name with real volume has to pass before it can
be called one of the year's three biggest US stocks. The unfiltered list is
the same common-stock tape with those screens turned off, so the junk is
visible.

Prices from Yahoo are split-adjusted. The $5 test uses the price the stock
actually traded at, rebuilt by multiplying later splits back in. The return
uses the dividend-adjusted close, so a split is not a gain.
"""

from __future__ import annotations

import re

# Traded price at the first session of the year.
MIN_PRICE = 5.0
# Average dollar volume over the 20 sessions ending the prior year.
MIN_DOLLAR_VOL = 10_000_000.0
# Alternative gate when a filing gives share count. Quiet large caps.
MIN_MARKET_CAP = 1_000_000_000.0

# A year whose log gain is mostly one session is a pop or a bad print,
# not a run. Kept if the stock had already doubled before that session.
POP_SHARE = 0.50
POP_ALREADY = 1.00  # gain from year start to the day before the pop

# A reverse split in the last 60 sessions, or a traded price under $1 in
# that window, is a penny stock wearing a new sticker.
REVERSE_SPLIT_MAX = 0.2  # 1-for-5 or worse (Yahoo stores 1-for-10 as 0.1)
REVERSE_LOOKBACK = 60

YEARS = list(range(2016, 2027))
YEAR_END_CAP = "2026-12-01"

EXCHANGES_OK = {"N", "A"}  # NYSE, NYSE American (the old AMEX). Nasdaq is separate.

# Share classes and preferreds. Class letters stay. Preferreds and warrants go.
_DROP_SUFFIX = re.compile(
    r"(-|\.)(W|WS|WT|U|UN|R|RT|P[A-Z]?|PR[A-Z]?)$",
    re.I,
)
_DROP_NAME = re.compile(
    r"\b(warrant|rights?|units?|preferred|debenture|notes? due|etf|etn|fund|"
    r"acquisition corp|blank check|spac)\b",
    re.I,
)

BIOTECH_SIC = {2833, 2834, 2835, 2836}
SPAC_SIC = {6770}

# Revenue tags, first match that the company actually reports wins.
REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "RegulatedAndUnregulatedOperatingRevenue",
    "InterestAndDividendIncomeOperating",
    "PremiumsEarnedNet",
    "TotalRevenuesAndOtherIncome",
]


def yahoo_symbol(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


def keep_symbol(symbol: str, name: str) -> bool:
    sym = "" if symbol is None else str(symbol).strip().upper()
    if not sym or sym == "NAN" or " " in sym or "^" in sym or "$" in sym:
        return False
    if _DROP_SUFFIX.search(sym):
        return False
    label = "" if name is None or (isinstance(name, float)) else str(name)
    if label and label.lower() != "nan" and _DROP_NAME.search(label):
        return False
    return True


def is_spac_name(name: str) -> bool:
    if not name:
        return False
    return bool(re.search(r"acquisition corp|blank check|\bspac\b", name, re.I))
