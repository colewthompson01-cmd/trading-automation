#!/usr/bin/env python3
"""
swing_scanner.py — Weekly research screen. Sunday evening via GitHub Actions.

This is a log of the highest-scoring name, not a validated trade. The rebuilt
backtest in backtest_swing.py (next-open entries, gap-aware stops, 5 bps a
side, current S&P 500 + Nasdaq-100) did not find an edge over SPY. See REPORT.md.

The old +40% 6-month relative-strength floor made both the 2018-2022 and
2023-2026 samples worse, so it is no longer a hard gate. Relative strength is
still 20% of the score. The 150% ceiling was removed in code but the check was
left behind and crashed the job; that check is gone.

Scoring weights, unchanged:
  50MA vs 200MA spread 25% · 6-month RS vs SPY 20% · 4-week quietness 20%
  ATR compression 15% · RSI 40-55 10% · 1-year RS vs SPY 10%

Hard filters: above the 200-day average · 50-day above 200-day · RSI < 68
  · prior 4-week return < 15% · composite score >= 60

A 10% stop and a 30% target are shown as an illustrative bracket. The 30%
target was an idea, and the test did not establish it as an exit rule.

Each candidate also shows ATR(14) risk: a stop 2.0 ATRs from the last close,
and a whole-share count that risks 1% of a $14,500 account to that stop.
That block is informational. It is not part of the score and it does not
change which name is selected.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import json, os, smtplib, argparse, math
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────
TOP_N          = 1         # single highest score per week
MIN_SCORE      = 60        # minimum composite score (0-100)
MIN_VOLUME     = 500_000
MIN_PRICE      = 15
STOP_PCT       = 0.10      # illustrative 10% stop, not a tested edge
TARGET_PCT     = 0.30      # illustrative only; not a validated exit
TIME_STOP_DAYS = 252       # about one year of trading sessions
MAX_SECTOR     = 2
ACCOUNT_SIZE   = 14_500    # 1% risk budget for ATR sizing and the 10% illustration
RISK_PCT       = 0.01
ATR_PERIOD     = 14        # daily true-range average
ATR_STOP_MULT  = 2.0       # suggested stop is this many ATRs from the last close

# Scoring weights (sum to 1.0)
W_TREND_SPREAD = 0.25   # 50MA vs 200MA gap
W_RS_6M        = 0.20   # 6-month RS vs SPY
W_QUIETNESS    = 0.20   # prior 4-week NOT running
W_ATR_COMPRESS = 0.15   # ATR compression
W_RSI          = 0.10   # RSI zone 40-55
W_RS_1Y        = 0.10   # 1-year RS vs SPY

GMAIL_USER     = "cwthompsonusa@gmail.com"
GMAIL_TO       = "cwthompsonusa@gmail.com"
POSITIONS_FILE = os.path.join(os.path.dirname(__file__), "swing_positions.json")
SNAPSHOT_FILE  = os.path.join(os.path.dirname(__file__), "latest_swing_scan.json")

# ── S&P 500 Universe ─────────────────────────────────────────
SP500 = [
    'MMM','AOS','ABT','ABBV','ACN','ADBE','AMD','AES','AFL','A','APD','ABNB','AKAM','ALB',
    'ARE','ALGN','ALLE','LNT','ALL','GOOGL','GOOG','MO','AMZN','AMCR','AEE','AAL','AEP',
    'AXP','AIG','AMT','AWK','AMP','AME','AMGN','APH','ADI','ANSS','AON','APA','AAPL','AMAT',
    'APTV','ACGL','ADM','ANET','AJG','AIZ','T','ATO','ADSK','ADP','AZO','AVB','AVY','AXON',
    'BKR','BALL','BAC','BK','BBWI','BAX','BDX','BRK-B','BBY','BIO','TECH','BIIB','BLK',
    'BX','BA','BKNG','BWA','BSX','BMY','AVGO','BR','BRO','BF-B','BLDR','BG','CDNS','CZR',
    'CPT','CPB','COF','CAH','KMX','CCL','CARR','CTLT','CAT','CBOE','CBRE','CDW','CE','COR',
    'CNC','CNP','CF','CHRW','CRL','SCHW','CHTR','CVX','CMG','CB','CHD','CI','CINF','CTAS',
    'CSCO','C','CFG','CLX','CME','CMS','KO','CTSH','CL','CMCSA','CAG','COP','ED','STZ',
    'CEG','COO','CPRT','GLW','CPAY','CTVA','CSGP','COST','CTRA','CRWD','CCI','CSX','CMI',
    'CVS','DHR','DRI','DVA','DAY','DECK','DE','DAL','DVN','DXCM','FANG','DLR','DFS','DG',
    'DLTR','D','DPZ','DOV','DOW','DHI','DTE','DUK','DD','EMN','ETN','EBAY','ECL','EIX',
    'EW','EA','ELV','EMR','ENPH','ETR','EOG','EPAM','EQT','EFX','EQIX','EQR','ESS','EL',
    'ETSY','EG','ES','EXC','EXPE','EXPD','EXR','XOM','FFIV','FDS','FICO','FAST','FRT',
    'FDX','FIS','FITB','FSLR','FE','FI','FLT','FMC','F','FTNT','FTV','FOXA','FOX','BEN',
    'FCX','GRMN','IT','GE','GEHC','GEV','GEN','GNRC','GD','GIS','GM','GPC','GILD','GS',
    'HAL','HIG','HAS','HCA','DOC','HSIC','HSY','HES','HPE','HLT','HD','HON','HRL','HST',
    'HWM','HPQ','HUBB','HUM','HBAN','HII','IBM','IEX','IDXX','ITW','INCY','IR','PODD',
    'INTC','ICE','IFF','IP','IPG','INTU','ISRG','IVZ','INVH','IQV','IRM','JBHT','JBL',
    'JKHY','J','JNJ','JCI','JPM','JNPR','K','KVUE','KDP','KEY','KEYS','KMB','KIM','KMI',
    'KKR','KLAC','KHC','KR','LHX','LH','LRCX','LW','LVS','LDOS','LEN','LLY','LIN','LYV',
    'LKQ','LMT','L','LOW','LULU','LYB','MTB','MRO','MPC','MKTX','MAR','MMC','MLM','MAS',
    'MA','MTCH','MKC','MCD','MCK','MDT','MRK','META','MET','MTD','MGM','MCHP','MU','MSFT',
    'MAA','MRNA','MHK','MOH','TAP','MDLZ','MPWR','MNST','MCO','MS','MOS','MSI','MSCI',
    'NDAQ','NTAP','NFLX','NEM','NWSA','NWS','NEE','NKE','NI','NDSN','NSC','NTRS','NOC',
    'NCLH','NRG','NUE','NVDA','NVR','NXPI','ORLY','OXY','ODFL','OMC','ON','OKE','ORCL',
    'OTIS','PCAR','PKG','PANW','PARA','PH','PAYX','PAYC','PYPL','PNR','PEP','PFE','PCG',
    'PM','PSX','PNW','PNC','POOL','PPG','PPL','PFG','PG','PGR','PLD','PRU','PEG','PTC',
    'PSA','PHM','QRVO','PWR','QCOM','DGX','RL','RJF','RTX','O','REG','REGN','RF','RSG',
    'RMD','RVTY','ROK','ROL','ROP','ROST','RCL','SPGI','CRM','SBAC','SLB','STX','SRE',
    'NOW','SHW','SPG','SWKS','SJM','SW','SNA','SOLV','SO','LUV','SWK','SBUX','STT','STLD',
    'STE','SYK','SMCI','SYF','SNPS','SYY','TMUS','TROW','TTWO','TPR','TRGP','TGT','TEL',
    'TDY','TFX','TER','TSLA','TXN','TXT','TMO','TJX','TSCO','TT','TDG','TRV','TRMB','TFC',
    'TYL','TSN','USB','UBER','UDR','ULTA','UNP','UAL','UPS','URI','UNH','UHS','VLO','VTR',
    'VLTO','VRSN','VRSK','VZ','VRTX','VTRS','VICI','V','VMC','WRB','GWW','WAB','WBA','WMT',
    'DIS','WBD','WM','WAT','WEC','WFC','WELL','WST','WDC','WY','WHR','WMB','WTW','WYNN',
    'XEL','XYL','YUM','ZBRA','ZBH','ZTS'
]

# ── Indicators ───────────────────────────────────────────────

def calc_rsi(prices, period=14):
    delta = prices.diff()
    gain  = delta.where(delta > 0, 0).rolling(period).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calc_bb_width(prices, period=20):
    sma   = prices.rolling(period).mean()
    sigma = prices.rolling(period).std()
    upper = sma + 2 * sigma
    lower = sma - 2 * sigma
    return (upper - lower) / sma * 100  # % width

def _finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False

def true_range(high, low, close):
    """True range. A gap past the prior close widens the range past high-low."""
    prev_close = close.shift(1)
    parts = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    return parts.max(axis=1)

def atr_from_true_range(true_ranges, period=ATR_PERIOD):
    """Simple mean of `period` true ranges. Same ATR the backtest stores as atr14."""
    return true_ranges.rolling(period).mean()

def average_true_range(high, low, close, period=ATR_PERIOD):
    """ATR from daily bars. The first bar has no prior close, so its range is high-low."""
    return atr_from_true_range(true_range(high, low, close), period)

def suggested_stop(entry, atr, side="long", multiplier=None):
    """Stop `multiplier` ATRs from the entry. Longs subtract, shorts add."""
    if multiplier is None:
        multiplier = ATR_STOP_MULT
    if side not in ("long", "short"):
        raise ValueError(f"side must be 'long' or 'short', got {side!r}")
    if not _finite(entry) or not _finite(atr):
        return None
    distance = float(multiplier) * float(atr)
    if side == "short":
        return float(entry) + distance
    return float(entry) - distance

def size_position(entry, stop, account_size=None, risk_pct=None):
    """Whole shares that risk account_size * risk_pct between entry and stop.

    Share count is floor(risk budget / stop distance). Position value
    (shares times entry) is then capped at account_size by dropping shares.
    Dollar risk is the cash lost if that stop fills after the cap.

    The scanner only emits longs. Distance is absolute so a short, whose stop
    sits above the entry, still gets a positive share count.
    """
    if account_size is None:
        account_size = ACCOUNT_SIZE
    if risk_pct is None:
        risk_pct = RISK_PCT
    empty = {"shares": 0, "dollar_risk": 0.0, "position_value": 0.0}
    if not all(_finite(v) for v in (entry, stop, account_size, risk_pct)):
        return empty
    entry = float(entry)
    stop = float(stop)
    account_size = float(account_size)
    risk_pct = float(risk_pct)
    if entry <= 0 or account_size <= 0 or risk_pct < 0:
        return empty
    distance = abs(entry - stop)
    if distance <= 0:
        return empty
    shares = math.floor((account_size * risk_pct) / distance)
    if shares < 1:
        return empty
    max_shares = math.floor(account_size / entry)
    # floor() can land one share high when entry * n is a hair over the account.
    if max_shares >= 1 and (max_shares * entry) > account_size + 1e-6:
        max_shares -= 1
    if shares > max_shares:
        shares = max_shares
    if shares < 1:
        return empty
    return {
        "shares": int(shares),
        "dollar_risk": float(shares * distance),
        "position_value": float(shares * entry),
    }

def atr_risk_snapshot(entry, atr, side="long"):
    """Fields added to each candidate. None when ATR cannot be used.

    Shares are sized from the unrounded last close and the unrounded stop.
    Dollar amounts are then rounded for the email and the JSON snapshot.
    """
    blank = {
        "atr14": None,
        "atr_pct": None,
        "atr_stop": None,
        "suggested_shares": None,
        "dollar_risk": None,
        "position_value": None,
    }
    if not _finite(entry) or not _finite(atr) or float(entry) <= 0 or float(atr) < 0:
        return blank
    entry = float(entry)
    atr = float(atr)
    stop = suggested_stop(entry, atr, side=side)
    if stop is None:
        return blank
    sized = size_position(entry, stop)
    position_value = round(sized["position_value"], 2)
    if position_value > ACCOUNT_SIZE:
        position_value = round(float(ACCOUNT_SIZE), 2)
    return {
        "atr14": round(atr, 4),
        "atr_pct": round(atr / entry * 100.0, 2),
        "atr_stop": round(stop, 2),
        "suggested_shares": sized["shares"],
        "dollar_risk": round(sized["dollar_risk"], 2),
        "position_value": position_value,
    }

def format_atr_risk_line(candidate):
    """One plain-text line of ATR risk for the console log and the email."""
    atr14 = candidate.get("atr14")
    atr_pct = candidate.get("atr_pct")
    stop = candidate.get("atr_stop")
    shares = candidate.get("suggested_shares")
    dollar_risk = candidate.get("dollar_risk")
    position_value = candidate.get("position_value")
    if any(v is None for v in (atr14, atr_pct, stop, shares, dollar_risk, position_value)):
        return (
            "ATR n/a | suggested stop n/a | shares n/a | "
            "dollar risk n/a | position value n/a"
        )
    return (
        f"ATR ${atr14:.4f} ({atr_pct:.2f}% of price) | "
        f"suggested stop ${stop:.2f} | "
        f"{shares} shares | "
        f"dollar risk ${dollar_risk:,.2f} | "
        f"position value ${position_value:,.2f}"
    )

# ── Score a single ticker ────────────────────────────────────

def score_ticker(ticker, spy_returns):
    """
    Composite used by the Sunday screen. The weights were not confirmed as an
    edge. See REPORT.md. The +15 pullback bonus below the quietness score never
    changes a result: any 4-week return at or below +2% is already 100.
    """
    try:
        hist = yf.Ticker(ticker).history(period='2y')
        if hist.empty or len(hist) < 210:
            return None
        hist = hist.dropna(subset=['Close','Volume','High','Low'])
        if len(hist) < 210:
            return None

        c   = hist['Close']
        v   = hist['Volume']
        price     = float(c.iloc[-1])
        avg_vol   = float(v.tail(50).mean())

        if price < MIN_PRICE or avg_vol < MIN_VOLUME:
            return None

        # ── MAs ───────────────────────────────────────────────
        if len(c) < 200:
            return None
        ma50  = float(c.tail(50).mean())
        ma200 = float(c.tail(200).mean())

        # ── Hard filters ──────────────────────────────────────
        # Must be above 200MA and 50MA must be above 200MA
        if price < ma200:
            return None
        if ma50 < ma200:
            return None

        # RSI — must not be overbought
        rsi_s  = calc_rsi(c)
        cur_rsi = float(rsi_s.iloc[-1])
        if np.isnan(cur_rsi) or cur_rsi > 68:
            return None

        # Prior 4-week return — if already running >15%, skip
        ret_4w = float(c.iloc[-1] / c.iloc[-20] - 1) if len(c) >= 20 else 0
        if ret_4w > 0.15:
            return None

        # ── Signal 1: 50MA vs 200MA spread (25%) ─────────────
        # Bigger gap = healthier uptrend. Normalize: 5% gap = 50 pts, 20% = 100
        ma_spread     = (ma50 - ma200) / ma200   # e.g. 0.12 = 12% above
        trend_score   = min(100, max(0, ma_spread / 0.20 * 100))

        # ── Signal 2: 6-month RS vs SPY (20%) ────────────────
        rs_6m_val  = spy_returns.get('6m_stock_ret', {}).get(ticker, None)
        spy_6m     = spy_returns.get('6m', 0)
        rs_6m      = None
        rs_6m_score = 50
        if len(c) >= 126:
            rs_6m       = float(c.iloc[-1] / c.iloc[-126] - 1) - spy_6m
            # Sweet spot: +10% to +40% above SPY. Research: 0 to +30% = best breakout rate
            rs_6m_score = min(100, max(0, (rs_6m + 0.05) / 0.35 * 100))

        # ── Signal 3: Prior 4-week quietness (20%) ────────────
        # Research finding: breakouts had +0.03% prior 4wk vs +3.44% for non-events
        # Score peaks at flat to slightly down (-5% to +2%), degrades as it rises
        if ret_4w <= 0.02:
            quiet_score = 100   # flat or slightly down = perfect setup
        elif ret_4w <= 0.08:
            quiet_score = max(0, 100 - (ret_4w - 0.02) / 0.06 * 70)
        else:
            quiet_score = max(0, 30 - (ret_4w - 0.08) / 0.07 * 30)
        # Also reward slight pullback (down 3-10% = healthy reset)
        if -0.10 <= ret_4w <= -0.03:
            quiet_score = min(100, quiet_score + 15)

        # ── Signal 4: ATR compression (15%) ──────────────────
        # Recent ATR (10d) vs prior ATR (10-30d ago). Compression < 1 = tight base.
        # Same true-range series is reused below for ATR(14). No extra fetch.
        tr = true_range(hist['High'], hist['Low'], hist['Close'])
        atr_recent = float(tr.tail(10).mean())
        atr_prior  = float(tr.iloc[-30:-10].mean()) if len(tr) >= 30 else float(tr.mean())
        compression = atr_recent / atr_prior if atr_prior > 0 else 1.0
        # < 0.6 = very tight (best), > 1.2 = expanding (worst)
        atr_score = min(100, max(0, (1.2 - compression) / 0.6 * 100))

        # ── Signal 5: RSI zone 40-55 (10%) ───────────────────
        # Research: RSI < 50 bucket had highest breakout rate (27.1%)
        if 40 <= cur_rsi <= 55:
            rsi_score = 100
        elif 35 <= cur_rsi < 40 or 55 < cur_rsi <= 62:
            rsi_score = 60
        elif 62 < cur_rsi <= 68:
            rsi_score = 20
        else:
            rsi_score = 0

        # ── Signal 6: 1-year RS vs SPY (10%) ─────────────────
        spy_1y = spy_returns.get('1y', 0)
        rs_1y  = None
        rs_1y_score = 50
        if len(c) >= 252:
            rs_1y       = float(c.iloc[-1] / c.iloc[-252] - 1) - spy_1y
            rs_1y_score = min(100, max(0, (rs_1y + 0.05) / 0.50 * 100))

        # ── Composite (0-100) ─────────────────────────────────
        composite = (
            trend_score  * W_TREND_SPREAD +
            rs_6m_score  * W_RS_6M +
            quiet_score  * W_QUIETNESS +
            atr_score    * W_ATR_COMPRESS +
            rsi_score    * W_RSI +
            rs_1y_score  * W_RS_1Y
        )
        score = round(composite, 1)

        h52  = float(c.tail(252).max())
        h20  = float(c.tail(20).max())
        stop   = round(price * (1 - STOP_PCT), 2)
        target = round(price * (1 + TARGET_PCT), 2)
        rr     = round(TARGET_PCT / STOP_PCT, 1)
        # 252 trading days is about 365 calendar days.
        time_stop = datetime.now() + timedelta(days=round(TIME_STOP_DAYS * 365 / 252))
        risk_dollars = ACCOUNT_SIZE * RISK_PCT
        dollars = risk_dollars / STOP_PCT
        shares = round(dollars / price, 2) if price else 0
        # ATR(14) is reported only. It is not a filter and it is not in the score.
        # A failure here must not drop a name the score already accepted.
        try:
            atr14 = float(atr_from_true_range(tr).iloc[-1])
            atr_risk = atr_risk_snapshot(price, atr14, side="long")
        except Exception:
            atr_risk = atr_risk_snapshot(float("nan"), float("nan"))

        return {
            'ticker':            ticker,
            'price':             round(price, 2),
            'score':             score,
            'rs_6m':             round(rs_6m * 100, 1) if rs_6m is not None else None,
            'rs_1y':             round(rs_1y * 100, 1) if rs_1y is not None else None,
            'rsi':               round(cur_rsi, 1),
            'ret_4w':            round(ret_4w * 100, 1),
            'ma_spread':         round(ma_spread * 100, 1),
            'atr_compression':   round(compression, 2),
            'pct_from_52w_high': round((price - h52) / h52 * 100, 1),
            'pct_from_20d_high': round((price - h20) / h20 * 100, 1),
            'above_200':         True,
            'ma50':              round(ma50, 2),
            'ma200':             round(ma200, 2),
            'stop':              stop,
            'target':            target,
            'rr':                rr,
            'time_stop_date':    time_stop.strftime('%Y-%m-%d'),
            'illustrative_shares': shares,
            'illustrative_dollars': round(dollars, 0),
            **atr_risk,
        }
    except Exception:
        return None

# ── Fetch fundamentals for top candidates ────────────────────

def enrich_candidate(cand):
    """Add sector, name, analyst rating to a scored candidate."""
    try:
        info   = yf.Ticker(cand['ticker']).info
        cand['name']   = info.get('shortName', cand['ticker'])
        cand['sector'] = info.get('sector', 'Unknown')
        rec            = info.get('recommendationMean', None)
        cand['analyst_rating'] = round(rec, 1) if rec else None
        eps_gr = info.get('earningsGrowth', None)
        cand['eps_growth'] = f"{round(eps_gr*100,1)}%" if eps_gr else 'N/A'
        cand['fwd_pe']     = round(info.get('forwardPE', 0) or 0, 1) or 'N/A'
        return cand
    except Exception:
        cand['name']   = cand['ticker']
        cand['sector'] = 'Unknown'
        cand['analyst_rating'] = None
        cand['eps_growth'] = 'N/A'
        cand['fwd_pe']     = 'N/A'
        return cand

# ── Position Tracking ────────────────────────────────────────

def load_positions():
    if os.path.exists(POSITIONS_FILE):
        with open(POSITIONS_FILE) as f:
            return json.load(f).get('positions', [])
    return []

def save_positions(positions):
    with open(POSITIONS_FILE, 'w') as f:
        json.dump({'positions': positions, 'updated': datetime.now().isoformat()}, f, indent=2)

def check_exits(positions):
    """Check open positions against stop/target/time stop. Returns (exits, still_open)."""
    exits      = []
    still_open = []
    today      = datetime.now()

    for pos in positions:
        if pos.get('status') != 'open':
            continue
        try:
            hist  = yf.Ticker(pos['ticker']).history(period='5d')
            price = float(hist['Close'].iloc[-1]) if not hist.empty else None
        except Exception:
            price = None

        if price is None:
            still_open.append(pos)
            continue

        entry      = pos['entry_price']
        stop       = pos['stop']
        target     = pos['target']
        time_stop  = datetime.strptime(pos['time_stop_date'], '%Y-%m-%d')
        pnl_pct    = round((price - entry) / entry * 100, 1)

        if price <= stop:
            exits.append({**pos, 'exit_price': price, 'exit_reason': 'STOP HIT', 'pnl_pct': pnl_pct})
        elif price >= target:
            exits.append({**pos, 'exit_price': price, 'exit_reason': 'TARGET HIT', 'pnl_pct': pnl_pct})
        elif today >= time_stop:
            exits.append({**pos, 'exit_price': price, 'exit_reason': 'TIME STOP', 'pnl_pct': pnl_pct})
        else:
            still_open.append({**pos, 'current_price': price, 'pnl_pct': pnl_pct})

    return exits, still_open

# ── Sector-Diversified Top N Selection ───────────────────────

def select_top_n(candidates, n=TOP_N):
    """Highest scores, at most two names from one sector. Score gate only.

    The +40% / +150% 6-month relative-strength band is not applied. The floor
    lowered expectancy in both test periods, and the ceiling was deleted while
    this function still referenced it, which crashed the Sunday job.
    """
    sector_count = {}
    selected     = []
    for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
        if c['score'] < MIN_SCORE:
            continue
        sec = c.get('sector', 'Unknown')
        if sector_count.get(sec, 0) >= MAX_SECTOR:
            continue
        sector_count[sec] = sector_count.get(sec, 0) + 1
        selected.append(c)
        if len(selected) >= n:
            break
    return selected

# ── HTML Email ───────────────────────────────────────────────

def build_html(candidates, exits, still_open):
    now    = datetime.now().strftime('%A, %B %-d, %Y')
    n_cand = len(candidates)

    rows = ''
    for i, c in enumerate(candidates, 1):
        rr_color   = '#1a7a1a' if c['rr'] >= 2 else '#c88000'
        rs6m       = c.get('rs_6m', 0) or 0
        rs6m_color = '#1a7a1a' if rs6m > 0 else '#c00000'
        ma_spread  = c.get('ma_spread', 0) or 0
        atr_cmp    = c.get('atr_compression', 1.0) or 1.0
        atr_color  = '#1a7a1a' if atr_cmp < 0.85 else ('#c88000' if atr_cmp < 1.0 else '#888')
        ret4w      = c.get('ret_4w', 0) or 0
        ret4w_color= '#1a7a1a' if ret4w <= 2 else ('#c88000' if ret4w <= 8 else '#c00000')

        rows += f"""
        <tr style="background:{'#f9f9f9' if i%2==0 else '#ffffff'}">
          <td style="padding:12px 8px;font-weight:bold;font-size:15px">{i}. {c['ticker']}</td>
          <td style="padding:12px 8px;color:#555;font-size:12px">{c.get('name','')}<br>
              <span style="color:#888">{c.get('sector','')}</span></td>
          <td style="padding:12px 8px;text-align:center">
              <span style="font-size:16px;font-weight:bold">${c['price']}</span></td>
          <td style="padding:12px 8px;text-align:center">
              <span style="background:#1a4d1a;color:white;padding:3px 8px;border-radius:4px;font-size:13px;font-weight:bold">
              {c['score']}</span></td>
          <td style="padding:12px 8px;text-align:center;color:{rs6m_color};font-weight:bold">
              {'+' if rs6m>0 else ''}{rs6m}%</td>
          <td style="padding:12px 8px;text-align:center;font-weight:bold">
              {'+' if ma_spread>0 else ''}{ma_spread}%</td>
          <td style="padding:12px 8px;text-align:center;color:{atr_color};font-weight:bold">
              {atr_cmp:.2f}</td>
          <td style="padding:12px 8px;text-align:center">{c['rsi']}</td>
          <td style="padding:12px 8px;text-align:center;color:{ret4w_color}">
              {'+' if ret4w>0 else ''}{ret4w}%</td>
          <td style="padding:12px 8px;text-align:center;color:#c00000;font-weight:bold">${c['stop']}</td>
          <td style="padding:12px 8px;text-align:center;color:#1a7a1a;font-weight:bold">${c['target']}</td>
          <td style="padding:12px 8px;text-align:center;color:{rr_color};font-weight:bold">{c['rr']}:1</td>
          <td style="padding:12px 8px;text-align:center;font-size:12px">{c['time_stop_date']}<br>
              <span style="color:#888">${c.get('illustrative_dollars', 0):,.0f} · {c.get('illustrative_shares', 0)} sh</span></td>
        </tr>
        <tr style="background:{'#f9f9f9' if i%2==0 else '#ffffff'}">
          <td colspan="13" style="padding:0 8px 12px 8px;font-size:12px;color:#333;font-family:monospace">
            {format_atr_risk_line(c)}
          </td>
        </tr>"""

    exit_section = ''
    if exits:
        exit_rows = ''
        for e in exits:
            color  = '#1a7a1a' if e['pnl_pct'] > 0 else '#c00000'
            emoji  = '✅' if 'TARGET' in e['exit_reason'] else ('🛑' if 'STOP' in e['exit_reason'] else '⏱️')
            exit_rows += f"""
            <tr>
              <td style="padding:8px">{emoji} <b>{e['ticker']}</b></td>
              <td style="padding:8px">{e['exit_reason']}</td>
              <td style="padding:8px">${e['entry_price']} → ${e['exit_price']}</td>
              <td style="padding:8px;color:{color};font-weight:bold">{'+' if e['pnl_pct']>0 else ''}{e['pnl_pct']}%</td>
            </tr>"""

        exit_section = f"""
        <div style="margin:24px 0">
          <h2 style="color:#8B4513;font-size:14px;font-family:monospace;border-bottom:1px solid #ddd;padding-bottom:6px">
            EXIT ALERTS — ACTION REQUIRED</h2>
          <table style="width:100%;border-collapse:collapse;font-size:13px">
            <tr style="background:#fff3e0">
              <th style="padding:8px;text-align:left">Ticker</th>
              <th style="padding:8px;text-align:left">Reason</th>
              <th style="padding:8px;text-align:left">Price</th>
              <th style="padding:8px;text-align:left">P&L</th>
            </tr>
            {exit_rows}
          </table>
        </div>"""

    open_section = ''
    if still_open:
        open_rows = ''
        for p in still_open:
            color = '#1a7a1a' if p.get('pnl_pct', 0) > 0 else '#c00000'
            open_rows += f"""
            <tr>
              <td style="padding:6px"><b>{p['ticker']}</b></td>
              <td style="padding:6px">${p['entry_price']}</td>
              <td style="padding:6px">${p.get('current_price','—')}</td>
              <td style="padding:6px;color:{color}">{'+' if p.get('pnl_pct',0)>0 else ''}{p.get('pnl_pct','—')}%</td>
              <td style="padding:6px;color:#c00000">${p['stop']}</td>
              <td style="padding:6px;color:#1a7a1a">${p['target']}</td>
              <td style="padding:6px;color:#888;font-size:11px">{p['time_stop_date']}</td>
            </tr>"""

        open_section = f"""
        <div style="margin:24px 0">
          <h2 style="color:#333;font-size:14px;font-family:monospace;border-bottom:1px solid #ddd;padding-bottom:6px">
            OPEN POSITIONS ({len(still_open)})</h2>
          <table style="width:100%;border-collapse:collapse;font-size:12px">
            <tr style="background:#f0f0f0">
              <th style="padding:6px;text-align:left">Ticker</th>
              <th style="padding:6px">Entry</th>
              <th style="padding:6px">Current</th>
              <th style="padding:6px">P&L</th>
              <th style="padding:6px">Stop</th>
              <th style="padding:6px">Target</th>
              <th style="padding:6px">Time Stop</th>
            </tr>
            {open_rows}
          </table>
        </div>"""

    return f"""<!DOCTYPE html>
<html><body style="margin:0;padding:20px;font-family:Arial,sans-serif;background:#f5f5f5">
<div style="max-width:900px;margin:0 auto;background:white;border-radius:8px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.1)">

  <div style="background:#1a1a2e;color:white;padding:20px 24px">
    <div style="font-family:monospace;font-size:11px;color:#aaa">WEEKLY SWING SCANNER</div>
    <div style="font-size:22px;font-weight:bold;margin:4px 0">Weekly research screen</div>
    <div style="font-size:13px;color:#ccc">{now} · S&P 500 · not a trade recommendation</div>
    <div style="margin-top:12px;font-size:12px;color:#f0d78c;line-height:1.6">
      Rebuilt test, next-open fills, costs, gap-aware stops. With the old +40% 6-month
      relative-strength floor: about +0.3%/trade then +2.0%/trade (2018–2022, then 2023–2026),
      not distinguishable from zero. That floor has been removed. Without it: about +1.4% then +3.7% per trade.
      A $14k account risking 1% still compounded at a few percent a year. SPY was about +9% then +19%.
      A plain 6-month relative-strength sort beat this score. Buy the next open if you buy at all, not Friday's close.
      The 10% stop and 30% target are an illustration, not a tested exit. Time stop is about one year.
    </div>
  </div>

  <div style="padding:20px 24px">
    {exit_section}
    {open_section}

    <h2 style="color:#333;font-size:14px;font-family:monospace;border-bottom:1px solid #ddd;padding-bottom:6px">
      NEW CANDIDATES THIS WEEK</h2>

    <div style="overflow-x:auto">
    <table style="width:100%;border-collapse:collapse;font-size:13px">
      <tr style="background:#1a1a2e;color:white">
        <th style="padding:10px 8px;text-align:left">Ticker</th>
        <th style="padding:10px 8px;text-align:left">Name / Sector</th>
        <th style="padding:10px 8px;text-align:center">Price</th>
        <th style="padding:10px 8px;text-align:center">Score</th>
        <th style="padding:10px 8px;text-align:center">6M RS</th>
        <th style="padding:10px 8px;text-align:center">MA Spread</th>
        <th style="padding:10px 8px;text-align:center">ATR Cmp</th>
        <th style="padding:10px 8px;text-align:center">RSI</th>
        <th style="padding:10px 8px;text-align:center">4wk Ret</th>
        <th style="padding:10px 8px;text-align:center">10% Stop</th>
        <th style="padding:10px 8px;text-align:center">Target</th>
        <th style="padding:10px 8px;text-align:center">R:R</th>
        <th style="padding:10px 8px;text-align:center">Time Stop</th>
      </tr>
      {rows}
    </table>
    </div>

    <div style="margin-top:20px;padding:12px;background:#f9f9f9;border-radius:6px;font-size:11px;color:#888;line-height:1.6">
      Not a trade recommendation. The screen lost to SPY and to simply buying the strongest 6-month relative-strength name with the same stop and target.
      Illustrative size on the 10% stop is 1% of a $14,500 account divided by that stop, about $1,450 of stock. Most of the account stays in cash at that size.
      ATR(14) is the 14-day average true range, gaps included. The suggested stop is the last close minus 2.0 times that ATR.
      Share count is the whole shares that risk 1% of $14,500 down to that stop. Position value is capped at $14,500, and dollar risk is what those shares lose if the stop fills.
      This ATR block does not change the score or which name is picked.
      Score = 50/200-day spread (25%) · 6-month RS (20%) · 4-week quietness (20%) · ATR compression (15%) · RSI zone (10%) · 1-year RS (10%).
      There is no +40% relative-strength floor. Full numbers are in REPORT.md.
    </div>
  </div>
</div>
</body></html>"""

# ── Send Email ───────────────────────────────────────────────

def send_email(html, n_cand, n_exits):
    password = os.environ.get('GMAIL_APP_PASSWORD')
    if not password:
        print('[email] GMAIL_APP_PASSWORD not set — skipping email')
        return

    subject = f"Swing screen (research, not a trade): {n_cand} name{'s' if n_cand != 1 else ''}"
    if n_exits:
        subject += f" · {n_exits} EXIT ALERT{'S' if n_exits>1 else ''}"

    msg = MIMEMultipart('alternative')
    msg['Subject'] = subject
    msg['From']    = GMAIL_USER
    msg['To']      = GMAIL_TO
    msg.attach(MIMEText(html, 'html'))

    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as s:
        s.login(GMAIL_USER, password)
        s.send_message(msg)
    print(f'[email] Sent: {subject}')

# ── Write JSON Snapshot ──────────────────────────────────────

def write_snapshot(candidates, exits, still_open):
    snap = {
        'scan_time':   datetime.now().isoformat(),
        'candidates':  candidates,
        'exits':       exits,
        'open_positions': still_open,
    }
    with open(SNAPSHOT_FILE, 'w') as f:
        json.dump(snap, f, indent=2)
    print(f'[snapshot] Written → {SNAPSHOT_FILE}')

# ── Main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--email', action='store_true', help='Send email')
    parser.add_argument('--no-snapshot', action='store_true')
    args = parser.parse_args()

    print('=' * 58)
    print('  SWING SCANNER — S&P 500')
    print(f'  {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    print('=' * 58)

    # Fetch SPY return windows as RS baseline
    print('\n[1] Fetching SPY baseline...')
    try:
        spy_hist = yf.Ticker('SPY').history(period='2y')
        spy_hist = spy_hist[['Close']].dropna()
        spy_6m   = float(spy_hist['Close'].iloc[-1] / spy_hist['Close'].iloc[-126] - 1) if len(spy_hist) >= 126 else 0
        spy_1y   = float(spy_hist['Close'].iloc[-1] / spy_hist['Close'].iloc[-252] - 1) if len(spy_hist) >= 252 else 0
        spy_returns = {'6m': spy_6m, '1y': spy_1y}
        print(f'    SPY 6M: {round(spy_6m*100,1)}%  1Y: {round(spy_1y*100,1)}%')
    except Exception as e:
        print(f'    SPY fetch failed: {e}')
        spy_returns = {'6m': 0.0, '1y': 0.0}

    # Score all tickers
    print(f'\n[2] Scoring {len(SP500)} tickers...')
    candidates = []
    for i, ticker in enumerate(SP500):
        if i % 100 == 0:
            print(f'    [{i:>3}/{len(SP500)}] candidates: {len(candidates)}')
        result = score_ticker(ticker, spy_returns)
        if result:
            candidates.append(result)

    print(f'\n    Raw candidates: {len(candidates)}')

    qualified = [c for c in candidates if c['score'] >= MIN_SCORE]
    print(f'    Score >= {MIN_SCORE}: {len(qualified)}')

    if not qualified:
        print('    No name cleared the score gate this week.')
        top = []
    else:
        # Fundamentals are only needed for the names that can actually be picked.
        pre_select = sorted(qualified, key=lambda x: x['score'], reverse=True)[:25]
        print(f'\n[3] Enriching top {len(pre_select)} candidates with fundamentals...')
        enriched = [enrich_candidate(c) for c in pre_select]
        top = select_top_n(enriched, TOP_N)

    print('\n  TOP CANDIDATES (pre-breakout profile):')
    for c in top:
        print(f"    {c['ticker']:6} | Score {c['score']:5} | "
              f"6M RS {c.get('rs_6m',0):+.1f}% | "
              f"MA spread {c.get('ma_spread',0):+.1f}% | "
              f"RSI {c['rsi']} | ATR cmp {c.get('atr_compression',1):.2f} | "
              f"Stop ${c['stop']} | Target ${c['target']} | {c.get('sector','')}")
        print(f"           {format_atr_risk_line(c)}")

    # Check open positions for exits
    print('\n[4] Checking open positions...')
    positions  = load_positions()
    exits, still_open = check_exits(positions) if positions else ([], [])

    if exits:
        print(f'    EXIT ALERTS: {len(exits)}')
        for e in exits:
            print(f"    {e['ticker']} → {e['exit_reason']} at ${e.get('exit_price','?')} ({e.get('pnl_pct','?')}%)")
        # Update positions file — keep still_open only
        save_positions(still_open)
    else:
        print('    No exits triggered.')

    # Write snapshot
    if not args.no_snapshot:
        write_snapshot(top, exits, still_open)

    # Send email
    if args.email:
        html = build_html(top, exits, still_open)
        send_email(html, len(top), len(exits))

    print(f'\n{"=" * 58}')
    print(f'  Done. {len(top)} candidates, {len(exits)} exits, {len(still_open)} open.')
    print(f'{"=" * 58}\n')

if __name__ == '__main__':
    main()
