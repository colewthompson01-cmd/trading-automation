#!/usr/bin/env python3
"""
orb_scanner.py — pre-market alert for a next-Friday call.

This does not place orders. It emails at most one call idea, and only when
the New York clock is between 8:45 and 9:25 AM on a full NYSE session.

GitHub often starts the scheduled job hours early or hours late. main()
waits until 8:45 AM ET when it woke up early, then scans. A date marker
stops a second run from emailing again the same day. run() itself does
not wait, so a direct call before 8:45 still sends nothing.

The entry is not the premarket price. The email tells you to mark the
9:30–9:45 AM ET high and low, buy only on a break of that high, and stop
at that low, with a flat exit at 11:00 AM ET.

Expiration rule: the nearest listed Friday that is at least two NYSE
sessions after today. Same-day and next-session expirations are not used.
Thursday does not buy Friday. A holiday Friday is skipped.

Strike rule: the call closest to 0.40 delta, staying inside 0.30–0.50.
If Yahoo's implied volatility cannot support a delta, the strike closest
to the premarket price (from 1% in the money to 2% out). Among strikes
that pass the quote filters, the one closest to that target which still
fits the dollar cap is the one shown.

Sizing: equity is treated as $15,000. Max loss is 1% ($150), and that loss
is the full debit because a long call can expire worthless. The debit also
has to fit in $2,000 of cash. One name per day.

This is not a tested edge. There is no options backtest behind the levels
above. The daily gap study in backtest_swing.py does not support buying
these gaps. See REPORT.md.
"""

import math
import os
import smtplib
import sys
from datetime import date, datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import yfinance as yf

from scanner_time import marker_matches_date, wait_until_local

ET = ZoneInfo("America/New_York")

EMAIL_TO = "cole.w.thompson.01@gmail.com"
EMAIL_FROM = "cole.w.thompson.01@gmail.com"
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "")

# Dollar limits. Max loss is the whole debit, not a stop that may not fill.
ACCOUNT_EQUITY = 15_000
RISK_DOLLARS = 150          # 1% of $15,000
CASH_CAP = 2_000
RISK_CENTS = RISK_DOLLARS * 100
CASH_CENTS = CASH_CAP * 100

MIN_GAP_PCT = 3.0           # descriptive filter, not a tested edge
MAX_GAP_PCT = 12.0          # skip if gapped too far (chasing risk)
MIN_PREMARKET_SHARES = 50_000
PREMARKET_MAX_AGE = timedelta(minutes=30)
EARNINGS_BUFFER_DAYS = 5

MIN_OI = 100
MAX_SPREAD_PCT = 0.10       # reject spreads over 10% of the midpoint

TARGET_DELTA = 0.40
MIN_DELTA = 0.30
MAX_DELTA = 0.50
MIN_TRADING_DAYS_OUT = 2
RISK_FREE = 0.04

# Prior close must sit in this band or the day is a no-trade.
# That band was claimed as a sweet spot. On a broad universe it was not.
VIX_MIN = 15.0
VIX_MAX = 25.0

# Full NYSE closures and 1:00 PM ET early closes, from the XNYS calendar,
# through the last session that calendar published (2027-12-03). A later
# date is skipped. Guessing that an unknown date is a normal session is
# how a holiday scan happens.
CALENDAR_START = date(2026, 1, 1)
CALENDAR_THROUGH = date(2027, 12, 3)

NYSE_HOLIDAYS = {
    date(2026, 1, 1),
    date(2026, 1, 19),
    date(2026, 2, 16),
    date(2026, 4, 3),
    date(2026, 5, 25),
    date(2026, 6, 19),
    date(2026, 7, 3),
    date(2026, 9, 7),
    date(2026, 11, 26),
    date(2026, 12, 25),
    date(2027, 1, 1),
    date(2027, 1, 18),
    date(2027, 2, 15),
    date(2027, 3, 26),
    date(2027, 5, 31),
    date(2027, 6, 18),
    date(2027, 7, 5),
    date(2027, 9, 6),
    date(2027, 11, 25),
}

NYSE_HALF_DAYS = {
    date(2026, 11, 27),   # day after Thanksgiving, 13:00 ET
    date(2026, 12, 24),   # Christmas Eve, 13:00 ET
    date(2027, 11, 26),   # day after Thanksgiving, 13:00 ET
}

# These five names were kept after a small in-sample options approximation
# looked better than the mega-caps that were dropped. A broad daily test
# does not support that selection. See REPORT.md.
WATCHLIST = {
    "ARM": "Arm Holdings",
    "COIN": "Coinbase",
    "AMD": "AMD",
    "MSTR": "MicroStrategy",
    "HOOD": "Robinhood",
}

OR_PLAN = (
    "Do not buy at the open. At 9:45 AM ET, mark the high and the low of "
    "9:30–9:45 AM ET. Enter only if the stock trades above that high. "
    "Stop if it trades below that low. Exit by 11:00 AM ET either way. "
    "The premarket price is a reference, not an entry."
)


def as_et(now):
    """Timezone-aware New York time. A naive clock is treated as ET."""
    if now.tzinfo is None:
        return now.replace(tzinfo=ET)
    return now.astimezone(ET)


def marker_file():
    return Path(__file__).resolve().with_name("orb_sent_on.txt")


def alert_already_sent(today, path):
    return marker_matches_date(path, today)


def record_alert_sent(today, path):
    Path(path).write_text(today.isoformat() + "\n", encoding="utf-8")


def wait_until_window(now, sleep=None, clock=None):
    """Block until 8:45 AM ET. A start past the wait cap comes back unchanged."""
    return wait_until_local(now, 8, 45, ET, sleep=sleep, clock=clock)


def window_status(now):
    """too_early, ok, or too_late. The ok window is 8:45–9:25 AM ET inclusive."""
    local = as_et(now)
    start = local.replace(hour=8, minute=45, second=0, microsecond=0)
    end = local.replace(hour=9, minute=25, second=0, microsecond=0)
    if local < start:
        return "too_early"
    if local > end:
        return "too_late"
    return "ok"


def session_status(day):
    """open, closed_weekend, holiday, half_day, or unknown_calendar."""
    if day.weekday() >= 5:
        return "closed_weekend"
    if day < CALENDAR_START or day > CALENDAR_THROUGH:
        return "unknown_calendar"
    if day in NYSE_HOLIDAYS:
        return "holiday"
    if day in NYSE_HALF_DAYS:
        return "half_day"
    return "open"


def trading_sessions_until(today, expiry, holidays=None):
    """NYSE sessions strictly after today and on or before expiry.

    Weekends and full holidays do not count. Half-days do: the market is
    open, just for a shorter session. The expiration picker uses this so
    Thursday does not select Friday (one session) and a holiday Friday is
    not treated as a session.
    """
    hols = NYSE_HOLIDAYS if holidays is None else holidays
    if expiry <= today:
        return 0
    count = 0
    day = today + timedelta(days=1)
    while day <= expiry:
        if day.weekday() < 5 and day not in hols:
            count += 1
        day += timedelta(days=1)
    return count


def pick_expiration(expirations, today, holidays=None):
    """Nearest listed Friday at least two trading sessions after today.

    Returns the YYYY-MM-DD string, or None. Monday and Wednesday listings
    are ignored so every name uses the same Friday-weekly rule. A Friday
    the market is closed is not an expiration. Dates past the published
    calendar are ignored when the default holiday set is in use, because
    those Fridays have not been checked.
    """
    hols = NYSE_HOLIDAYS if holidays is None else holidays
    use_bound = holidays is None
    chosen = None
    for raw in expirations:
        try:
            expiry = datetime.strptime(str(raw), "%Y-%m-%d").date()
        except ValueError:
            continue
        if expiry.weekday() != 4:
            continue
        if expiry in hols:
            continue
        if use_bound and expiry > CALENDAR_THROUGH:
            continue
        if trading_sessions_until(today, expiry, hols) < MIN_TRADING_DAYS_OUT:
            continue
        if chosen is None or expiry < chosen:
            chosen = expiry
    return chosen.isoformat() if chosen else None


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def call_delta(spot, strike, iv, calendar_days, rate=RISK_FREE):
    """Black-Scholes call delta. None when IV cannot support one.

    Yahoo sometimes returns an IV of essentially zero on a premarket chain.
    Those values are rejected. Delta is an estimate for ranking strikes,
    not the delta Fidelity shows.
    """
    try:
        spot = float(spot)
        strike = float(strike)
        iv = float(iv)
        calendar_days = int(calendar_days)
    except (TypeError, ValueError):
        return None
    if spot <= 0 or strike <= 0 or calendar_days < 1:
        return None
    if iv < 0.05 or iv > 3.0 or math.isnan(iv):
        return None
    t = calendar_days / 365.0
    vol_sqrt = iv * math.sqrt(t)
    if vol_sqrt <= 0:
        return None
    d1 = (math.log(spot / strike) + (rate + 0.5 * iv * iv) * t) / vol_sqrt
    return _norm_cdf(d1)


def _f(value, default=None):
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def quote_failure(row):
    """None when the call quote is tradable. Otherwise a short reason."""
    bid = _f(row.get("bid"), 0.0)
    ask = _f(row.get("ask"), 0.0)
    oi_raw = row.get("openInterest", row.get("oi"))
    oi = _f(oi_raw, None)
    if bid <= 0 or ask <= 0:
        return "option bid/ask is blank (a zero bid is rejected)"
    if ask < bid:
        return "option quote is crossed"
    mid = (ask + bid) / 2.0
    spread = (ask - bid) / mid
    if spread > MAX_SPREAD_PCT:
        return f"option spread is {spread:.0%} of the midpoint, over 10%"
    if oi is None or oi < MIN_OI:
        shown = 0 if oi is None else int(oi)
        return f"open interest {shown} is below {MIN_OI}"
    return None


def contract_cents(ask):
    """Dollar premium of one contract, in cents."""
    ask = _f(ask, None)
    if ask is None or ask <= 0:
        return None
    return int(round(ask * 100 * 100))


def size_trade(ask):
    """Contracts whose full debit is within $150 and within $2,000.

    Max loss equals the debit. A long call can go to zero, and nothing in
    this program will sell it.
    """
    cents = contract_cents(ask)
    if cents is None:
        return {
            "contracts": 0,
            "debit": 0.0,
            "max_loss": 0.0,
            "reason": "option ask is not a usable premium",
        }
    by_risk = RISK_CENTS // cents
    by_cash = CASH_CENTS // cents
    contracts = int(min(by_risk, by_cash))
    one = cents / 100.0
    if contracts < 1:
        return {
            "contracts": 0,
            "debit": one,
            "max_loss": one,
            "reason": (
                f"one contract costs ${one:.2f}. "
                f"Max loss is ${RISK_DOLLARS:.0f} (1% of ${ACCOUNT_EQUITY:,.0f}) "
                f"and the debit must also fit in ${CASH_CAP:,.0f} of cash."
            ),
        }
    debit = contracts * one
    return {
        "contracts": contracts,
        "debit": debit,
        "max_loss": debit,
        "reason": None,
    }


def select_call(records, spot, expiration, today):
    """Pick a call by delta (else moneyness), then keep it only if it fits.

    Liquidity failures are skipped inside the band. A strike that is liquid
    but costs more than the cap does not force a far-out strike: the search
    stays inside 0.30–0.50 delta, or inside the narrow moneyness band.
    The first strike that fits, in closest-to-target order, is the one used.
    """
    expiry = expiration if isinstance(expiration, date) else date.fromisoformat(expiration)
    calendar_days = max((expiry - today).days, 1)
    prepared = []
    for row in records:
        strike = _f(row.get("strike"), None)
        if strike is None:
            continue
        iv = _f(row.get("impliedVolatility"), None)
        delta = call_delta(spot, strike, iv, calendar_days)
        prepared.append({
            "strike": strike,
            "bid": _f(row.get("bid"), 0.0),
            "ask": _f(row.get("ask"), 0.0),
            "openInterest": int(_f(row.get("openInterest", row.get("oi")), 0) or 0),
            "impliedVolatility": iv,
            "delta": delta,
        })
    if not prepared:
        return None, "options chain is empty"

    band = [r for r in prepared if r["delta"] is not None and MIN_DELTA <= r["delta"] <= MAX_DELTA]
    if band:
        band.sort(key=lambda r: (abs(r["delta"] - TARGET_DELTA), r["strike"]))
        basis = "delta"
        ordered = band
    else:
        low = spot * 0.99
        high = spot * 1.02
        near = [r for r in prepared if low <= r["strike"] <= high]
        if not near:
            return None, "no call near 0.40 delta or the premarket price"
        near.sort(key=lambda r: (abs(r["strike"] - spot), r["strike"]))
        basis = "moneyness"
        ordered = near

    first_liq = None
    first_size = None
    for row in ordered:
        liq = quote_failure(row)
        if liq:
            if first_liq is None:
                first_liq = liq
            continue
        sized = size_trade(row["ask"])
        if sized["contracts"] < 1:
            if first_size is None:
                first_size = sized["reason"]
            continue
        mid = (row["ask"] + row["bid"]) / 2.0
        spread = (row["ask"] - row["bid"]) / mid
        chosen = dict(row)
        chosen.update(sized)
        chosen["basis"] = basis
        chosen["spread_pct"] = spread
        chosen["expiration"] = expiry.isoformat()
        return chosen, None
    if first_size:
        return None, first_size
    return None, first_liq or "no call passed the quote filters"


def _quote_time(raw):
    try:
        ts = float(raw)
    except (TypeError, ValueError):
        return None
    if ts > 10**12:
        ts = ts / 1000.0
    if ts <= 0:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(ET)


def parse_premarket(info, now):
    """Gap from the premarket price only. The regular-session price is ignored."""
    if not isinstance(info, dict):
        return None, "quote missing"
    raw_px = info.get("preMarketPrice")
    price = _f(raw_px, None)
    if price is None or price <= 0:
        return None, "no pre-market price (the live price is not used)"
    prev = _f(info.get("regularMarketPreviousClose"), None)
    if prev is None or prev <= 0:
        prev = _f(info.get("previousClose"), None)
    if prev is None or prev <= 0:
        return None, "previous close is missing"
    quote_at = _quote_time(info.get("preMarketTime"))
    if quote_at is None:
        return None, "pre-market price has no timestamp"
    local = as_et(now)
    if quote_at.date() != local.date():
        return None, "pre-market price is from an earlier session"
    premarket_open = local.replace(hour=4, minute=0, second=0, microsecond=0)
    if quote_at < premarket_open:
        return None, "pre-market timestamp is before 4:00 AM ET"
    if quote_at > local + timedelta(minutes=2):
        return None, "pre-market timestamp is ahead of the clock"
    age = local - quote_at
    if age > PREMARKET_MAX_AGE:
        minutes = int(age.total_seconds() // 60)
        return None, f"pre-market price is stale ({minutes} minutes old)"
    gap = (price - prev) / prev * 100.0
    return {
        "price": price,
        "prev_close": prev,
        "gap_pct": gap,
        "quote_time": quote_at,
    }, None


def check_volume(info):
    """Absolute premarket share floor. Missing volume is not a pass.

    The old ratio versus full-day average volume printed 0.00x and still
    passed, including when the field was empty. This check uses shares.
    """
    if not isinstance(info, dict) or "preMarketVolume" not in info or info.get("preMarketVolume") is None:
        return None, "pre-market volume is missing"
    vol = _f(info.get("preMarketVolume"), None)
    if vol is None:
        return None, "pre-market volume is missing"
    shares = int(vol)
    if shares < MIN_PREMARKET_SHARES:
        return None, (
            f"pre-market volume is {shares:,} shares, below {MIN_PREMARKET_SHARES:,}"
        )
    return shares, None


def gap_failure(gap_pct):
    abs_gap = abs(gap_pct)
    if abs_gap < MIN_GAP_PCT:
        return f"gap {gap_pct:+.1f}% is below {MIN_GAP_PCT:.0f}%"
    if abs_gap > MAX_GAP_PCT:
        return f"gap {gap_pct:+.1f}% is above {MAX_GAP_PCT:.0f}%"
    if gap_pct <= 0:
        return f"gap {gap_pct:+.1f}% is down; this alert only buys calls"
    return None


def earnings_note(info, now):
    """(ok, note). A missing earnings date does not block, and it is not called clear."""
    local = as_et(now).date()
    found = False
    for key in ("earningsTimestampStart", "earningsTimestamp"):
        raw = info.get(key) if isinstance(info, dict) else None
        if not raw:
            continue
        found = True
        try:
            earn_day = datetime.fromtimestamp(int(raw), tz=ET).date()
        except (TypeError, ValueError, OSError):
            continue
        days_away = (earn_day - local).days
        if -1 <= days_away <= EARNINGS_BUFFER_DAYS:
            when = "today" if days_away == 0 else (
                f"in {days_away} calendar days" if days_away > 0 else "yesterday"
            )
            return False, f"earnings {when}"
    if not found:
        return True, "earnings date not on the quote"
    return True, f"no earnings inside {EARNINGS_BUFFER_DAYS} calendar days"


def vix_decision(frame, today):
    """Prior completed session only. Today's partial bar is ignored.

    Returns (value, reason). reason is set when the day should not trade.
    A missing close is a no-trade. The 15–25 band is still required.
    It was claimed as a sweet spot; on a broad universe it was not.
    """
    if frame is None or len(frame) == 0:
        return None, "VIX history is missing, so there is no trade"
    prior = []
    for ts, row in frame.iterrows():
        if hasattr(ts, "tzinfo") and ts.tzinfo is not None:
            day = ts.tz_convert(ET).date()
        else:
            day = ts.date() if hasattr(ts, "date") else ts
        val = _f(row["Close"] if "Close" in row else row.get("close"), None)
        if val is None:
            continue
        if day < today:
            prior.append(val)
    if not prior:
        return None, "no completed VIX close before today, so there is no trade"
    val = prior[-1]
    if val < VIX_MIN:
        return val, f"VIX {val:.1f} is below {VIX_MIN:.0f}, so there is no trade"
    if val > VIX_MAX:
        return val, f"VIX {val:.1f} is above {VIX_MAX:.0f}, so there is no trade"
    return val, None


def records_from_calls(frame):
    if frame is None or len(frame) == 0:
        return []
    rows = []
    for _, row in frame.iterrows():
        rows.append({
            "strike": row.get("strike"),
            "bid": row.get("bid"),
            "ask": row.get("ask"),
            "openInterest": row.get("openInterest"),
            "impliedVolatility": row.get("impliedVolatility"),
        })
    return rows


def evaluate_ticker(ticker, name, info, expirations, calls, today, now):
    """One ticker. Returns (candidate or None, reason or None)."""
    quote, err = parse_premarket(info, now)
    if err:
        return None, err
    err = gap_failure(quote["gap_pct"])
    if err:
        return None, err
    shares, err = check_volume(info)
    if err:
        return None, err
    ok, note = earnings_note(info, now)
    if not ok:
        return None, note
    expiry = pick_expiration(expirations, today)
    if not expiry:
        return None, "no Friday expiration at least 2 trading days out"
    chosen, err = select_call(calls, quote["price"], expiry, today)
    if err:
        return None, err
    candidate = {
        "ticker": ticker,
        "name": name,
        "gap_pct": quote["gap_pct"],
        "pm_price": quote["price"],
        "prev_close": quote["prev_close"],
        "volume": shares,
        "earn_note": note,
        "expiration": chosen["expiration"],
        "strike": chosen["strike"],
        "delta": chosen["delta"],
        "basis": chosen["basis"],
        "bid": chosen["bid"],
        "ask": chosen["ask"],
        "spread_pct": chosen["spread_pct"],
        "oi": chosen["openInterest"],
        "contracts": chosen["contracts"],
        "debit": chosen["debit"],
        "max_loss": chosen["max_loss"],
    }
    return candidate, None


def pick_best(candidates):
    """One name: largest up gap, then tighter spread, then ticker."""
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda c: (-c["gap_pct"], c["spread_pct"], c["ticker"]),
    )[0]


def _money(amount):
    return f"${amount:,.2f}"


def _strike_line(trade):
    if trade["basis"] == "delta" and trade["delta"] is not None:
        how = f"{trade['delta']:.2f} delta (target 0.40, band 0.30–0.50)"
    else:
        how = "closest strike to the premarket price (implied volatility was not usable)"
    return (
        f"CALL ${trade['strike']:.2f} expiring {trade['expiration']} · {how}"
    )


def build_html(trade, held_back, skips, now, headline, detail):
    local = as_et(now)
    stamp = local.strftime("%A, %B %-d, %Y · %-I:%M %p ET")
    if trade:
        body = f"""
        <p style="font-size:15px;line-height:1.5">
          <b>{escape(trade['ticker'])}</b> {escape(trade['name'])}<br>
          Gap {trade['gap_pct']:+.1f}% · prev close ${trade['prev_close']:.2f}
          → premarket ${trade['pm_price']:.2f}<br>
          Premarket volume {trade['volume']:,} shares
          (floor {MIN_PREMARKET_SHARES:,})<br>
          {escape(_strike_line(trade))}<br>
          Expiration rule: the nearest Friday at least two NYSE sessions after today.
          Same-day and next-session expirations are not used.<br>
          Bid ${trade['bid']:.2f} · ask ${trade['ask']:.2f}
          · spread {trade['spread_pct']:.1%} of mid · OI {trade['oi']:,}<br>
          {escape(trade['earn_note'])}
        </p>
        <table style="border-collapse:collapse;font-size:14px">
          <tr><td style="padding:4px 12px 4px 0">Contracts</td>
              <td><b>{trade['contracts']}</b></td></tr>
          <tr><td style="padding:4px 12px 4px 0">Debit</td>
              <td><b>{_money(trade['debit'])}</b> (buy at the ask)</td></tr>
          <tr><td style="padding:4px 12px 4px 0">Max loss</td>
              <td><b>{_money(trade['max_loss'])}</b>
              of the ${RISK_DOLLARS:.0f} budget
              (1% of ${ACCOUNT_EQUITY:,.0f}). Cash cap ${CASH_CAP:,.0f}.</td></tr>
        </table>
        <div style="margin-top:16px;padding:12px;background:#eef5ff;border-left:3px solid #1a4d8f;
             font-size:14px;line-height:1.55">
          <b>Levels to watch.</b> {escape(OR_PLAN)}
          <br><br>
          Entry level: the high of 9:30–9:45 AM ET. It does not exist yet. Mark it at 9:45.
          <br>
          Stop level: the low of that same 15 minutes.
          <br>
          Time stop: 11:00 AM ET.
          <br>
          Reference only: previous close ${trade['prev_close']:.2f},
          premarket ${trade['pm_price']:.2f}.
        </div>
        <p style="font-size:13px;color:#444;line-height:1.5">
          One name today. Close the call by 11:00 AM ET. If it is still open
          at expiration, an in-the-money call is exercised into 100 shares.
          That stock position is larger than this account on the expensive names.
          This is an alert, not an order.
        </p>
        """
        if held_back:
            lines = "".join(
                f"<li>{escape(c['ticker'])} gap {c['gap_pct']:+.1f}% also passed and was not taken.</li>"
                for c in held_back
            )
            body += f"<ul style='font-size:13px;color:#444'>{lines}</ul>"
    else:
        body = f"<p style='font-size:15px'>{escape(detail)}</p>"

    if skips:
        items = "".join(
            f"<li><b>{escape(ticker)}</b> — {escape(reason)}</li>"
            for ticker, reason in skips
        )
        body += (
            "<div style='margin-top:12px;font-size:13px;color:#555'>"
            "<b>Skipped</b><ul>" + items + "</ul></div>"
        )

    return f"""<!DOCTYPE html>
<html><body style="margin:0;padding:20px;font-family:Arial,sans-serif;background:#f5f5f5">
<div style="max-width:720px;margin:0 auto;background:white;border-radius:8px;padding:20px 24px">
  <div style="font-size:12px;color:#666">PRE-MARKET ALERT · NOT AN ORDER</div>
  <h2 style="margin:6px 0 4px">{escape(headline)}</h2>
  <div style="font-size:13px;color:#666">{escape(stamp)}</div>
  {body}
  <div style="margin-top:16px;padding:12px;background:#fff8e1;border-left:3px solid #c88000;
       border-radius:4px;font-size:12px;color:#555;line-height:1.6">
    <b>Not a tested edge.</b> There is no options backtest behind this alert.
    A broad test of 3–12% up gaps, open to close, was positive in 2018–2022 and
    negative in 2023–2026. Requiring a prior VIX between 15 and 25 did not fix that.
    Details are in REPORT.md. This message does not place an order.
  </div>
</div>
</body></html>"""


def load_info(ticker):
    return yf.Ticker(ticker).info or {}


def load_expirations(ticker):
    try:
        return list(yf.Ticker(ticker).options)
    except Exception:
        return []


def load_calls(ticker, expiry):
    frame = yf.Ticker(ticker).option_chain(expiry).calls
    return records_from_calls(frame)


def load_prior_vix(today):
    try:
        frame = yf.Ticker("^VIX").history(period="10d", interval="1d")
    except Exception as exc:
        return None, f"VIX lookup failed ({type(exc).__name__}), so there is no trade"
    return vix_decision(frame, today)


def send_email(html, subject):
    if not GMAIL_APP_PASSWORD:
        print("[email] GMAIL_APP_PASSWORD not set — skipping email.")
        return False
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO
    msg.attach(MIMEText(html, "html"))
    stage = "connect"
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            stage = "login"
            server.login(EMAIL_FROM, GMAIL_APP_PASSWORD)
            stage = "send"
            server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
    except OSError as exc:
        sys.stdout.flush()
        print(
            f"[email] Gmail SMTP {stage} failed for {EMAIL_FROM} -> {EMAIL_TO}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
    print(f"[email] Sent to {EMAIL_TO}: {subject}")
    return True


def run(now=None, *, send=False, mailer=None, info_for=None, expirations_for=None,
        calls_for=None, vix_for=None):
    """Scan once. Returns a result dict and optionally sends one email.

    A holiday, half-day, weekend, or unknown date emails that reason and does
    not fetch quotes, whatever the clock says. On a full session, before
    8:45 AM ET this does not email. The scheduled entry point waits until
    8:45 first; a direct call does not. After 9:25 AM ET the scan stops and
    does email, so a late Actions run is visible and does not describe the
    live price as a gap.
    """
    now = as_et(now or datetime.now(ET))
    today = now.date()
    info_for = info_for or load_info
    expirations_for = expirations_for or load_expirations
    calls_for = calls_for or load_calls
    vix_for = vix_for or load_prior_vix
    mailer = mailer or send_email

    def finish(status, headline, detail, trade=None, held=None, skips=None, notify=True):
        skips = skips or []
        held = held or []
        html = build_html(trade, held, skips, now, headline, detail) if notify else None
        subject = headline
        emailed = False
        if notify and send:
            emailed = bool(mailer(html, subject))
        if trade:
            print(
                f"  TRADE {trade['ticker']} gap {trade['gap_pct']:+.1f}% "
                f"{trade['contracts']}x ${trade['strike']:.2f} "
                f"debit {_money(trade['debit'])} max loss {_money(trade['max_loss'])}"
            )
        else:
            print(f"  {status}: {detail}")
        for ticker, reason in skips:
            print(f"    {ticker:6} SKIP — {reason}")
        return {
            "status": status,
            "headline": headline,
            "detail": detail,
            "html": html,
            "subject": subject if notify else None,
            "emailed": emailed,
            "trade": trade,
            "held_back": held,
            "skips": skips,
        }

    print(f"ORB scanner {now.strftime('%Y-%m-%d %H:%M ET')}")
    # Closed sessions are decided before the clock. An early holiday job can
    # say so immediately instead of waiting until 8:45 or, after 9:25, sending
    # the "scan stopped" note for a day that was never going to trade.
    session = session_status(today)
    if session == "holiday":
        return finish(
            "holiday",
            "ORB: market holiday, no trade",
            f"{today.isoformat()} is a full NYSE holiday.",
        )
    if session == "half_day":
        return finish(
            "half_day",
            "ORB: half-day, no trade",
            f"{today.isoformat()} is an early close (1:00 PM ET). This scan does not run on half-days.",
        )
    if session == "closed_weekend":
        return finish(
            "closed_weekend",
            "ORB: market closed, no trade",
            f"{today.isoformat()} is a weekend.",
        )
    if session == "unknown_calendar":
        return finish(
            "unknown_calendar",
            "ORB: market calendar does not cover this date, no trade",
            (
                f"{today.isoformat()} is outside the NYSE calendar loaded through "
                f"{CALENDAR_THROUGH.isoformat()}. The scan stops instead of assuming a normal session."
            ),
        )

    window = window_status(now)
    if window == "too_early":
        print("  before 8:45 AM ET — no email")
        return finish(
            "too_early",
            "ORB: before the scan window",
            "The scan window is 8:45–9:25 AM ET.",
            notify=False,
        )
    if window == "too_late":
        return finish(
            "too_late",
            "ORB: scan stopped after 9:25 AM ET",
            "No trade. A price after 9:25 AM ET is not a premarket gap, and this alert will not use it.",
        )

    vix_val, vix_err = vix_for(today)
    if vix_err:
        return finish("vix", "ORB: no trade, VIX filter", vix_err)

    candidates = []
    skips = []
    for ticker, name in WATCHLIST.items():
        try:
            info = info_for(ticker)
            quote, err = parse_premarket(info, now)
            if err:
                skips.append((ticker, err))
                continue
            err = gap_failure(quote["gap_pct"])
            if err:
                skips.append((ticker, err))
                continue
            _, vol_err = check_volume(info)
            if vol_err:
                skips.append((ticker, vol_err))
                continue
            ok, note = earnings_note(info, now)
            if not ok:
                skips.append((ticker, note))
                continue
            expirations = expirations_for(ticker)
            expiry = pick_expiration(expirations, today)
            if not expiry:
                skips.append((ticker, "no Friday expiration at least 2 trading days out"))
                continue
            calls = calls_for(ticker, expiry)
            candidate, err = evaluate_ticker(
                ticker, name, info, expirations, calls, today, now
            )
            if err or candidate is None:
                skips.append((ticker, err or "no trade"))
                continue
            candidates.append(candidate)
        except Exception as exc:
            skips.append((ticker, f"data error ({type(exc).__name__})"))

    best = pick_best(candidates)
    held = [c for c in candidates if best and c["ticker"] != best["ticker"]]
    if best is None:
        return finish(
            "no_trade",
            "ORB: no trade today",
            f"VIX {vix_val:.1f} is inside {VIX_MIN:.0f}–{VIX_MAX:.0f}. No name fit the gap, quote, and $150 max-loss rules.",
            skips=skips,
        )
    return finish(
        "trade",
        (
            f"ORB: {best['ticker']} {best['contracts']} contract"
            f"{'s' if best['contracts'] != 1 else ''}, "
            f"max loss {_money(best['max_loss'])}"
        ),
        "",
        trade=best,
        held=held,
        skips=skips,
    )


def _already_sent_result(today):
    detail = f"An alert for {today.isoformat()} was already sent."
    print(f"  already_sent: {detail}")
    return {
        "status": "already_sent",
        "headline": "ORB: alert already sent today",
        "detail": detail,
        "html": None,
        "subject": None,
        "emailed": False,
        "trade": None,
        "held_back": [],
        "skips": [],
    }


def run_scheduled(now=None, *, send=False, sleep=None, clock=None, marker_path=None,
                  **run_kwargs):
    """Wait until the scan window when needed, then scan once per New York day.

    A holiday, half-day, weekend, or unknown date does not wait: that email
    goes out as soon as the job starts, and the marker keeps the later crons
    quiet. A start more than a few hours early does not wait either.
    """
    now = as_et(now or datetime.now(ET))
    path = Path(marker_path) if marker_path is not None else marker_file()
    if alert_already_sent(now.date(), path):
        return _already_sent_result(now.date())
    if session_status(now.date()) == "open" and window_status(now) == "too_early":
        now = wait_until_window(now, sleep=sleep, clock=clock)
        if alert_already_sent(now.date(), path):
            return _already_sent_result(now.date())
    result = run(now=now, send=send, **run_kwargs)
    if result.get("emailed"):
        record_alert_sent(as_et(now).date(), path)
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    send = "--email" in argv
    run_scheduled(send=send)


if __name__ == "__main__":
    main()
