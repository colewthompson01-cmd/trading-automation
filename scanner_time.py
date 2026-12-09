"""America/Chicago clock and GO-email helpers for the UTC GitHub Actions runners.

User-facing times are labeled CT, so they have to be Central time (DST-aware),
not the runner clock. Naive datetimes are treated as UTC, which is what
datetime.now() returns on those runners.
"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

CT = ZoneInfo("America/Chicago")


def as_ct(when=None):
    """Return an aware America/Chicago datetime."""
    if when is None:
        return datetime.now(CT)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(CT)


def now_ct():
    return as_ct()


def ct_today(when=None):
    """Trading-day date in Chicago. Use this for 0DTE expiry and 'today' checks."""
    return as_ct(when).date()


def format_ct(when=None, fmt="%I:%M %p CT"):
    return as_ct(when).strftime(fmt)


def is_go_signal(go_nogo):
    """True for every GO variant: plain GO, Super Filter, and GO plus warning flags.

    The email body already uses this prefix. An exact match misses
    'GO ⭐ SUPER FILTER' and 'GO ⚠️ …'.
    """
    return str(go_nogo or "").startswith("GO")


def go_signals(results):
    """0DTE rows the email should count as GO, highest conviction first."""
    selected = [
        r for r in results
        if r.get("has_0dte") and is_go_signal(r.get("go_nogo"))
    ]
    selected.sort(key=lambda r: r.get("conviction") or 0, reverse=True)
    return selected


def build_email_subject(results, when=None):
    picked = go_signals(results)
    summary = (
        ", ".join(f"{r['ticker']} {r['direction']}" for r in picked)
        if picked else "No GO signals"
    )
    stamp = format_ct(when, "%a %b %d %I:%M %p CT")
    return f"\U0001f3af 0DTE Scanner — {summary} — {stamp}"
