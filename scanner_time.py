"""America/Chicago clock and GO-email helpers for the UTC GitHub Actions runners.

User-facing times are labeled CT, so they have to be Central time (DST-aware),
not the runner clock. Naive datetimes are treated as UTC, which is what
datetime.now() returns on those runners.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

CT = ZoneInfo("America/Chicago")

# A scheduled job that starts this long before its clock time is too early to
# hold a runner. The planned crons are inside this cap; a midnight manual run
# is not. 5h15m still fits in a 6-hour Actions job after checkout and install.
MAX_WAIT_SECONDS = 5 * 3600 + 15 * 60
WAIT_CHUNK_SECONDS = 600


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


def wait_until_local(now, hour, minute, zone, sleep=None, clock=None,
                     chunk=WAIT_CHUNK_SECONDS, max_wait=MAX_WAIT_SECONDS, log=print):
    """Sleep until hour:minute in zone. Return the clock to scan with.

    A start that is already at or past that time returns immediately.
    A start more than max_wait seconds early also returns immediately, so a
    runner is not held until the job timeout. Sleep is split into chunks so
    the Actions log shows the job is still waiting.
    """
    if sleep is None:
        sleep = time.sleep
    if now is None:
        now = datetime.now(zone)
    local = now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone)
    target = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if local >= target:
        return local
    remaining = (target - local).total_seconds()
    if remaining > max_wait:
        log(
            f"  {int(remaining)}s until {hour:02d}:{minute:02d} {local.tzname()} "
            f"is past the {int(max_wait)}s wait cap; not holding the runner"
        )
        return local
    log(
        f"  Early start {local.strftime('%H:%M')} {local.tzname()}; "
        f"waiting until {hour:02d}:{minute:02d}"
    )
    left = remaining
    while left > 0:
        step = min(float(chunk), left)
        log(f"  {int(left)}s left")
        sleep(step)
        left -= step
    if clock is None:
        woken = datetime.now(zone)
    else:
        woken = clock()
    if woken.tzinfo is None:
        woken = woken.replace(tzinfo=zone)
    else:
        woken = woken.astimezone(zone)
    return woken if woken >= target else target


def marker_matches_date(path, day):
    """True when path contains exactly that ISO date. Missing file is false."""
    path = Path(path)
    if not path.is_file():
        return False
    return path.read_text(encoding="utf-8").strip() == day.isoformat()


def normalize_slot(slot):
    """'8:45' and '08:45' both become '08:45'. None when it is not a clock time."""
    if slot is None:
        return None
    parts = str(slot).strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour = int(parts[0])
        minute = int(parts[1])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return f"{hour:02d}:{minute:02d}"


def slot_marker_path():
    return Path(__file__).resolve().with_name("0dte_sent_slots.txt")


def _slot_lines(path):
    path = Path(path)
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def slot_already_sent(slot, day, path):
    normalized = normalize_slot(slot)
    if normalized is None:
        return False
    return f"{day.isoformat()} {normalized}" in _slot_lines(path)


def record_slot(slot, day, path):
    normalized = normalize_slot(slot)
    if normalized is None:
        raise ValueError(f"bad slot {slot!r}")
    path = Path(path)
    lines = _slot_lines(path)
    lines.add(f"{day.isoformat()} {normalized}")
    path.write_text("".join(f"{line}\n" for line in sorted(lines)), encoding="utf-8")


def scheduled_slot_should_run(slot=None, day=None, path=None):
    """False when this Chicago slot already emailed today. Empty SCAN_AT runs."""
    raw = os.environ.get("SCAN_AT", "") if slot is None else slot
    normalized = normalize_slot(raw)
    if normalized is None:
        return True
    if day is None:
        day = ct_today()
    if path is None:
        path = slot_marker_path()
    return not slot_already_sent(normalized, day, path)


def prepare_scheduled_slot(now=None, sleep=None, clock=None, path=None,
                           max_wait=MAX_WAIT_SECONDS):
    """Wait for SCAN_AT, or report skip / too_early. None means there is no slot.

    Scheduled workflows set SCAN_AT to 08:45 or 09:30. A local run leaves it
    unset and scans immediately, which is the old behavior.
    """
    raw = os.environ.get("SCAN_AT", "").strip()
    if not raw:
        return None
    slot = normalize_slot(raw)
    if slot is None:
        raise ValueError(f"SCAN_AT must be HH:MM, got {raw!r}")
    path = Path(path) if path is not None else slot_marker_path()
    current = as_ct(now)
    if slot_already_sent(slot, current.date(), path):
        return "skip"
    hour, minute = int(slot[:2]), int(slot[3:])
    woken = wait_until_local(
        current, hour, minute, CT,
        sleep=sleep, clock=clock, max_wait=max_wait,
    )
    target = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if woken < target:
        return "too_early"
    return slot


def record_scheduled_slot(day=None, path=None):
    """Remember that today's SCAN_AT slot emailed. No-op when SCAN_AT is unset."""
    slot = normalize_slot(os.environ.get("SCAN_AT", ""))
    if slot is None:
        return False
    if day is None:
        day = ct_today()
    if path is None:
        path = slot_marker_path()
    record_slot(slot, day, path)
    return True


def union_slot_lines(*texts):
    """Merge sentinel lines. Blank lines are dropped. Order is sorted."""
    lines = set()
    for text in texts:
        for line in (text or "").splitlines():
            cleaned = line.strip()
            if cleaned:
                lines.add(cleaned)
    if not lines:
        return ""
    return "".join(f"{line}\n" for line in sorted(lines))


def _generated_at(text):
    if not text or not str(text).strip():
        return None
    try:
        data = json.loads(text)
        raw = data.get("generated_at")
        if not isinstance(raw, str):
            return None
        parsed = datetime.fromisoformat(raw)
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=CT)
    return parsed


def prefer_newer_snapshot(local_text, remote_text):
    """Keep the snapshot with the later generated_at.

    The 8:45 job and the 9:30 job publish separately. A late 8:45 publish
    must not replace a 9:30 snapshot that is already on main.
    """
    local_at = _generated_at(local_text)
    remote_at = _generated_at(remote_text)
    if local_at is None and remote_at is None:
        return local_text or remote_text or ""
    if local_at is None:
        return remote_text
    if remote_at is None:
        return local_text
    if remote_at > local_at:
        return remote_text
    return local_text
