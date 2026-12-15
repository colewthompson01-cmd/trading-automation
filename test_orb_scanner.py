"""Mocked tests for the pre-market ORB alert. No network and no email."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import orb_scanner as orb

ET = ZoneInfo("America/New_York")
UTC = timezone.utc


def et(y, m, d, hh, mm, ss=0):
    return datetime(y, m, d, hh, mm, ss, tzinfo=ET)


def utc(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=UTC)


def test_dst_window_uses_new_york_clock():
    # Winter: 13:00 UTC is 8:00 AM ET (before the window), 14:00 UTC is 9:00 AM.
    assert orb.window_status(utc(2026, 12, 3, 13, 0)) == "too_early"
    assert orb.window_status(utc(2026, 12, 3, 13, 44)) == "too_early"
    assert orb.window_status(utc(2026, 12, 3, 13, 45)) == "ok"   # 8:45 EST
    assert orb.window_status(utc(2026, 12, 3, 14, 0)) == "ok"
    assert orb.window_status(utc(2026, 12, 3, 14, 25)) == "ok"   # 9:25 EST
    assert orb.window_status(utc(2026, 12, 3, 14, 26)) == "too_late"

    # Summer: 13:00 UTC is 9:00 AM ET, 14:00 UTC is 10:00 AM ET.
    assert orb.window_status(utc(2026, 7, 15, 13, 0)) == "ok"
    assert orb.window_status(utc(2026, 7, 15, 13, 25)) == "ok"   # 9:25 EDT
    assert orb.window_status(utc(2026, 7, 15, 13, 26)) == "too_late"
    assert orb.window_status(utc(2026, 7, 15, 14, 0)) == "too_late"


def test_holidays_and_half_days_and_unknown_dates():
    assert orb.session_status(date(2026, 11, 26)) == "holiday"       # Thanksgiving
    assert orb.session_status(date(2026, 7, 3)) == "holiday"         # July 4 observed
    assert orb.session_status(date(2026, 1, 1)) == "holiday"
    assert orb.session_status(date(2026, 11, 27)) == "half_day"      # Black Friday
    assert orb.session_status(date(2026, 12, 24)) == "half_day"
    assert orb.session_status(date(2026, 12, 3)) == "open"
    assert orb.session_status(date(2026, 12, 7)) == "open"           # an ordinary Monday
    assert orb.session_status(date(2026, 12, 5)) == "closed_weekend"
    assert orb.session_status(date(2028, 1, 3)) == "unknown_calendar"


def test_expiration_is_the_nearest_friday_two_sessions_out():
    # Wednesday: Thu + Fri = 2 sessions, so this Friday qualifies.
    assert orb.pick_expiration(
        ["2026-12-02", "2026-12-04", "2026-12-07", "2026-12-11"],
        date(2026, 12, 2),
    ) == "2026-12-04"
    # Thursday: Friday is one session. The old midnight comparison picked it.
    assert orb.pick_expiration(
        ["2026-12-03", "2026-12-04", "2026-12-11"],
        date(2026, 12, 3),
    ) == "2026-12-11"
    # Friday itself is never the expiration, even though it is listed.
    assert orb.pick_expiration(
        ["2026-12-04", "2026-12-11"],
        date(2026, 12, 4),
    ) == "2026-12-11"
    # Monday and Wednesday listings are not used.
    assert orb.pick_expiration(
        ["2026-12-07", "2026-12-09"],
        date(2026, 12, 2),
    ) is None
    # Good Friday 2026-04-03 is a holiday. From Thursday 4/2 the next Friday is 4/10.
    assert orb.pick_expiration(
        ["2026-04-03", "2026-04-10"],
        date(2026, 4, 2),
    ) == "2026-04-10"
    # Tuesday before Thanksgiving: Friday 11/27 is two sessions away (Wed + half-day Fri)
    # because Thursday is a holiday. That Friday is allowed.
    assert orb.trading_sessions_until(date(2026, 11, 24), date(2026, 11, 27)) == 2
    assert orb.pick_expiration(["2026-11-27", "2026-12-04"], date(2026, 11, 24)) == "2026-11-27"
    # Wednesday before Thanksgiving: Friday is only the half-day, one session.
    assert orb.trading_sessions_until(date(2026, 11, 25), date(2026, 11, 27)) == 1
    assert orb.pick_expiration(["2026-11-27", "2026-12-04"], date(2026, 11, 25)) == "2026-12-04"


def test_premarket_price_is_required_and_stale_quotes_fail():
    now = et(2026, 12, 2, 9, 0)
    fresh = {
        "preMarketPrice": 110.0,
        "preMarketTime": int((now - timedelta(minutes=5)).timestamp()),
        "regularMarketPreviousClose": 100.0,
        "currentPrice": 180.0,
    }
    quote, err = orb.parse_premarket(fresh, now)
    assert err is None
    assert quote["price"] == 110.0
    assert quote["gap_pct"] == pytest.approx(10.0)

    only_live = {
        "currentPrice": 110.0,
        "regularMarketPrice": 110.0,
        "regularMarketPreviousClose": 100.0,
    }
    quote, err = orb.parse_premarket(only_live, now)
    assert quote is None
    assert "not used" in err

    stale = dict(fresh)
    stale["preMarketTime"] = int((now - timedelta(minutes=31)).timestamp())
    quote, err = orb.parse_premarket(stale, now)
    assert quote is None
    assert "stale" in err

    yesterday = dict(fresh)
    yesterday["preMarketTime"] = int(et(2026, 12, 1, 9, 0).timestamp())
    quote, err = orb.parse_premarket(yesterday, now)
    assert quote is None
    assert "earlier session" in err

    missing_time = dict(fresh)
    del missing_time["preMarketTime"]
    quote, err = orb.parse_premarket(missing_time, now)
    assert quote is None
    assert "timestamp" in err

    millis = dict(fresh)
    millis["preMarketTime"] = fresh["preMarketTime"] * 1000
    quote, err = orb.parse_premarket(millis, now)
    assert err is None
    assert quote["price"] == 110.0


def test_volume_missing_or_tiny_does_not_pass():
    assert orb.check_volume({})[1].startswith("pre-market volume is missing")
    assert "missing" in orb.check_volume({"preMarketVolume": None})[1]
    shares, err = orb.check_volume({"preMarketVolume": 0})
    assert shares is None
    assert "0 shares" in err
    shares, err = orb.check_volume({"preMarketVolume": orb.MIN_PREMARKET_SHARES})
    assert err is None
    assert shares == orb.MIN_PREMARKET_SHARES


def test_gap_bands_and_down_gaps():
    assert orb.gap_failure(2.9) is not None
    assert orb.gap_failure(3.0) is None
    assert orb.gap_failure(12.0) is None
    assert "above" in orb.gap_failure(12.1)
    assert "down" in orb.gap_failure(-5.0)
    assert "below" in orb.gap_failure(-2.0)
    assert "above" in orb.gap_failure(-13.0)


def test_call_delta_rejects_garbage_iv_and_ranks_strikes():
    atm = orb.call_delta(100, 100, 0.20, 30)
    otm = orb.call_delta(100, 120, 0.20, 30)
    assert 0.50 < atm < 0.65
    assert otm < atm
    assert orb.call_delta(100, 100, 1e-5, 30) is None
    assert orb.call_delta(100, 100, None, 30) is None


def _row(strike, ask, iv, oi=500, bid=None):
    if bid is None:
        bid = round(ask * 0.96, 2)
    return {
        "strike": strike,
        "bid": bid,
        "ask": ask,
        "openInterest": oi,
        "impliedVolatility": iv,
    }


def test_strike_prefers_delta_near_0_40_and_will_not_use_a_cheap_wing():
    today = date(2026, 12, 2)
    expiry = "2026-12-18"
    spot = 100.0
    iv = 0.45
    # Build a grid and keep one strike near 0.40 delta plus a far cheap wing.
    grid = []
    for strike in range(80, 130):
        delta = orb.call_delta(spot, strike, iv, 16)
        grid.append((strike, delta))
    in_band = [(k, d) for k, d in grid if d is not None and 0.30 <= d <= 0.50]
    assert in_band, grid
    target = min(in_band, key=lambda kd: abs(kd[1] - 0.40))
    wing = max(grid, key=lambda kd: kd[0])
    assert wing[1] is not None and wing[1] < 0.30

    rows = [
        _row(target[0], ask=5.00, iv=iv),          # about $500, over the $150 cap
        _row(wing[0], ask=0.40, iv=iv),            # cheap, but outside the delta band
    ]
    chosen, err = orb.select_call(rows, spot, expiry, today)
    assert chosen is None
    assert "$150" in err

    cheap_target = _row(target[0], ask=1.00, iv=iv)
    farther = None
    for strike, delta in in_band:
        if strike != target[0] and abs(delta - 0.40) > abs(target[1] - 0.40):
            farther = (strike, delta)
            break
    assert farther is not None
    rows = [
        _row(farther[0], ask=0.80, iv=iv),
        cheap_target,
    ]
    chosen, err = orb.select_call(rows, spot, expiry, today)
    assert err is None
    assert chosen["strike"] == target[0]
    assert chosen["basis"] == "delta"
    assert chosen["contracts"] == 1
    assert chosen["debit"] == pytest.approx(100.0)
    assert chosen["max_loss"] == pytest.approx(100.0)


def test_moneyness_fallback_when_iv_is_unusable():
    today = date(2026, 12, 2)
    rows = [
        _row(90, ask=1.00, iv=1e-5),
        _row(100, ask=1.00, iv=1e-5),
        _row(130, ask=0.20, iv=1e-5),
    ]
    chosen, err = orb.select_call(rows, 100.0, "2026-12-18", today)
    assert err is None
    assert chosen["basis"] == "moneyness"
    assert chosen["strike"] == 100


def test_zero_bid_wide_spread_and_low_open_interest_are_rejected():
    today = date(2026, 12, 2)
    expiry = "2026-12-18"
    spot = 100.0
    iv = 0.45
    strike = None
    for k in range(80, 130):
        delta = orb.call_delta(spot, k, iv, 16)
        if delta is not None and abs(delta - 0.40) < 0.03:
            strike = k
            break
    assert strike is not None

    blank, err = orb.select_call(
        [_row(strike, ask=1.0, iv=iv, bid=0.0, oi=5000)], spot, expiry, today
    )
    assert blank is None
    assert "zero" in err

    wide, err = orb.select_call(
        [_row(strike, ask=1.20, iv=iv, bid=1.00, oi=5000)], spot, expiry, today
    )
    # (1.20-1.00) / 1.10 ≈ 18%
    assert wide is None
    assert "10%" in err

    thin, err = orb.select_call(
        [_row(strike, ask=1.00, iv=iv, bid=0.96, oi=99)], spot, expiry, today
    )
    assert thin is None
    assert "open interest" in err

    ok, err = orb.select_call(
        [_row(strike, ask=1.00, iv=iv, bid=0.95, oi=100)], spot, expiry, today
    )
    assert err is None
    assert ok["openInterest"] == 100


def test_sizing_caps_at_150_dollars_and_allows_several_cheap_contracts():
    three = orb.size_trade(0.40)   # $40 a contract, 3 fit under $150
    assert three["contracts"] == 3
    assert three["debit"] == pytest.approx(120.0)
    assert three["max_loss"] == pytest.approx(120.0)

    one = orb.size_trade(1.50)     # exactly $150
    assert one["contracts"] == 1
    assert one["debit"] == pytest.approx(150.0)

    over = orb.size_trade(1.51)
    assert over["contracts"] == 0
    assert "$150" in over["reason"]
    assert "$2,000" in over["reason"]

    # Cash cap is enforced in the same formula. With a $150 risk budget it
    # never binds first, but a debit above both limits is still zero contracts.
    huge = orb.size_trade(25.0)    # $2,500
    assert huge["contracts"] == 0


def test_vix_uses_the_prior_session_and_fails_closed():
    idx = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"])
    frame = pd.DataFrame({"Close": [14.0, 18.5, 40.0]}, index=idx)
    val, err = orb.vix_decision(frame, date(2026, 12, 3))
    assert err is None
    assert val == 18.5

    low = pd.DataFrame({"Close": [14.0]}, index=pd.to_datetime(["2026-12-02"]))
    val, err = orb.vix_decision(low, date(2026, 12, 3))
    assert val == 14.0
    assert "below" in err

    high = pd.DataFrame({"Close": [26.0]}, index=pd.to_datetime(["2026-12-02"]))
    _, err = orb.vix_decision(high, date(2026, 12, 3))
    assert "above" in err

    only_today = pd.DataFrame({"Close": [18.0]}, index=pd.to_datetime(["2026-12-03"]))
    val, err = orb.vix_decision(only_today, date(2026, 12, 3))
    assert val is None
    assert err

    val, err = orb.vix_decision(pd.DataFrame(), date(2026, 12, 3))
    assert val is None
    assert "missing" in err


def _chain(spot, ask, iv=0.45, calendar_days=2):
    strike = None
    delta = None
    for k in range(int(spot * 0.8), int(spot * 1.3)):
        d = orb.call_delta(spot, float(k), iv, calendar_days)
        if d is not None and (delta is None or abs(d - 0.40) < abs(delta - 0.40)):
            strike, delta = k, d
    assert strike is not None
    assert 0.30 <= delta <= 0.50
    return [_row(strike, ask=ask, iv=iv)]


def test_run_picks_one_name_and_states_the_opening_range(monkeypatch):
    now = et(2026, 12, 2, 9, 0)  # Wednesday, inside the window

    def info_for(ticker):
        prices = {"AMD": 106.0, "ARM": 104.0}
        if ticker not in prices:
            if ticker == "MSTR":
                return {
                    "preMarketPrice": 110.0,
                    "preMarketTime": int((now - timedelta(minutes=5)).timestamp()),
                    "preMarketVolume": 0,
                    "regularMarketPreviousClose": 100.0,
                }
            if ticker == "HOOD":
                return {
                    "preMarketPrice": 110.0,
                    "preMarketTime": int((now - timedelta(minutes=45)).timestamp()),
                    "preMarketVolume": 200_000,
                    "regularMarketPreviousClose": 100.0,
                }
            return {"currentPrice": 150.0, "regularMarketPreviousClose": 100.0}
        return {
            "preMarketPrice": prices[ticker],
            "preMarketTime": int((now - timedelta(minutes=5)).timestamp()),
            "preMarketVolume": 250_000,
            "regularMarketPreviousClose": 100.0,
            "currentPrice": 999.0,
        }

    sent = []

    def mailer(html, subject):
        sent.append((html, subject))
        return True

    result = orb.run(
        now=now,
        send=True,
        mailer=mailer,
        info_for=info_for,
        expirations_for=lambda ticker: ["2026-12-04", "2026-12-11"],
        calls_for=lambda ticker, expiry: _chain(106.0 if ticker == "AMD" else 104.0, ask=1.00),
        vix_for=lambda today: (18.0, None),
    )
    assert result["status"] == "trade"
    assert result["trade"]["ticker"] == "AMD"
    assert result["trade"]["pm_price"] == 106.0
    assert result["trade"]["contracts"] == 1
    assert result["trade"]["debit"] == pytest.approx(100.0)
    assert result["trade"]["expiration"] == "2026-12-04"
    assert [c["ticker"] for c in result["held_back"]] == ["ARM"]
    html = result["html"]
    assert "9:30–9:45" in html
    assert "two NYSE sessions" in html
    assert "11:00 AM ET" in html
    assert "Contracts" in html
    assert "Max loss" in html
    assert "$100.00" in html
    assert "not an order" in html.lower() or "NOT AN ORDER" in html
    assert "win rate" not in html.lower()
    assert "70%" not in html
    assert "+29%" not in html
    assert "pre-mkt high" not in html.lower()
    assert "COIN" in html and "MSTR" in html and "HOOD" in html
    assert sent and sent[0][0] == html


def test_late_holiday_and_early_crons_do_not_fetch_quotes():
    def boom(ticker):
        raise AssertionError(f"should not fetch {ticker}")

    sent = []

    late = orb.run(
        now=et(2026, 12, 3, 11, 20),
        send=True,
        mailer=lambda html, subject: sent.append(subject) or True,
        info_for=boom,
        vix_for=lambda today: (_ for _ in ()).throw(AssertionError("no vix")),
    )
    assert late["status"] == "too_late"
    assert late["trade"] is None
    assert "9:25" in late["detail"]
    assert sent == ["ORB: scan stopped after 9:25 AM ET"]

    sent.clear()
    early = orb.run(
        now=et(2026, 12, 3, 8, 0),
        send=True,
        mailer=lambda html, subject: sent.append(subject) or True,
        info_for=boom,
    )
    assert early["status"] == "too_early"
    assert early["html"] is None
    assert sent == []

    holiday = orb.run(
        now=et(2026, 11, 26, 9, 0),
        send=True,
        mailer=lambda html, subject: sent.append(subject) or True,
        info_for=boom,
    )
    assert holiday["status"] == "holiday"
    assert "holiday" in sent[0].lower()

    half = orb.run(
        now=et(2026, 11, 27, 9, 0),
        send=False,
        info_for=boom,
    )
    assert half["status"] == "half_day"
    assert half["emailed"] is False


def test_ordinary_monday_is_allowed():
    # 2026-12-07 is a Monday and a full session. The old Monday ban is gone.
    now = et(2026, 12, 7, 9, 0)
    result = orb.run(
        now=now,
        send=False,
        info_for=lambda ticker: {"currentPrice": 10},
        vix_for=lambda today: (18.0, None),
        expirations_for=lambda ticker: [],
        calls_for=lambda ticker, expiry: [],
    )
    assert result["status"] == "no_trade"
    assert result["trade"] is None


def test_source_and_workflow_do_not_keep_the_old_claims():
    source = Path(orb.__file__).read_text()
    assert "win rate" not in source.lower()
    assert "70%" not in source
    assert "+29%" not in source
    assert "0DTE" not in source
    workflow = Path(__file__).with_name(".github").joinpath("workflows", "orb_scanner.yml").read_text()
    # Early UTC crons, off the top of the hour. The old :00 pair started after
    # the window once GitHub's delay was included.
    assert "17 9 * * 1-5" in workflow
    assert "47 10 * * 1-5" in workflow
    assert "17 12 * * 1-5" in workflow
    assert "0 13 * * 1-5" not in workflow
    assert "0 14 * * 1-5" not in workflow
    assert "group: orb-premarket" in workflow
    assert "cancel-in-progress: false" in workflow
    assert "timeout-minutes: 360" in workflow
    assert "GMAIL_APP_PASSWORD" in workflow
    assert "secrets.ALPACA" not in workflow
    assert workflow.index("git show origin/main:orb_sent_on.txt") < workflow.index("marker_matches_date")


def _wait_sum(start):
    local = start.astimezone(ET)
    target = local.replace(hour=8, minute=45, second=0, microsecond=0)
    return (target - local).total_seconds()


def test_scheduled_run_waits_for_new_york_time_then_emails_once(tmp_path):
    marker = tmp_path / "orb_sent_on.txt"
    sent = []

    def drive(start):
        state = {"now": start}

        def sleep(seconds):
            state["slept"] = state.get("slept", 0) + seconds
            state["chunks"] = state.get("chunks", []) + [seconds]
            state["now"] = state["now"] + timedelta(seconds=seconds)

        def clock():
            return state["now"]

        def vix_for(today):
            state["vix_at"] = state["now"]
            return None, "below the band"

        result = orb.run_scheduled(
            start,
            send=True,
            sleep=sleep,
            clock=clock,
            marker_path=marker,
            mailer=lambda html, subject: sent.append(subject) or True,
            info_for=lambda ticker: (_ for _ in ()).throw(AssertionError(ticker)),
            vix_for=vix_for,
        )
        return result, state

    winter = utc(2026, 12, 3, 11, 0)  # 6:00 AM EST
    result, state = drive(winter)
    assert result["status"] == "vix"
    assert state["slept"] == _wait_sum(winter)
    assert max(state["chunks"]) <= 600
    assert state["vix_at"].astimezone(ET).strftime("%H:%M") == "08:45"
    assert state["vix_at"].astimezone(ET).utcoffset() == timedelta(hours=-5)
    assert marker.read_text(encoding="utf-8").strip() == "2026-12-03"
    assert sent == ["ORB: no trade, VIX filter"]

    # Same New York day, still inside the window: no second email and no wait.
    again = orb.run_scheduled(
        et(2026, 12, 3, 9, 0),
        send=True,
        sleep=lambda seconds: (_ for _ in ()).throw(AssertionError("slept")),
        marker_path=marker,
        mailer=lambda html, subject: sent.append(subject) or True,
        info_for=lambda ticker: (_ for _ in ()).throw(AssertionError(ticker)),
        vix_for=lambda today: (_ for _ in ()).throw(AssertionError("vix")),
    )
    assert again["status"] == "already_sent"
    assert again["emailed"] is False
    assert sent == ["ORB: no trade, VIX filter"]

    summer = utc(2026, 7, 15, 11, 0)  # 7:00 AM EDT, a different day
    marker.unlink()
    sent.clear()
    result, state = drive(summer)
    assert result["status"] == "vix"
    assert state["slept"] == _wait_sum(summer)
    assert state["slept"] < _wait_sum(winter)
    assert state["vix_at"].astimezone(ET).strftime("%H:%M") == "08:45"
    assert state["vix_at"].astimezone(ET).utcoffset() == timedelta(hours=-4)
    assert marker.read_text(encoding="utf-8").strip() == "2026-07-15"


def test_holiday_and_half_day_do_not_wait_and_a_second_run_stays_quiet(tmp_path):
    marker = tmp_path / "orb_sent_on.txt"
    sent = []

    def mailer(html, subject):
        sent.append(subject)
        return True

    holiday = orb.run_scheduled(
        et(2026, 11, 26, 6, 0),
        send=True,
        sleep=lambda seconds: (_ for _ in ()).throw(AssertionError("slept")),
        marker_path=marker,
        mailer=mailer,
        info_for=lambda ticker: (_ for _ in ()).throw(AssertionError(ticker)),
    )
    assert holiday["status"] == "holiday"
    assert "holiday" in sent[0].lower()
    assert marker.read_text(encoding="utf-8").strip() == "2026-11-26"

    # Later cron the same morning must not send the holiday note again.
    duplicate = orb.run_scheduled(
        et(2026, 11, 26, 8, 50),
        send=True,
        sleep=lambda seconds: (_ for _ in ()).throw(AssertionError("slept")),
        marker_path=marker,
        mailer=mailer,
        info_for=lambda ticker: (_ for _ in ()).throw(AssertionError(ticker)),
    )
    assert duplicate["status"] == "already_sent"
    assert len(sent) == 1

    # A late holiday used to say "scan stopped". It is still a holiday.
    late = orb.run(
        now=et(2026, 11, 26, 11, 0),
        send=False,
        info_for=lambda ticker: (_ for _ in ()).throw(AssertionError(ticker)),
    )
    assert late["status"] == "holiday"

    marker.write_text("1999-01-01\n", encoding="utf-8")
    sent.clear()
    half = orb.run_scheduled(
        et(2026, 11, 27, 6, 30),
        send=True,
        sleep=lambda seconds: (_ for _ in ()).throw(AssertionError("slept")),
        marker_path=marker,
        mailer=mailer,
        info_for=lambda ticker: (_ for _ in ()).throw(AssertionError(ticker)),
    )
    assert half["status"] == "half_day"
    assert marker.read_text(encoding="utf-8").strip() == "2026-11-27"


def test_a_start_hours_before_the_window_does_not_hold_the_runner(tmp_path):
    sent = []
    result = orb.run_scheduled(
        et(2026, 12, 3, 1, 0),
        send=True,
        sleep=lambda seconds: (_ for _ in ()).throw(AssertionError("slept")),
        marker_path=tmp_path / "orb_sent_on.txt",
        mailer=lambda html, subject: sent.append(subject) or True,
        info_for=lambda ticker: (_ for _ in ()).throw(AssertionError(ticker)),
    )
    assert result["status"] == "too_early"
    assert result["emailed"] is False
    assert sent == []
    assert not (tmp_path / "orb_sent_on.txt").exists()


def test_inside_the_window_scans_without_waiting(tmp_path):
    sent = []
    result = orb.run_scheduled(
        et(2026, 12, 3, 9, 0),
        send=True,
        sleep=lambda seconds: (_ for _ in ()).throw(AssertionError("slept")),
        marker_path=tmp_path / "orb_sent_on.txt",
        mailer=lambda html, subject: sent.append(subject) or True,
        info_for=lambda ticker: (_ for _ in ()).throw(AssertionError(ticker)),
        vix_for=lambda today: (None, "missing"),
    )
    assert result["status"] == "vix"
    assert sent == ["ORB: no trade, VIX filter"]
    assert (tmp_path / "orb_sent_on.txt").read_text(encoding="utf-8").strip() == "2026-12-03"
