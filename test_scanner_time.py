"""Subject GO count and Chicago clock for the 0DTE scanner."""

import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from scanner_time import (
    CT,
    MAX_WAIT_SECONDS,
    build_email_subject,
    ct_today,
    format_ct,
    go_signals,
    is_go_signal,
    marker_matches_date,
    prefer_newer_snapshot,
    prepare_scheduled_slot,
    record_slot,
    scheduled_slot_should_run,
    slot_already_sent,
    union_slot_lines,
    wait_until_local,
)

ET = ZoneInfo("America/New_York")


class ScannerDisplayTests(unittest.TestCase):
    def test_subject_counts_super_filter_and_december_utc_is_morning_ct(self):
        results = [
            {
                "ticker": "QQQ",
                "direction": "CALL",
                "conviction": 7.5,
                "has_0dte": True,
                "go_nogo": "GO ⭐ SUPER FILTER",
            },
            {
                "ticker": "NVDA",
                "direction": "PUT",
                "conviction": 4.0,
                "has_0dte": True,
                "go_nogo": "NO TRADE",
            },
        ]
        # 16:32 UTC on a December afternoon is 10:32 AM CST (UTC-6).
        when = datetime(2026, 12, 7, 16, 32, tzinfo=timezone.utc)

        subject = build_email_subject(results, when)

        self.assertIn("QQQ CALL", subject)
        self.assertNotIn("No GO signals", subject)
        self.assertNotIn("NVDA", subject)
        self.assertIn("10:32 AM CT", subject)
        self.assertEqual(format_ct(when), "10:32 AM CT")
        self.assertEqual(go_signals(results)[0]["ticker"], "QQQ")

    def test_go_prefix_includes_warning_flags_and_summer_is_dst(self):
        self.assertTrue(is_go_signal("GO"))
        self.assertTrue(is_go_signal("GO ⭐ SUPER FILTER"))
        self.assertTrue(is_go_signal("GO ⚠️ MIXED SIGNALS"))
        self.assertFalse(is_go_signal("NO TRADE"))
        self.assertFalse(is_go_signal("WATCH"))
        self.assertFalse(is_go_signal("OVERCOOKED"))

        # Same UTC clock in July is CDT (UTC-5), an hour later than December.
        summer = datetime(2026, 7, 7, 16, 32, tzinfo=timezone.utc)
        self.assertEqual(format_ct(summer), "11:32 AM CT")

        # After midnight UTC it is still the previous evening in Chicago.
        late = datetime(2026, 12, 8, 4, 32, tzinfo=timezone.utc)
        self.assertEqual(ct_today(late).isoformat(), "2026-12-07")
        self.assertEqual(format_ct(late), "10:32 PM CT")


class ScheduleWaitTests(unittest.TestCase):
    def test_same_utc_instant_waits_a_different_local_amount_across_dst(self):
        winter = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
        summer = datetime(2026, 7, 10, 12, 0, tzinfo=timezone.utc)

        def slept_until(start, zone, hour, minute):
            calls = []
            woken = wait_until_local(
                start, hour, minute, zone,
                sleep=lambda seconds: calls.append(seconds),
                clock=lambda: start.astimezone(zone).replace(
                    hour=hour, minute=minute, second=0, microsecond=0
                ),
                log=lambda *args, **kwargs: None,
            )
            local = start.astimezone(zone)
            target = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
            self.assertEqual(sum(calls), (target - local).total_seconds())
            self.assertTrue(all(step <= 600 for step in calls))
            self.assertGreater(len(calls), 1)
            self.assertEqual(woken.astimezone(zone).hour, hour)
            self.assertEqual(woken.astimezone(zone).minute, minute)
            return local.hour, sum(calls)

        winter_ct, winter_wait = slept_until(winter, CT, 8, 45)
        summer_ct, summer_wait = slept_until(summer, CT, 8, 45)
        self.assertEqual(winter_ct, 6)   # 12:00 UTC is 6:00 AM CST
        self.assertEqual(summer_ct, 7)   # 12:00 UTC is 7:00 AM CDT
        self.assertGreater(winter_wait, summer_wait)

        winter_et, _ = slept_until(winter, ET, 8, 45)
        summer_et, _ = slept_until(summer, ET, 8, 45)
        self.assertEqual(winter_et, 7)   # 12:00 UTC is 7:00 AM EST
        self.assertEqual(summer_et, 8)   # 12:00 UTC is 8:00 AM EDT

    def test_past_the_target_and_past_the_cap_do_not_sleep(self):
        late = datetime(2026, 12, 10, 9, 30, tzinfo=CT)
        woken = wait_until_local(
            late, 8, 45, CT,
            sleep=lambda seconds: self.fail("slept"),
            log=lambda *args, **kwargs: None,
        )
        self.assertEqual(woken.hour, 9)

        early = datetime(2026, 12, 10, 1, 0, tzinfo=CT)
        gap = (
            early.replace(hour=8, minute=45) - early
        ).total_seconds()
        self.assertGreater(gap, MAX_WAIT_SECONDS)
        woken = wait_until_local(
            early, 8, 45, CT,
            sleep=lambda seconds: self.fail("slept"),
            log=lambda *args, **kwargs: None,
        )
        self.assertEqual(woken.hour, 1)

    def test_slot_marker_skips_a_repeat_and_waits_for_the_first(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "slots.txt"
        day = datetime(2026, 12, 14, 6, 0, tzinfo=CT)
        record_slot("8:45", day.date(), path)
        self.assertTrue(slot_already_sent("08:45", day.date(), path))
        self.assertFalse(slot_already_sent("09:30", day.date(), path))
        self.assertIn("2026-12-14 08:45", path.read_text(encoding="utf-8"))

        with patch.dict(os.environ, {"SCAN_AT": "08:45"}):
            self.assertEqual(
                prepare_scheduled_slot(now=day, path=path, sleep=lambda seconds: self.fail("slept")),
                "skip",
            )
            self.assertFalse(scheduled_slot_should_run(day=day.date(), path=path))

        slept = []
        with patch.dict(os.environ, {"SCAN_AT": "09:30"}):
            result = prepare_scheduled_slot(
                now=day,
                path=path,
                sleep=lambda seconds: slept.append(seconds),
                clock=lambda: day.replace(hour=9, minute=30),
            )
        self.assertEqual(result, "09:30")
        self.assertGreater(sum(slept), 0)
        self.assertTrue(scheduled_slot_should_run("09:30", day.date(), path))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SCAN_AT", None)
            self.assertIsNone(prepare_scheduled_slot(now=day, path=path))

        with patch.dict(os.environ, {"SCAN_AT": "morning"}):
            with self.assertRaises(ValueError):
                prepare_scheduled_slot(now=day, path=path)

    def test_union_keeps_both_slots_and_newer_snapshot_wins(self):
        merged = union_slot_lines(
            "2026-12-14 09:30\n",
            "\n2026-12-14 08:45\n2026-12-14 09:30\n",
        )
        self.assertEqual(merged, "2026-12-14 08:45\n2026-12-14 09:30\n")
        self.assertEqual(union_slot_lines("", None), "")

        early = '{"generated_at": "2026-12-14T08:45:00-06:00", "go_count": 1}'
        late = '{"generated_at": "2026-12-14T09:30:00-06:00", "go_count": 0}'
        self.assertEqual(prefer_newer_snapshot(early, late), late)
        self.assertEqual(prefer_newer_snapshot(late, early), late)
        self.assertEqual(prefer_newer_snapshot(late, ""), late)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        dated = Path(folder.name) / "sent.txt"
        dated.write_text("2026-12-14\n", encoding="utf-8")
        self.assertTrue(marker_matches_date(dated, datetime(2026, 12, 14).date()))
        self.assertFalse(marker_matches_date(dated, datetime(2026, 12, 15).date()))

    def test_0dte_workflow_keeps_two_chicago_slots(self):
        text = Path(__file__).with_name(".github").joinpath(
            "workflows", "0dte_scanner.yml"
        ).read_text(encoding="utf-8")
        for cron in (
            "17 10 * * 1-5",
            "47 11 * * 1-5",
            "23 11 * * 1-5",
            "53 12 * * 1-5",
        ):
            # Once in the schedule, once in the job that owns that slot.
            self.assertEqual(text.count(cron), 2, cron)
        self.assertNotIn("45 14 * * 1-5", text)
        self.assertNotIn("30 15 * * 1-5", text)
        self.assertIn("0dte-0845-ct", text)
        self.assertIn("0dte-0930-ct", text)
        self.assertIn("cancel-in-progress: false", text)
        self.assertEqual(text.count("timeout-minutes: 360"), 2)
        self.assertIn('slot: "08:45"', text)
        self.assertIn('slot: "09:30"', text)
        action = Path(__file__).with_name(".github").joinpath(
            "actions", "0dte-slot", "action.yml"
        ).read_text(encoding="utf-8")
        self.assertLess(
            action.index("git show origin/main:0dte_sent_slots.txt"),
            action.index("scheduled_slot_should_run"),
        )

    def test_on_time_crons_fit_under_the_wait_cap(self):
        # January is standard time, which is the longer wait: 8:45 AM local
        # is an hour later in UTC than it is in the summer.
        january = datetime(2026, 1, 15, tzinfo=timezone.utc)

        def wait_seconds(hour_utc, minute_utc, zone, hour, minute):
            start = january.replace(hour=hour_utc, minute=minute_utc)
            local = start.astimezone(zone)
            target = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
            return (target - local).total_seconds()

        # ORB 09:17 UTC until 8:45 ET, and both 0DTE slots.
        waits = [
            wait_seconds(9, 17, ET, 8, 45),
            wait_seconds(10, 17, CT, 8, 45),
            wait_seconds(11, 23, CT, 9, 30),
        ]
        for seconds in waits:
            self.assertGreater(seconds, 0)
            self.assertLessEqual(seconds, MAX_WAIT_SECONDS)


if __name__ == "__main__":
    unittest.main()
