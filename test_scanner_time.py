"""Subject GO count and Chicago clock for the 0DTE scanner."""

import unittest
from datetime import datetime, timezone

from scanner_time import (
    build_email_subject,
    ct_today,
    format_ct,
    go_signals,
    is_go_signal,
)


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


if __name__ == "__main__":
    unittest.main()
