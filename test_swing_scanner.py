"""ATR, stop, and share-size math for the weekly swing screen.

These tests do not fetch prices and do not send mail. They check the
informational risk block only. Selection and scoring are untouched.
"""

import json
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import swing_scanner as swing


def _candidate():
    row = {
        "ticker": "TEST",
        "name": "Test Co",
        "sector": "Industrials",
        "price": 100.0,
        "score": 72.5,
        "rs_6m": 12.0,
        "ma_spread": 8.0,
        "atr_compression": 0.80,
        "rsi": 48.0,
        "ret_4w": 1.0,
        "stop": 90.0,
        "target": 130.0,
        "rr": 3.0,
        "time_stop_date": "2027-12-14",
        "illustrative_dollars": 1450,
        "illustrative_shares": 14.5,
    }
    row.update(swing.atr_risk_snapshot(100.0, 2.5))
    return row


class AtrRiskTests(unittest.TestCase):
    def test_config_constants(self):
        self.assertEqual(swing.ACCOUNT_SIZE, 14500)
        self.assertEqual(swing.RISK_PCT, 0.01)
        self.assertEqual(swing.ATR_STOP_MULT, 2.0)
        self.assertEqual(swing.ATR_PERIOD, 14)

    def test_true_range_includes_gaps(self):
        high = pd.Series([10.0, 12.0, 11.0])
        low = pd.Series([8.0, 11.0, 10.0])
        close = pd.Series([9.0, 11.5, 10.5])
        prev = close.shift(1)
        expected = pd.concat(
            [high - low, (high - prev).abs(), (low - prev).abs()],
            axis=1,
        ).max(axis=1)

        got = swing.true_range(high, low, close)

        pd.testing.assert_series_equal(got, expected)
        # No prior close on the first bar: true range is high minus low.
        self.assertEqual(float(got.iloc[0]), 2.0)
        # Day 2 gaps up through the prior close of 9. The bar itself is only $1 tall.
        self.assertEqual(float(high.iloc[1] - low.iloc[1]), 1.0)
        self.assertEqual(float(got.iloc[1]), 3.0)

    def test_atr14_is_the_mean_of_the_last_14_true_ranges(self):
        n = 20
        close = pd.Series([100.0] * n)
        high = pd.Series([101.0] * n)
        low = pd.Series([99.0] * n)
        # One session gaps above the prior close. High-low is $2; true range is $10.
        high.iloc[10] = 110.0
        low.iloc[10] = 108.0

        tr = swing.true_range(high, low, close)
        atr = swing.average_true_range(high, low, close, period=14)

        self.assertEqual(float(high.iloc[10] - low.iloc[10]), 2.0)
        self.assertEqual(float(tr.iloc[10]), 10.0)
        self.assertTrue(math.isnan(float(atr.iloc[12])))
        expected = float(tr.iloc[-14:].mean())
        self.assertAlmostEqual(float(atr.iloc[-1]), expected)
        # Last 14 bars include the gap day (index 10) and thirteen $2 ranges.
        self.assertAlmostEqual(expected, (10.0 + 13 * 2.0) / 14.0)
        pd.testing.assert_series_equal(
            atr, swing.atr_from_true_range(tr, 14)
        )

    def test_long_stop_subtracts_two_atrs_and_short_adds_them(self):
        self.assertAlmostEqual(swing.suggested_stop(100.0, 2.5), 95.0)
        self.assertAlmostEqual(
            swing.suggested_stop(100.0, 2.5),
            100.0 - swing.ATR_STOP_MULT * 2.5,
        )
        self.assertAlmostEqual(swing.suggested_stop(100.0, 2.5, side="short"), 105.0)
        self.assertAlmostEqual(
            swing.suggested_stop(50.0, 1.25, multiplier=3.0),
            50.0 - 3.75,
        )
        with self.assertRaises(ValueError):
            swing.suggested_stop(100.0, 1.0, side="flat")
        self.assertIsNone(swing.suggested_stop(float("nan"), 1.0))

    def test_share_count_is_floor_of_one_percent_over_stop_distance(self):
        entry = 100.0
        stop = swing.suggested_stop(entry, 2.5)  # 95, distance 5
        distance = entry - stop
        sized = swing.size_position(entry, stop)

        self.assertGreater(distance, 0)
        self.assertEqual(
            sized["shares"],
            math.floor((swing.ACCOUNT_SIZE * swing.RISK_PCT) / distance),
        )
        self.assertEqual(sized["shares"], 29)
        self.assertAlmostEqual(sized["dollar_risk"], 29 * distance)
        self.assertAlmostEqual(sized["dollar_risk"], 145.0)
        self.assertAlmostEqual(sized["position_value"], 2900.0)
        self.assertLessEqual(sized["position_value"], swing.ACCOUNT_SIZE)

        # 145 / 3 = 48.333..., so the count floors. It does not round up.
        uneven = swing.size_position(100.0, 97.0)
        self.assertEqual(uneven["shares"], 48)
        self.assertAlmostEqual(uneven["dollar_risk"], 144.0)
        self.assertNotEqual(uneven["shares"], 49)

    def test_short_stop_above_entry_still_sizes_a_positive_share_count(self):
        long_sized = swing.size_position(100.0, 95.0)
        short_sized = swing.size_position(100.0, 105.0)
        self.assertEqual(short_sized["shares"], long_sized["shares"])
        self.assertEqual(short_sized["shares"], 29)
        self.assertGreater(short_sized["shares"], 0)
        self.assertAlmostEqual(short_sized["dollar_risk"], 145.0)

    def test_position_value_is_capped_at_account_size(self):
        # Risk budget wants 1,450 shares. That would cost $87,000.
        entry = 60.0
        distance = 0.10
        raw_shares = math.floor((swing.ACCOUNT_SIZE * swing.RISK_PCT) / distance)
        self.assertEqual(raw_shares, 1450)
        self.assertGreater(raw_shares * entry, swing.ACCOUNT_SIZE)

        sized = swing.size_position(entry, entry - distance)
        self.assertEqual(sized["shares"], 241)
        self.assertAlmostEqual(sized["position_value"], 241 * 60.0)
        self.assertAlmostEqual(sized["position_value"], 14460.0)
        self.assertLessEqual(sized["position_value"], swing.ACCOUNT_SIZE)
        self.assertAlmostEqual(sized["dollar_risk"], 24.10)
        self.assertLess(sized["dollar_risk"], swing.ACCOUNT_SIZE * swing.RISK_PCT)

        # A full-account fill: 290 shares at $50 is exactly $14,500.
        capped = swing.size_position(50.0, 49.80)
        self.assertEqual(capped["shares"], 290)
        self.assertAlmostEqual(capped["position_value"], 14500.0)
        self.assertAlmostEqual(capped["dollar_risk"], 58.0)

        # One share costs more than the account, so the cap buys nothing.
        too_big = swing.size_position(20000.0, 19900.0)
        self.assertEqual(too_big["shares"], 0)
        self.assertEqual(too_big["position_value"], 0.0)
        self.assertEqual(too_big["dollar_risk"], 0.0)

    def test_zero_distance_and_bad_inputs_buy_nothing(self):
        for entry, stop in ((100.0, 100.0), (0.0, 90.0), (-5.0, -6.0)):
            sized = swing.size_position(entry, stop)
            self.assertEqual(sized["shares"], 0)
            self.assertEqual(sized["position_value"], 0.0)
        self.assertEqual(swing.size_position(float("nan"), 90.0)["shares"], 0)

    def test_snapshot_reports_atr_as_percent_of_price(self):
        snap = swing.atr_risk_snapshot(100.0, 2.5)
        self.assertEqual(snap["atr14"], 2.5)
        self.assertEqual(snap["atr_pct"], 2.5)
        self.assertEqual(snap["atr_stop"], 95.0)
        self.assertEqual(snap["suggested_shares"], 29)
        self.assertEqual(snap["dollar_risk"], 145.0)
        self.assertEqual(snap["position_value"], 2900.0)

        short = swing.atr_risk_snapshot(100.0, 2.5, side="short")
        self.assertEqual(short["atr_stop"], 105.0)
        self.assertEqual(short["suggested_shares"], 29)
        self.assertEqual(short["atr_pct"], 2.5)

        blank = swing.atr_risk_snapshot(100.0, float("nan"))
        self.assertTrue(all(v is None for v in blank.values()))
        self.assertTrue(all(v is None for v in swing.atr_risk_snapshot(100.0, -1.0).values()))

        # A $0.05 ATR on a $60 stock is 0.08% of price, and the cap binds.
        tiny = swing.atr_risk_snapshot(60.0, 0.05)
        self.assertEqual(tiny["atr_pct"], 0.08)
        self.assertEqual(tiny["atr_stop"], 59.90)
        self.assertEqual(tiny["suggested_shares"], 241)
        self.assertEqual(tiny["position_value"], 14460.0)
        self.assertLessEqual(tiny["position_value"], swing.ACCOUNT_SIZE)

    def test_email_and_json_include_the_same_risk_line(self):
        row = _candidate()
        line = (
            "ATR $2.5000 (2.50% of price) | suggested stop $95.00 | "
            "29 shares | dollar risk $145.00 | position value $2,900.00"
        )
        self.assertEqual(swing.format_atr_risk_line(row), line)

        html = swing.build_html([row], [], [])
        self.assertIn(line, html)
        self.assertIn("10% Stop", html)
        self.assertIn("TEST", html)
        self.assertNotIn("GMAIL_APP_PASSWORD", html)
        self.assertNotIn("ALPACA", html)

        missing = swing.format_atr_risk_line({"ticker": "TEST"})
        self.assertIn("ATR n/a", missing)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "latest_swing_scan.json")
            with patch.object(swing, "SNAPSHOT_FILE", path):
                swing.write_snapshot([row], [], [])
            with open(path) as handle:
                saved = json.load(handle)
        saved_row = saved["candidates"][0]
        self.assertEqual(saved_row["atr14"], 2.5)
        self.assertEqual(saved_row["atr_pct"], 2.5)
        self.assertEqual(saved_row["atr_stop"], 95.0)
        self.assertEqual(saved_row["suggested_shares"], 29)
        self.assertEqual(saved_row["dollar_risk"], 145.0)
        self.assertEqual(saved_row["position_value"], 2900.0)
        self.assertEqual(saved_row["score"], 72.5)
        self.assertEqual(saved_row["stop"], 90.0)

    def test_selection_still_follows_score_only(self):
        low = {"score": 70, "sector": "Tech", "ticker": "AAA", "suggested_shares": 5000}
        high = {"score": 80, "sector": "Tech", "ticker": "BBB", "suggested_shares": 1}
        picked = swing.select_top_n([low, high], n=1)
        self.assertEqual([c["ticker"] for c in picked], ["BBB"])


if __name__ == "__main__":
    unittest.main()
