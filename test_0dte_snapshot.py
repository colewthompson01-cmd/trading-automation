"""write_json_snapshot used to crash before the email.

A local named go_signals shadowed the imported function, so the call on the
first line raised UnboundLocalError. The phone dashboard reads the same keys
this test locks down.
"""

import importlib.util
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from scanner_time import go_signals

# The scanner module starts with a digit, so load it from the file.
_SPEC = importlib.util.spec_from_file_location(
    "dte_scanner_under_test",
    Path(__file__).with_name("0dte_scanner.py"),
)
scan = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(scan)


def _row(ticker, go_nogo, conviction, direction="CALL", chain=True, has_0dte=True):
    row = {
        "ticker": ticker,
        "direction": direction,
        "conviction": conviction,
        "has_0dte": has_0dte,
        "go_nogo": go_nogo,
        "exp_date": "2026-12-14",
        "signals": [("RSI", "55", 1), ("Trend", "flat", 0)],
        "tech": {"tk_price": 100.5, "tk_premkt": 1.25, "tk_intraday": None},
    }
    if chain:
        row["chain"] = [{
            "strike": 100,
            "bid": 1.20,
            "ask": 1.40,
            "lastPrice": 1.30,
            "volume": 10,
            "openInterest": 20,
            "impliedVolatility": 0.5,
        }]
    else:
        row["chain"] = []
    return row


class SnapshotTests(unittest.TestCase):
    def test_write_json_snapshot_calls_go_signals_and_keeps_the_dashboard_shape(self):
        results = [
            _row("QQQ", "GO ⭐ SUPER FILTER", 7.5),
            _row("NVDA", "GO", 9.0, direction="PUT", chain=False),
            _row("AMZN", "WATCH", 6.0),
            _row("TSLA", "NO TRADE ⚠️ MIXED SIGNALS", 2.5, direction="NO TRADE"),
            {"ticker": "HOOD", "has_0dte": False},
        ]
        market = {
            "vix": float("nan"),
            "vix_chg": -0.44,
            "futures_pct": -0.1,
            "futures_price": 7254.0,
            "spy_price": 722.79,
            "spy_premkt": -0.22,
            "spy_rsi": 47.0,
        }
        cross = {"Gold": {"price": 3814.0, "pct": 0.45}}
        sectors = {"Tech": 0.21}
        catalysts = ["Fed rate decision / FOMC"]
        fixed = datetime(2026, 12, 14, 8, 45, tzinfo=ZoneInfo("America/Chicago"))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        dest = Path(folder.name) / "latest_scan.json"

        with patch.object(scan, "as_ct", return_value=fixed):
            scan.write_json_snapshot(results, market, cross, sectors, catalysts, dest=dest)

        payload = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(set(payload), {
            "generated_at", "go_count", "watch_count", "market", "cross",
            "sectors", "catalysts", "go_signals", "watch_signals", "all_results",
        })
        self.assertEqual(payload["generated_at"], fixed.isoformat(timespec="seconds"))
        self.assertIsNone(payload["market"]["vix"])
        self.assertEqual(set(payload["market"]), {
            "vix", "vix_chg", "futures_pct", "futures_price",
            "spy_price", "spy_premkt", "spy_rsi",
        })
        self.assertEqual(payload["cross"], cross)
        self.assertEqual(payload["sectors"], sectors)
        self.assertEqual(payload["catalysts"], catalysts)

        # Highest conviction first, and a Super Filter GO still counts.
        # That is go_signals(), not a same-named list built too early.
        self.assertEqual([row["ticker"] for row in payload["go_signals"]], ["NVDA", "QQQ"])
        self.assertEqual(payload["go_count"], 2)
        self.assertEqual([row["ticker"] for row in payload["watch_signals"]], ["AMZN"])
        self.assertEqual(payload["watch_count"], 1)
        self.assertEqual(
            [row["ticker"] for row in scan.go_signals(results)],
            ["NVDA", "QQQ"],
        )
        self.assertIs(scan.go_signals, go_signals)

        nvda, qqq = payload["go_signals"]
        self.assertEqual(set(nvda), {
            "ticker", "direction", "conviction", "tier", "go_nogo", "price",
            "premkt", "intraday", "exp_date", "signals", "chain", "recommended",
        })
        self.assertEqual(nvda["tier"], "GO")
        self.assertEqual(nvda["direction"], "PUT")
        self.assertIsNone(nvda["recommended"])
        self.assertEqual(nvda["chain"], [])
        self.assertIsNone(nvda["intraday"])
        self.assertEqual(qqq["tier"], "GO")
        self.assertEqual(qqq["signals"], [
            {"label": "RSI", "value": "55", "vote": 1},
            {"label": "Trend", "value": "flat", "vote": 0},
        ])
        self.assertEqual(qqq["chain"][0]["iv"], 50.0)
        self.assertEqual(set(qqq["chain"][0]), {
            "strike", "lastPrice", "bid", "ask", "volume", "openInterest", "iv",
        })
        self.assertEqual(qqq["recommended"], {
            "strike": 100,
            "direction": "CALL",
            "limit": 1.3,
            "cost_per_contract": 130.0,
            "stop": 0.65,
            "target_50": 1.95,
            "target_100": 2.6,
        })

        self.assertEqual([row["ticker"] for row in payload["all_results"]], [
            "QQQ", "NVDA", "AMZN", "TSLA", "HOOD",
        ])
        hood = payload["all_results"][-1]
        self.assertEqual(set(hood), {
            "ticker", "direction", "conviction", "tier", "go_nogo", "has_0dte",
        })
        self.assertFalse(hood["has_0dte"])
        self.assertEqual(hood["direction"], "—")
        self.assertEqual(hood["conviction"], 0)

    def test_main_skips_a_finished_slot_before_any_fetch(self):
        def boom(*args, **kwargs):
            raise AssertionError("fetched")

        with patch.object(scan, "prepare_scheduled_slot", return_value="skip"), \
             patch.object(scan, "get_catalysts", boom), \
             patch.object(scan, "record_scheduled_slot", boom):
            scan.main()

    def test_main_records_the_slot_only_after_a_real_email(self):
        recorded = []
        sent = []
        original_write = scan.write_json_snapshot

        def scan_ticker(ticker, *args, **kwargs):
            return {"ticker": ticker, "has_0dte": False}

        def write(results, market_tech, cross, sectors, catalysts, dest=None):
            original_write(
                results, market_tech, cross, sectors, catalysts,
                dest=Path(os.environ["SNAPSHOT_DEST"]),
            )

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        dest = Path(folder.name) / "latest_scan.json"
        env = {"SCAN_AT": "08:45", "SNAPSHOT_DEST": str(dest)}
        with patch.dict(os.environ, env), \
             patch.object(scan, "prepare_scheduled_slot", return_value="08:45"), \
             patch.object(scan, "get_catalysts", return_value=([], 0)), \
             patch.object(scan, "get_market_technicals", return_value={
                 "vix": 18.0, "vix_chg": 0.0, "futures_pct": 0.0,
             }), \
             patch.object(scan, "get_put_call_ratio", return_value=1.0), \
             patch.object(scan, "get_cross_asset", return_value={}), \
             patch.object(scan, "get_sector_pulse", return_value={}), \
             patch.object(scan, "scan_ticker", side_effect=scan_ticker), \
             patch.object(scan, "write_json_snapshot", side_effect=write), \
             patch.object(scan, "SEND_EMAIL", True), \
             patch.object(scan, "GMAIL_APP_PASSWORD", "not-a-real-password"), \
             patch.object(scan, "send_email", lambda subject, html: sent.append(subject)), \
             patch.object(scan, "record_scheduled_slot", lambda: recorded.append("yes")):
            scan.main()
        self.assertEqual(recorded, ["yes"])
        self.assertEqual(len(sent), 1)
        self.assertTrue(dest.is_file())

        recorded.clear()
        sent.clear()
        with patch.dict(os.environ, env), \
             patch.object(scan, "prepare_scheduled_slot", return_value="08:45"), \
             patch.object(scan, "get_catalysts", return_value=([], 0)), \
             patch.object(scan, "get_market_technicals", return_value={
                 "vix": 18.0, "vix_chg": 0.0, "futures_pct": 0.0,
             }), \
             patch.object(scan, "get_put_call_ratio", return_value=1.0), \
             patch.object(scan, "get_cross_asset", return_value={}), \
             patch.object(scan, "get_sector_pulse", return_value={}), \
             patch.object(scan, "scan_ticker", side_effect=scan_ticker), \
             patch.object(scan, "write_json_snapshot", side_effect=write), \
             patch.object(scan, "SEND_EMAIL", True), \
             patch.object(scan, "GMAIL_APP_PASSWORD", ""), \
             patch.object(scan, "send_email", lambda subject, html: sent.append(subject)), \
             patch.object(scan, "record_scheduled_slot", lambda: recorded.append("yes")):
            scan.main()
        self.assertEqual(recorded, [])
        self.assertEqual(len(sent), 1)


if __name__ == "__main__":
    unittest.main()
