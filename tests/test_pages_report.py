import unittest
from tools.build_pages import public_report


class PublicReportTests(unittest.TestCase):
    def setUp(self):
        self.report = {
            "timestamp": "2027-01-01T10:00:00Z", "signal_date": "2026-12-30",
            "strategy": "median_ev_025_tp3", "predictions": {"TEST": 5.2},
            "trade_fee_bps": 5, "trade_plan_block": None, "secret": "not published",
            "trade_candidates": [{
                "ticker": "TEST", "name": "Test", "lot_size": 10, "price_step": "0.001",
                "buy_limit": "15.125", "reference_close": 15.2, "take_profit_pct": 3,
                "expected_order_return_pct": 0.6, "median_growth_pct": 5.2, "secret": "not published"
            }]
        }

    def test_allowed_fields_only(self):
        result = public_report(self.report, "1234")
        self.assertNotIn("secret", result)
        self.assertNotIn("secret", result["trade_candidates"][0])
        self.assertEqual(result["trade_candidates"][0]["buy_limit"], "15.125")
        self.assertTrue(result["source_run_url"].endswith("/1234"))

    def test_blocked_plan_never_publishes_candidates(self):
        self.report["trade_plan_block"] = "Source failure"
        result = public_report(self.report, "1234")
        self.assertEqual(result["trade_candidates"], [])
        self.assertEqual(result["trade_plan_block"], "Source failure")

    def test_missing_and_invalid_fields_fail(self):
        with self.assertRaises(ValueError):
            public_report(self.report, "bad")
        del self.report["predictions"]
        with self.assertRaises(ValueError):
            public_report(self.report, "1234")
