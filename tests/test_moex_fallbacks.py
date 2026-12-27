import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd
import requests

import daily_analysis_real as analysis
from tools.moex_candles import load_candles


class CandleRefreshTests(unittest.TestCase):
    def test_failed_refresh_keeps_cached_candle_and_does_not_advance_coverage(self):
        with TemporaryDirectory() as directory:
            options = dict(paginate=False, cache_dir=Path(directory))
            response = Mock()
            response.json.return_value = {
                "candles": {"columns": ["begin", "close"], "data": [["2026-12-25", 65.0]]}
            }
            get = Mock(return_value=response)
            url = "https://iss.moex.com/example"
            cached = load_candles(get, url, "2026-12-01", "2026-12-25", **options)
            cache_file = next(Path(directory).glob("*.json.gz"))
            snapshot = cache_file.read_bytes()

            get.side_effect = requests.ConnectTimeout()
            notify = Mock()
            result = load_candles(
                get, url, "2026-12-01", "2026-12-26", on_refresh_failure=notify, **options
            )
            pd.testing.assert_frame_equal(result, cached)
            self.assertEqual(cache_file.read_bytes(), snapshot)
            notify.assert_called_once()
            with self.assertRaises(requests.ConnectTimeout):
                load_candles(get, url, "2026-12-01", "2026-12-26", **options)

            get.side_effect = requests.exceptions.SSLError()
            with self.assertRaises(requests.exceptions.SSLError):
                load_candles(
                    get, url, "2026-12-01", "2026-12-26", on_refresh_failure=notify, **options
                )


class TradeMetadataTests(unittest.TestCase):
    @patch.object(analysis, "board_details")
    def test_fallback_uses_previous_full_snapshot_and_expires(self, board_details):
        today = date(2026, 12, 26)
        universe = {"SBER", "GAZP"}
        metadata = {"SBER": ("Сбер", 10, "0.01"), "GAZP": ("Газпром", 10, "0.01")}
        board_details.return_value = metadata

        with TemporaryDirectory() as directory:
            path = Path(directory) / "tqbr.json"
            live, fetched_on = analysis.load_trade_metadata({"SBER"}, universe, today, path)
            self.assertEqual((live, fetched_on), ({"SBER": metadata["SBER"]}, today))
            board_details.assert_called_once_with(analysis.moex_get, universe)

            board_details.side_effect = requests.ConnectTimeout()
            cached, fetched_on = analysis.load_trade_metadata(
                {"GAZP"}, universe, today + timedelta(days=3), path
            )
            self.assertEqual(cached, {"GAZP": list(metadata["GAZP"])})
            self.assertEqual(fetched_on, today)
            self.assertEqual(json.loads(path.read_text())["date"], today.isoformat())

            self.assertEqual(
                analysis.load_trade_metadata({"SBER"}, universe, today + timedelta(days=4), path),
                ({}, None),
            )
            path.unlink()
            self.assertEqual(analysis.load_trade_metadata({"SBER"}, universe, today, path), ({}, None))
