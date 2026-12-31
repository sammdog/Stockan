import json
import os
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd
import numpy as np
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


class ShareRefreshTests(unittest.TestCase):
    def test_eutr_timeout_uses_recent_cache_without_updating_it(self):
        with TemporaryDirectory() as directory:
            cache_dir = Path(directory)
            response = Mock()
            response.json.return_value = {
                "candles": {"columns": ["begin", "close"], "data": [["2026-12-25", 65.0]]}
            }
            get = Mock(return_value=response)
            url = "https://iss.moex.com/iss/engines/stock/markets/shares/securities/EUTR/candles.json"
            cached = load_candles(get, url, "2026-12-01", "2026-12-25", paginate=True, cache_dir=cache_dir)
            cache_file = next(cache_dir.glob("*.json.gz"))
            snapshot = cache_file.read_bytes()
            loader = analysis.RunShareCandles("2026-12-01", "2026-12-28", date(2026, 12, 19))

            with patch.object(analysis, "moex_get", side_effect=requests.ConnectTimeout()) as request, \
                    patch.object(analysis, "load_candles", side_effect=lambda *a, **kw: load_candles(*a, **kw, cache_dir=cache_dir)):
                result = loader.load("EUTR")
                pd.testing.assert_frame_equal(result, cached)
                result.loc[:, "close"] = 0  # Callers must not mutate the stored snapshot.
                pd.testing.assert_frame_equal(loader.load("EUTR"), cached)
                request.assert_called_once()

            self.assertEqual(cache_file.read_bytes(), snapshot)
            self.assertEqual(loader.failed_sources, {"shares:EUTR"})
            self.assertIn("shares:EUTR", loader.block_reason())

    def test_no_or_expired_cache_raises_original_timeout(self):
        timeout = requests.ConnectTimeout("EUTR offline")
        for frame in (pd.DataFrame(), pd.DataFrame({"begin": pd.to_datetime(["2026-12-01"])})):
            with self.subTest(frame=frame):
                def fetch(*args, **kwargs):
                    kwargs["on_refresh_failure"](timeout)
                    return frame

                loader = analysis.RunShareCandles("2026-12-01", "2026-12-28", date(2026, 12, 19))
                with patch.object(analysis, "fetch_shares_data_colab", side_effect=fetch):
                    with self.assertRaises(requests.ConnectTimeout) as ctx:
                        loader.load("EUTR")
                self.assertIs(ctx.exception, timeout)

    def test_healthy_stock_and_index_are_distinct_and_reused(self):
        frame = pd.DataFrame({"begin": pd.to_datetime(["2026-12-28"]), "close": [65.0]})
        loader = analysis.RunShareCandles("2026-12-01", "2026-12-28", date(2026, 12, 19))
        with patch.object(analysis, "fetch_shares_data_colab", return_value=frame) as fetch:
            loader.load("IMOEX2")
            loader.load("IMOEX2", is_index=True)
            loader.load("IMOEX2")
            loader.load("IMOEX2", is_index=True)
            self.assertEqual(fetch.call_count, 2)
        self.assertIsNone(loader.block_reason())

    def test_tls_error_remains_fatal(self):
        loader = analysis.RunShareCandles("2026-12-01", "2026-12-28", date(2026, 12, 19))
        with TemporaryDirectory() as directory, \
                patch.object(analysis, "moex_get", side_effect=requests.exceptions.SSLError()), \
                patch.object(analysis, "load_candles", side_effect=lambda *a, **kw: load_candles(*a, **kw, cache_dir=Path(directory))):
            with self.assertRaises(requests.exceptions.SSLError):
                loader.load("EUTR")

    def test_pipeline_publishes_blocked_report_on_timeout_and_normal_plan_when_healthy(self):
        dates = pd.bdate_range(end="2026-12-28", periods=500)
        close = 100 + np.arange(len(dates)) * 0.01
        candles = pd.DataFrame({"begin": dates, "close": close, "low": close * 0.98,
                                "high": close * 1.05, "volume": 1000, "value": 100000})
        brent = pd.DataFrame({"begin": dates, "brent": 65.0})
        usd = pd.DataFrame({"begin": dates, "usdt": 90.0})

        for fail in (False, True):
            with self.subTest(fail=fail), TemporaryDirectory() as directory:
                def fetch(ticker, *args, **kwargs):
                    if fail and ticker == "EUTR":
                        kwargs["on_refresh_failure"](requests.ConnectTimeout("MOEX offline"))
                        return candles.iloc[:-1].copy()
                    return candles.copy()

                def metadata(eligible, universe, today):
                    return ({ticker: (ticker, 1, "0.01") for ticker in eligible}, today if eligible else None)

                model = Mock()
                model.predict.side_effect = lambda frame: np.full(len(frame), 100.0)
                previous = Path.cwd()
                try:
                    os.chdir(directory)
                    with patch.object(analysis, "datetime", wraps=datetime) as clock, \
                            patch.object(analysis, "fetch_shares_data_colab", side_effect=fetch), \
                            patch.object(analysis, "fetch_brent_data_colab", return_value=brent), \
                            patch.object(analysis, "load_usd_history", return_value=usd), \
                            patch.object(analysis, "load_trade_metadata", side_effect=metadata), \
                            patch.object(analysis, "LGBMRegressor", return_value=model), \
                            patch.object(analysis, "debug_print"):
                        clock.now.return_value = datetime(2026, 12, 29, tzinfo=timezone.utc)
                        report = analysis.main_pipeline()
                    self.assertEqual(json.loads(Path("latest_results.json").read_text()), report)
                finally:
                    os.chdir(previous)

                self.assertEqual(report["signal_date"], "2026-12-28")
                self.assertTrue(report["predictions"])
                if fail:
                    self.assertEqual(report["stock_refresh_failures"], ["shares:EUTR"])
                    self.assertIn("shares:EUTR", report["trade_plan_block"])
                    self.assertEqual(report["trade_candidates"], [])
                    self.assertNotIn("EUTR", report["prediction_inputs"])
                else:
                    self.assertEqual(report["stock_refresh_failures"], [])
                    self.assertIsNone(report["trade_plan_block"])
                    self.assertTrue(report["trade_candidates"])
