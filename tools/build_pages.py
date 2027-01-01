"""Build only the public fields of a Stockan report for GitHub Pages."""
import argparse
import json
import re
import shutil
from pathlib import Path

FIELDS = (
    "timestamp", "signal_date", "brent_data_date", "trade_metadata_date",
    "strategy", "forecast_horizon_rows", "predictions", "trade_plan_block",
    "stock_refresh_failures", "missing_trade_metadata", "trade_fee_bps",
)
CANDIDATE_FIELDS = (
    "ticker", "name", "lot_size", "price_step", "buy_limit", "reference_close",
    "take_profit_pct", "expected_order_return_pct", "median_growth_pct",
)
ASSETS = ("index.html", "styles.css", "app.mjs", "allocator.mjs", "worker.mjs")


def public_report(report, run_id):
    for field in ("timestamp", "signal_date", "strategy", "predictions", "trade_candidates", "trade_fee_bps"):
        if field not in report:
            raise ValueError(f"Missing report field: {field}")
    if not isinstance(report["predictions"], dict) or not isinstance(report["trade_candidates"], list):
        raise ValueError("Invalid forecast data")
    if not re.fullmatch(r"[0-9]+", run_id):
        raise ValueError("Invalid GitHub run id")
    public = {key: report[key] for key in FIELDS if key in report}
    public["trade_candidates"] = [] if report.get("trade_plan_block") else [
        {key: row[key] for key in CANDIDATE_FIELDS} for row in report["trade_candidates"]
    ]
    public["source_run_url"] = f"https://github.com/sammdog/Stockan/actions/runs/{run_id}"
    return public


def build(source, report_path, destination, run_id):
    report = public_report(json.loads(report_path.read_text(encoding="utf-8")), run_id)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        shutil.copyfile(source / name, destination / name)
    (destination / "report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    build(Path(__file__).resolve().parents[1] / "web", args.report, args.output, args.run_id)
