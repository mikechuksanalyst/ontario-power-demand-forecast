"""Command line entry point: `ontario-demand <command>`."""

from __future__ import annotations

import argparse
import json
import logging

from ontario_demand import pipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ontario-demand", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("update", help="download new demand, weather and IESO forecasts")
    update.add_argument("--full", action="store_true", help="rebuild history from scratch")
    sub.add_parser("previous-runs", help="download archived weather forecasts for the backtest")
    sub.add_parser("train", help="fit the day-ahead and outlook models")
    backtest = sub.add_parser("backtest", help="run the rolling backtests and recalibrate bands")
    backtest.add_argument("--skip-outlook", action="store_true")
    sub.add_parser("forecast", help="forecast the next seven days")
    sub.add_parser("score", help="score past forecasts against actual demand")
    sub.add_parser("publish", help="write the files the dashboard reads")
    daily = sub.add_parser("daily", help="the scheduled morning job")
    daily.add_argument("--skip-if-done", action="store_true",
                       help="do nothing if today's forecast already exists (used by the retry run)")
    sub.add_parser("weekly", help="the scheduled weekly retrain")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    commands = {
        "update": lambda: pipeline.update_data(full=args.full),
        "previous-runs": pipeline.update_previous_runs,
        "train": pipeline.train,
        "backtest": lambda: pipeline.run_backtests(outlook=not args.skip_outlook),
        "forecast": pipeline.make_forecast,
        "score": pipeline.scorecard,
        "publish": lambda: (pipeline.publish_actuals(), pipeline.publish_peak_watch(),
                            pipeline.publish_insights())[-1],
        "daily": lambda: pipeline.daily_job(skip_if_done=args.skip_if_done),
        "weekly": pipeline.weekly_job,
    }
    result = commands[args.command]()
    if isinstance(result, dict):
        summary = {k: v for k, v in result.items() if k not in {"hourly", "features"}}
        print(json.dumps(summary, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
