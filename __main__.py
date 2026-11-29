"""Command-line interface for the appointment duration demo."""

import argparse
import csv
import json
from datetime import date
from pathlib import Path

from xgboost.core import XGBoostError

from .data import INPUT_COLUMNS, read_appointments, synthetic_appointments, write_appointments
from .files import atomic_text
from .model import ALGORITHMS, DEFAULT_ALGORITHM, backtest, monitor_batch, predict, read_model, write_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate repair appointment duration in minutes.")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="backtest the model on synthetic data")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--folds", type=int, default=3)

    generate = commands.add_parser("generate", help="write synthetic appointments to a CSV")
    generate.add_argument("output", type=Path)
    generate.add_argument("--seed", type=int, default=42)

    train = commands.add_parser("train", help="fit a model and save it as JSON")
    train.add_argument("input", type=Path)
    train.add_argument("model", type=Path)
    train.add_argument("--before", type=date.fromisoformat, help="train on labels available before YYYY-MM-DD")

    score = commands.add_parser("predict", help="estimate durations from the input features")
    score.add_argument("input", type=Path)
    score.add_argument("model", type=Path)
    score.add_argument("output", type=Path)

    evaluate = commands.add_parser("backtest", help="evaluate expanding chronological windows")
    evaluate.add_argument("input", type=Path)
    evaluate.add_argument("--folds", type=int, default=3)

    monitor = commands.add_parser("monitor", help="compare a scoring batch with the training reference")
    monitor.add_argument("input", type=Path)
    monitor.add_argument("model", type=Path)
    monitor.add_argument("--with-actuals", action="store_true", help="also report prediction errors")
    for command in (demo, train, evaluate):
        command.add_argument(
            "--algorithm", choices=ALGORITHMS, default=DEFAULT_ALGORITHM,
            help=f"regression algorithm (default: {DEFAULT_ALGORITHM})",
        )
    args = parser.parse_args()

    try:
        if args.command == "demo":
            report = backtest(synthetic_appointments(args.seed), args.folds, args.algorithm)
            print(json.dumps(report, indent=2))
        elif args.command == "generate":
            rows = synthetic_appointments(args.seed)
            write_appointments(args.output, rows)
            print(f"Wrote {len(rows)} synthetic appointments to {args.output}")
        elif args.command == "train":
            if args.input.resolve() == args.model.resolve():
                parser.error("the model path must differ from the input CSV")
            rows = read_appointments(args.input, require_duration=True)
            if args.before is not None:
                rows = [row for row in rows if row.label_day < args.before]
            write_model(args.model, rows, args.algorithm)
            print(f"Fit {args.algorithm} on {len(rows)} appointments and saved it to {args.model}")
        elif args.command == "predict":
            if args.output.resolve() in {args.input.resolve(), args.model.resolve()}:
                parser.error("the output path must differ from the input CSV and model")
            rows = read_appointments(args.input, require_duration=False)
            estimates = predict(rows, read_model(args.model))
            with atomic_text(args.output) as stream:
                writer = csv.writer(stream)
                writer.writerow((*INPUT_COLUMNS, "predicted_minutes"))
                writer.writerows(
                    (*row.input_values(), f"{estimate:.8g}")
                    for row, estimate in zip(rows, estimates, strict=True)
                )
            print(f"Wrote {len(rows)} predictions to {args.output}")
        elif args.command == "backtest":
            rows = read_appointments(args.input, require_duration=True)
            print(json.dumps(backtest(rows, args.folds, args.algorithm), indent=2))
        elif args.command == "monitor":
            rows = read_appointments(args.input, require_duration=args.with_actuals)
            model = read_model(args.model)
            print(json.dumps(monitor_batch(rows, model, with_actuals=args.with_actuals), indent=2))
    except (OSError, XGBoostError, csv.Error, OverflowError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
