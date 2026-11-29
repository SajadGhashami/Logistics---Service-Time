import csv
import json
import subprocess
import sys
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from service_time.data import read_appointments, synthetic_appointments, write_appointments
from service_time.files import atomic_text
from service_time.model import backtest, error_metrics, predict, read_model, write_model


ROOT = Path(__file__).resolve().parents[1]


def cli(*args: str | Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", "-m", "service_time", *(str(arg) for arg in args)],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )


class PipelineTests(unittest.TestCase):
    def test_backtest_is_reproducible_and_beats_baseline(self):
        rows = synthetic_appointments()
        self.assertEqual(rows, synthetic_appointments())
        self.assertNotEqual(rows, synthetic_appointments(43))
        report = backtest(rows)
        self.assertEqual(report["algorithm"], "xgboost")
        self.assertEqual(report, backtest(list(reversed(rows))))
        self.assertEqual(report["overall"]["test_rows"], 420)
        self.assertLess(report["overall"]["model"]["mae_minutes"],
                        report["overall"]["median_baseline"]["mae_minutes"])
        self.assertGreater(report["overall"]["model"]["r_squared"], 0.8)
        self.assertLess(report["overall"]["median_baseline"]["r_squared"], 0)
        ridge = backtest(rows, algorithm="ridge")
        self.assertAlmostEqual(ridge["overall"]["model"]["mae_minutes"], 3.105, places=2)
        for fold in report["folds"]:
            self.assertLess(fold["observed_through"], fold["test_from"])

    def test_r_squared_uses_observed_variance(self):
        self.assertEqual(error_metrics([0, 0], [2, 4])["r_squared"], 1.0)
        self.assertEqual(error_metrics([2, -2], [2, 4])["r_squared"], -3.0)
        self.assertIsNone(error_metrics([0, 0], [3, 3])["r_squared"])

    def test_backtest_excludes_late_labels(self):
        original = synthetic_appointments()
        delayed = replace(original[0], duration_minutes=10000, observed_date=date(2025, 12, 31))
        report = backtest([delayed, *original[1:]])
        self.assertEqual(report, backtest(original[1:]))

    def test_artifacts_are_reproducible_for_reordered_input(self):
        rows = synthetic_appointments()
        with TemporaryDirectory() as folder:
            first, second = Path(folder) / "first.json", Path(folder) / "second.json"
            write_model(first, rows)
            write_model(second, list(reversed(rows)))
            self.assertEqual(first.read_bytes(), second.read_bytes())
            model = read_model(first)
            self.assertEqual(model.algorithm, "xgboost")
            self.assertEqual(model.training["rows"], len(rows))
            self.assertEqual(len(model.training["dataset_sha256"]), 64)
            self.assertEqual(predict(rows[:10], model).tolist(),
                             predict(rows[:10], read_model(second)).tolist())

    def test_reads_legacy_ridge_artifacts(self):
        rows = synthetic_appointments()
        with TemporaryDirectory() as folder:
            first = Path(folder) / "model.json"
            write_model(first, rows, algorithm="ridge")
            legacy = json.loads(first.read_text(encoding="utf-8"))
            del legacy["algorithm"]
            for version in (2, 1):
                legacy["version"] = version
                if version == 1:
                    del legacy["training"]
                first.write_text(json.dumps(legacy), encoding="utf-8")
                model = read_model(first)
                self.assertEqual(model.algorithm, "ridge")
                self.assertEqual(model.training is None, version == 1)
                self.assertGreater(predict(rows[:1], model)[0], 0)

    def test_atomic_write_preserves_existing_artifact_on_failure(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "existing.txt"
            target.write_text("complete", encoding="utf-8")
            with self.assertRaises(RuntimeError), atomic_text(target) as stream:
                stream.write("partial")
                raise RuntimeError("simulated write failure")
            self.assertEqual(target.read_text(encoding="utf-8"), "complete")
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def test_csv_rejects_invalid_rows_and_impossible_label_dates(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "bad.csv"
            header = "appointment_date,start_hour,repair_kind,item_count,materials_ready,duration_minutes,observed_date"
            for invalid_row in (
                "2025-01-07,24,tune_up,1,1,26,2025-01-07",
                "2025-01-07,12,tune_up,1,1,nan,2025-01-07",
                "2025-01-07,12,tune_up,1,1,26,2025-01-06",
                "2025-01-07,12,tune_up,1,1,26",
                "2025-01-07,12,tune_up,1,1,26,2025-01-07,extra",
            ):
                with self.subTest(row=invalid_row):
                    source.write_text(f"{header}\n{invalid_row}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, r"bad\.csv, line 2"):
                        read_appointments(source, require_duration=True)

    def test_cli_trains_predicts_and_monitors_with_or_without_labels(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            training, future = folder / "history.csv", folder / "future.csv"
            model, predictions = folder / "model.json", folder / "predictions.csv"
            rows = synthetic_appointments()
            write_appointments(training, rows)
            future.write_text(
                "appointment_date,start_hour,repair_kind,item_count,materials_ready\n"
                "2025-04-01,14,tune_up,2,1\n",
                encoding="utf-8",
            )
            for command in (
                ("train", training, model, "--before", "2025-02-17"),
                ("predict", future, model, predictions),
            ):
                result = cli(*command)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(read_model(model).training["rows"], 420)
            self.assertEqual(read_model(model).algorithm, "xgboost")
            with predictions.open(encoding="utf-8", newline="") as stream:
                output = list(csv.DictReader(stream))
            self.assertEqual(len(output), 1)
            self.assertGreater(float(output[0]["predicted_minutes"]), 0)
            for path, options in ((future, ()), (training, ("--with-actuals",))):
                result = cli("monitor", path, model, *options)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertIn("feature_drift", report)
                self.assertEqual("model" in report, bool(options))
                if options:
                    self.assertIn("r_squared", report["model"])
                self.assertEqual(report["training_rows"], 420)
                if path == future:
                    self.assertEqual(report["feature_drift"]["tune_up_share"]["batch"], 1.0)
                    self.assertEqual(report["feature_drift"]["mean_start_hour"]["batch"], 14.0)


if __name__ == "__main__":
    unittest.main()
