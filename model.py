"""Regularized duration estimation and chronological evaluation."""

import hashlib
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median, pstdev

import numpy as np
import scipy
import xgboost as xgb

from .data import Appointment, CATEGORIES
from .files import atomic_text

FEATURE_NAMES = (
    "intercept",
    "tune_up",
    "part_swap",
    "log_item_count",
    "materials_missing",
    "start_hour_centered",
    "weekend",
)
MODEL_VERSION = 3
ALGORITHMS = ("xgboost", "ridge")
DEFAULT_ALGORITHM = "xgboost"


@dataclass(frozen=True)
class Model:
    estimator: np.ndarray | xgb.Booster
    training: dict | None = None

    @property
    def algorithm(self) -> str:
        return "xgboost" if isinstance(self.estimator, xgb.Booster) else "ridge"


def design_matrix(appointments: list[Appointment]) -> np.ndarray:
    return np.array([
        [
            1.0,
            row.repair_kind == "tune_up",
            row.repair_kind == "part_swap",
            math.log(row.item_count),
            not row.materials_ready,
            (row.start_hour - 12) / 6,
            row.day.weekday() >= 5,
        ]
        for row in appointments
    ], dtype=float)


def observed_durations(appointments: list[Appointment]) -> list[float]:
    durations = []
    for row in appointments:
        if row.duration_minutes is None:
            raise ValueError("training and evaluation require observed durations")
        durations.append(row.duration_minutes)
    return durations


def fit(appointments: list[Appointment], algorithm: str = DEFAULT_ALGORITHM) -> Model:
    if not appointments:
        raise ValueError("training requires at least one observed appointment")
    appointments = sorted(
        appointments,
        key=lambda row: (*row.input_values(), row.label_day, row.duration_minutes or 0),
    )
    matrix = design_matrix(appointments)
    target = np.log(observed_durations(appointments))
    if algorithm == "xgboost":
        training = xgb.DMatrix(matrix, label=target, feature_names=list(FEATURE_NAMES), nthread=1)
        booster = xgb.train(
            {
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "device": "cpu",
                "seed": 42,
                "nthread": 1,
                "max_depth": 3,
                "eta": 0.06,
                "min_child_weight": 5,
            },
            training,
            num_boost_round=120,
        )
        return Model(booster)
    if algorithm != "ridge":
        raise ValueError(f"unsupported model algorithm: {algorithm}")

    penalty = np.eye(len(FEATURE_NAMES))
    penalty[0, 0] = 0  # Leave the intercept unpenalized.
    coefficients, *_ = np.linalg.lstsq(
        np.vstack([matrix, penalty]),
        np.concatenate([target, np.zeros(len(FEATURE_NAMES))]),
        rcond=None,
    )
    return Model(coefficients)


def predict(appointments: list[Appointment], model: Model) -> np.ndarray:
    matrix = design_matrix(appointments)
    if isinstance(model.estimator, xgb.Booster):
        data = xgb.DMatrix(matrix, feature_names=list(FEATURE_NAMES), nthread=1)
        log_durations = model.estimator.predict(data).astype(float)
    else:
        log_durations = matrix @ model.estimator
    with np.errstate(over="ignore", under="ignore"):
        durations = np.exp(log_durations)
    if not np.all(np.isfinite(durations) & (durations > 0)):
        raise ValueError("model produced a duration outside the supported numeric range")
    return durations


def summarize_batch(rows: list[Appointment]) -> dict[str, float]:
    return {
        "mean_start_hour": fmean(row.start_hour for row in rows),
        "mean_item_count": fmean(row.item_count for row in rows),
        "materials_ready_share": fmean(row.materials_ready for row in rows),
        "weekend_share": fmean(row.day.weekday() >= 5 for row in rows),
        **{
            f"{category}_share": fmean(row.repair_kind == category for row in rows)
            for category in CATEGORIES
        },
    }


def write_model(
    path: Path, appointments: list[Appointment], algorithm: str = DEFAULT_ALGORITHM,
) -> None:
    fitted = fit(appointments, algorithm)
    digest = hashlib.sha256()
    for row in sorted(
        (*record.input_values(), record.duration_minutes, record.label_day.isoformat())
        for record in appointments
    ):
        digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))
    model = {
        "version": MODEL_VERSION,
        "algorithm": fitted.algorithm,
        "features": FEATURE_NAMES,
        "training": {
            "dataset_sha256": digest.hexdigest(),
            "rows": len(appointments),
            "appointment_from": min(row.day for row in appointments).isoformat(),
            "appointment_through": max(row.day for row in appointments).isoformat(),
            "observed_through": max(row.label_day for row in appointments).isoformat(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "xgboost": xgb.__version__,
            "median_duration_minutes": median(observed_durations(appointments)),
            "feature_summary": summarize_batch(appointments),
        },
    }
    if isinstance(fitted.estimator, xgb.Booster):
        model["booster_json"] = fitted.estimator.save_raw(raw_format="json").decode("utf-8")
    else:
        model["coefficients"] = fitted.estimator.tolist()
    with atomic_text(path) as stream:
        stream.write(json.dumps(model, indent=2, allow_nan=False) + "\n")


def read_model(path: Path) -> Model:
    model = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(model, dict)
        or type(model.get("version")) is not int
        or model["version"] not in (1, 2, MODEL_VERSION)
        or model.get("features") != list(FEATURE_NAMES)
    ):
        raise ValueError("model version or feature schema is incompatible")
    training = None if model["version"] == 1 else model.get("training")
    if model["version"] >= 2 and not isinstance(training, dict):
        raise ValueError("model training metadata is missing")
    algorithm = model.get("algorithm") if model["version"] == MODEL_VERSION else "ridge"
    if algorithm == "xgboost":
        serialized = model.get("booster_json")
        if not isinstance(serialized, str):
            raise ValueError("XGBoost model data is missing")
        booster = xgb.Booster()
        booster.load_model(bytearray(serialized.encode("utf-8")))
        booster.set_param({"device": "cpu", "nthread": 1})
        if booster.feature_names != list(FEATURE_NAMES):
            raise ValueError("XGBoost model feature schema is incompatible")
        return Model(booster, training)
    if algorithm != "ridge":
        raise ValueError("model algorithm is unsupported")
    coefficients = np.asarray(model.get("coefficients"), dtype=float)
    if coefficients.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(coefficients)):
        raise ValueError("model coefficients are invalid")
    return Model(coefficients, training)


def error_metrics(errors: list[float], actuals: list[float]) -> dict[str, float | None]:
    scale = max(abs(error) for error in errors) or 1
    rmse = scale * math.sqrt(fmean((error / scale) ** 2 for error in errors))
    variation = pstdev(actuals)
    normalized_rmse = rmse / variation if variation else math.inf
    r_squared = 1 - normalized_rmse * normalized_rmse
    return {
        "mae_minutes": round(fmean(abs(error) for error in errors), 3),
        "rmse_minutes": round(rmse, 3),
        "bias_minutes": round(fmean(errors), 3),
        "r_squared": round(r_squared, 4) if math.isfinite(r_squared) else None,
    }


def monitor_batch(
    appointments: list[Appointment], model: Model, *, with_actuals: bool,
) -> dict:
    if model.training is None:
        raise ValueError("monitoring requires a model artifact with training metadata")
    training_rows = model.training.get("rows")
    observed_through = model.training.get("observed_through")
    baseline = model.training.get("median_duration_minutes")
    if (
        type(training_rows) is not int or training_rows < 1
        or not isinstance(observed_through, str)
        or type(baseline) not in (int, float) or not math.isfinite(baseline) or baseline <= 0
    ):
        raise ValueError("model reference metadata is invalid")
    current = summarize_batch(appointments)
    reference = model.training.get("feature_summary")
    if (
        not isinstance(reference, dict)
        or reference.keys() != current.keys()
        or not all(type(value) in (float, int) and math.isfinite(value) for value in reference.values())
    ):
        raise ValueError("model reference summary is invalid")
    predictions = predict(appointments, model)
    report = {
        "algorithm": model.algorithm,
        "rows": len(appointments),
        "appointment_from": min(row.day for row in appointments).isoformat(),
        "appointment_through": max(row.day for row in appointments).isoformat(),
        "training_rows": training_rows,
        "training_observed_through": observed_through,
        "mean_predicted_minutes": round(fmean(predictions), 3),
        "feature_drift": {
            feature: {
                "training": round(reference[feature], 6),
                "batch": round(value, 6),
                "difference": round(value - reference[feature], 6),
            }
            for feature, value in current.items()
        },
    }
    if with_actuals:
        actuals = observed_durations(appointments)
        report["model"] = error_metrics([
            float(prediction) - actual for prediction, actual in zip(predictions, actuals, strict=True)
        ], actuals)
        report["median_baseline"] = error_metrics([baseline - actual for actual in actuals], actuals)
    return report


def backtest(
    appointments: list[Appointment], folds: int = 3, algorithm: str = DEFAULT_ALGORITHM,
) -> dict:
    days = sorted({row.day for row in appointments})
    if folds < 1 or len(days) < 2 or len(days) - len(days) // 2 < folds:
        raise ValueError("use at least one fold and enough distinct dates for every test fold")

    # Reserve the earliest half of the dates for the first training window.
    test_start = len(days) // 2
    test_size = len(days) - test_start
    results = []
    all_actuals = []
    all_errors = []
    all_baseline_errors = []

    for fold in range(folds):
        first_day = days[test_start + test_size * fold // folds]
        last_day = days[test_start + test_size * (fold + 1) // folds - 1]
        training = [row for row in appointments if row.label_day < first_day]
        if not training:
            raise ValueError(f"no durations were available before the {first_day} test window")
        testing = [row for row in appointments if first_day <= row.day <= last_day]
        actuals = observed_durations(testing)
        baseline = median(observed_durations(training))
        predictions = predict(testing, fit(training, algorithm))
        errors = [float(prediction) - actual for prediction, actual in zip(predictions, actuals)]
        baseline_errors = [baseline - actual for actual in actuals]
        all_actuals.extend(actuals)
        all_errors.extend(errors)
        all_baseline_errors.extend(baseline_errors)
        results.append({
            "train_through": max(row.day for row in training).isoformat(),
            "observed_through": max(row.label_day for row in training).isoformat(),
            "test_from": first_day.isoformat(),
            "test_through": last_day.isoformat(),
            "train_rows": len(training),
            "test_rows": len(testing),
            "model": error_metrics(errors, actuals),
            "median_baseline": error_metrics(baseline_errors, actuals),
        })

    return {
        "algorithm": algorithm,
        "folds": results,
        "overall": {
            "test_rows": len(all_errors),
            "model": error_metrics(all_errors, all_actuals),
            "median_baseline": error_metrics(all_baseline_errors, all_actuals),
        },
    }
