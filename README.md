# Service Time

Service Time estimates how many minutes a logistics service stop will take using information available before work begins. A duration estimate can help size appointment windows and plan schedules. The demo uses synthetic repair appointments from a fictional community workshop and runs the full batch workflow from training and backtesting to prediction and monitoring.

## Benchmark results

**XGBoost reduced mean absolute error by 63.3%, from 9.009 to 3.305 minutes, and raised R² from −0.0072 to 0.8426.** The median baseline’s MAE was 2.73× the XGBoost model’s MAE.

| Model | MAE ↓ (min) | RMSE ↓ (min) | Signed bias (min) | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Median of each fold’s training set | 9.009 | 11.245 | −0.733 | −0.0072 |
| **XGBoost** | **3.305** | **4.446** | **+0.209** | **0.8426** |
| Ridge regression | 6.105 | 10.137 | +0.367 | 0.7637 |

The benchmark uses seed 42 and pools predictions for **420 held-out synthetic appointments** across three expanding test windows. MAE measures typical absolute error, RMSE gives larger errors more weight, and positive signed bias indicates overestimation. R² measures performance relative to the mean of the observed outcomes in the evaluated set. The reported overall R² is calculated over all held-out rows and is undefined when their observed durations are constant.

Ridge achieves the lowest error in this simulation. The generator models log duration as a sum of feature effects plus noise, which aligns with ridge regression’s assumptions. These results characterize the synthetic benchmark. Operational accuracy requires evaluation on representative service-stop data.

## How the pipeline works

```mermaid
flowchart LR
    A["Scheduled stops and available outcomes"] --> B["Validate schema and derive features"]
    B --> C["Fit model and record training reference"]
    B --> D["Backtest on later dates"]
    C --> E["Score new stops using the saved model"]
    E --> F["Monitor feature drift and prediction errors"]
```

The scoring inputs are the scheduled date and hour, work category, item count, and material readiness. The feature builder derives a weekend indicator, encodes the category, and transforms the item count. Training and scoring share the same feature definitions and order. Observed duration is the training label. Use `observed_date` to represent the day that label became available.

### Concepts from the original pipeline

| Concept | How it appears in this release |
| --- | --- |
| **Feature spine and point-in-time joins** | The original built one row per service stop, joined request-time inputs with history-derived features, and reused the schema for training and scoring. The demo keeps one row per appointment and a shared feature builder. Historical aggregates such as recency-weighted duration and workload context are documented design patterns for a richer feature pipeline. |
| **Chronological development and evaluation** | The original used time-ordered train, validation, and test data alongside rolling backtests. The demo uses expanding-window backtests and an explicit label-availability cutoff, so a duration that arrives late cannot enter an earlier training window. |
| **Preprocessing and model selection** | The original evaluated tuned boosted-tree candidates, with training-fitted imputation, upper-tail clipping, and feature-importance diagnostics. The demo uses validated complete inputs, a fixed XGBoost configuration and a ridge comparator. A chronological validation window would support tuning or fitting preprocessing before a final held-out comparison. |
| **Model registry and batch inference** | The original registered model versions and resolved aliases for scheduled scoring. The demo loads an explicit versioned JSON artifact, checks its feature schema, and records the training-data fingerprint and runtime versions. Registry aliases and promotion are deployment integration points. |
| **Data quality, drift, and prediction health** | The demo validates inputs, compares batch feature summaries with a training reference, and computes MAE, RMSE, signed bias, and R² once outcomes arrive. The original also published monitoring reports, routed alerts, and delivered predictions to downstream consumers. The demo writes prediction files through a local batch interface. |

## Quick start

Use CPython 3.13 from the repository root. The dependency lock verifies the NumPy, SciPy, and XGBoost wheel hashes. It includes wheels for Windows x64, Linux with glibc 2.28 or newer on x64 and ARM64, and macOS on x64 and ARM64. Create a virtual environment with `python -m venv .venv` and activate it before installing. See the platform runtime requirements in the [XGBoost installation guide](https://xgboost.readthedocs.io/en/stable/install.html).

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m service_time demo
```

The demo generates 840 appointments across 84 dates in memory. The repository ships without CSV files. Run `python -m service_time demo --algorithm ridge` to reproduce the ridge row on the same dates. The CLI reports both fold-level and pooled metrics as JSON.

## Train and predict from local files

The optional commands below write synthetic CSVs and model artifacts under the ignored `demo_outputs/` folder.

```sh
mkdir demo_outputs
python -m service_time generate demo_outputs/appointments.csv --seed 42
python -m service_time backtest demo_outputs/appointments.csv
python -m service_time train demo_outputs/appointments.csv demo_outputs/model.json --before 2025-02-17
python -m service_time predict demo_outputs/appointments.csv demo_outputs/model.json demo_outputs/predictions.csv
python -m service_time monitor demo_outputs/appointments.csv demo_outputs/model.json
```

The prediction command accepts a CSV with the input columns below and writes those columns plus `predicted_minutes`. The example reuses the generated CSV to demonstrate the file workflow. Use the backtest to measure performance on held-out dates.

| CSV column | Description |
| --- | --- |
| `appointment_date` | Scheduled date in `YYYY-MM-DD` format. The model derives a weekend indicator from this field. |
| `start_hour` | Scheduled local hour from 0 through 23. |
| `repair_kind` | One of `diagnostic`, `tune_up`, or `part_swap`. |
| `item_count` | Positive integer count of items booked. |
| `materials_ready` | `1` when materials are ready, otherwise `0`. |
| `duration_minutes` | Finite positive observed duration. Required for training and backtesting. |
| `observed_date` | Optional date the duration became available, in `YYYY-MM-DD` format. If the column is omitted, the appointment date is used. Supply this field when duration labels can arrive late. |

## Training and scoring details

The default model uses XGBoost gradient-boosted trees with a fixed seed and one CPU thread. To train or backtest a regularized linear model instead, pass `--algorithm ridge`. Both algorithms estimate log duration and exponentiate the result to yield a positive estimate in minutes. The versioned JSON artifact stores the feature schema, fitted model, a SHA-256 fingerprint of the parsed training records, training date range and row count, and runtime versions. The fingerprint summarizes the effective training records without storing individual rows. Output files are replaced after the new contents are written successfully.

Backtesting keeps appointments from the same date together. It reserves the earliest half of appointment dates for initial training and evaluates the later dates in successive folds. Every fold trains only on labels available before the first test date. The optional `train --before` cutoff applies the same rule. Without the cutoff, training uses every labeled row in the input file.

## Batch monitoring

`monitor` compares the input batch with the aggregate feature reference saved during training. It reports changes in mean start hour, mean item count, materials readiness, weekend share, and repair category shares. Add `--with-actuals` to also calculate error metrics against joined outcomes. For a prospective assessment, supply inputs with outcomes and appointment dates later than the last outcome used to fit the model. Share differences are fractions, so `0.10` represents 10 percentage points.

## Reproducibility and deployment scope

The same seed and environment regenerate the same synthetic records. The training artifact records the dependency versions and a fingerprint independent of input row order. With the same environment and training records, repeated training produces identical JSON. Different numerical libraries or hardware may introduce small floating-point differences.

The CLI runs as a single-process batch job and holds each input batch in memory. The checks in this repository cover the file workflow, late labels, repeatable training, schema validation, and interrupted writes. The GitHub Actions workflow runs the test suite and demo on Windows and Linux after publication. The included metrics measure synthetic data. Operational deployment still requires validation on representative data and integration with the target scheduler, storage, and alerting.
