# AI-Based Traffic Congestion Prediction and Intelligent Route Recommendation System

An applied machine-learning project that forecasts short-term traffic speed from historical METR-LA observations, classifies congestion relative to sensor-specific free-flow speeds, and evaluates route choices on an illustrative road graph. A Streamlit dashboard presents the stored results and allows historical-data prediction demonstrations.

> **Scope:** This project is an academic historical-data study. Predictions are not live traffic forecasts. Its six-node routing network, edge distances, and sensor-to-edge assignments are illustrative assumptions, not actual Los Angeles road topology or mapped distances.

## Problem statement and objectives

Traffic conditions vary over time, and a route that is fast under current conditions may not remain fast. This project investigates whether recent sensor-speed history can support short-horizon speed prediction and whether those predictions can inform simple route comparisons.

The objectives are to:

- Explore METR-LA measurements and their zero-coded missing observations.
- Build leakage-conscious, chronological prediction experiments.
- Compare a persistence baseline with Linear Regression, Random Forest, and XGBoost.
- Evaluate XGBoost at 5-, 15-, and 30-minute horizons.
- Convert 15-minute speed estimates into project-defined congestion categories.
- Compare current-speed and prediction-informed route choices on a small illustrative graph.
- Present existing results through an interactive Streamlit dashboard.

## Dataset and attribution

The project uses the **METR-LA** traffic-speed dataset, distributed with the [DCRNN project](https://github.com/liyaguang/DCRNN). The source measurements cover Los Angeles from **March to June 2012**, at five-minute intervals, across 207 sensors. In the processed file currently used by this project, timestamps range from 2012-03-01 01:25 UTC to 2012-06-27 23:55 UTC.

Please cite the source work when reusing the dataset:

> Y. Li, R. Yu, C. Shahabi, and Y. Liu, “Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting,” ICLR 2018. [Paper](https://arxiv.org/abs/1707.01926) · [DCRNN repository](https://github.com/liyaguang/DCRNN)

The raw HDF5 file and processed pickle are local data assets and are excluded by the repository's ignore rules. Obtain METR-LA from its source and place it at `data/raw/metr-la.h5` before running preprocessing. Do not treat generated predictions or the dashboard as current road information.

## Capabilities

- Inspect sensor measurements and analyze missing/zero-reading patterns.
- Engineer lagged, rolling, and time-of-day features.
- Compare three regression models against persistence on a held-out chronological test period.
- Evaluate separate XGBoost pipelines at three prediction horizons.
- Evaluate congestion classification with per-class confusion counts and macro metrics.
- Demonstrate shortest-path routing based on current and predicted sensor speeds.
- Compare all 15 unordered node pairs across valid test timestamps.
- Explore model, congestion, prediction, and routing results in a six-page dashboard.

## Project layout

```text
traffic-congestion-ai/
├── dashboard/
│   ├── app.py
│   └── utils/
│       └── data_loader.py
├── data/
│   ├── raw/                         # Local, ignored source HDF5 dataset
│   └── processed/                   # Local, ignored engineered-feature pickle
├── docs/                            # Project material
├── models/
│   ├── best_model_5min.joblib
│   ├── best_model_15min.joblib
│   └── best_model_30min.joblib
├── notebooks/                       # Exploratory notebooks
├── results/
│   ├── figures/
│   └── *.csv                        # Recorded analysis and evaluation outputs
├── src/
│   ├── analyze_missing.py
│   ├── analyze_zero_patterns.py
│   ├── classify_congestion.py
│   ├── evaluate_horizons.py
│   ├── evaluate_routing.py
│   ├── evaluate_routing_pairs.py
│   ├── inspect_data.py
│   ├── preprocess_data.py
│   ├── route_recommendation.py
│   ├── train_models.py
│   └── visualize_data.py
├── requirements.txt
└── README.md
```

The three trained horizon pipelines and recorded result CSVs are tracked. The raw and processed datasets are not. Existing figures are in `results/figures/`; `src/visualize_data.py` can regenerate them from the raw dataset.

## Data preparation and feature engineering

`src/preprocess_data.py` loads `data/raw/metr-la.h5`, ranks sensors by the proportion of zero readings, and selects the 20 sensors with the lowest such rate. Zero readings are treated as unavailable: the preprocessing code converts them to `NaN` in its working copy rather than changing the raw HDF5 file.

For each selected sensor, it creates:

- Speed lags at 0, 1, 2, 3, 6, and 12 five-minute steps.
- Rolling means over 3, 6, and 12 readings, requiring a complete window.
- Daily-cycle sine and cosine features and the day of week.
- Future speed targets shifted by 1, 3, and 6 steps for 5-, 15-, and 30-minute prediction.

Rows missing historical model features are removed. During each model evaluation, rows missing the required target are also excluded from that partition. The scripts do not interpolate or replace unavailable speeds with fabricated observations.

## Chronological evaluation design

`src/train_models.py` and `src/evaluate_horizons.py` sort the unique timestamps and define cutoffs at the 70th and 85th percentile positions. The split is chronological, not randomized:

- **Training:** at or before the 70% cutoff minus a 30-minute embargo.
- **Validation:** after the 70% cutoff and at or before the 85% cutoff minus a 30-minute embargo.
- **Test:** after the 85% cutoff.

The embargo avoids using observations immediately adjacent to the split boundaries. Model selection in the 15-minute comparison uses validation MAE; the test partition is held out for reporting.

## Models and methodology

The 15-minute experiment compares:

1. **Persistence Baseline:** uses the current observed `speed_lag_0` as the future speed estimate.
2. **Linear Regression**
3. **Random Forest Regressor**
4. **XGBoost Regressor**

The learned models use a scikit-learn pipeline: `sensor_id` is one-hot encoded with unseen sensor IDs ignored, and remaining features pass through to the regressor. The Random Forest and XGBoost settings are defined in `src/train_models.py`. The three horizon models use the XGBoost configuration in `src/evaluate_horizons.py`; each horizon is fit against its corresponding future-speed target.

Regression results use:

- **MAE** — mean absolute error in speed units (lower is better).
- **RMSE** — root mean squared error in speed units (lower is better).
- **R²** — coefficient of determination (higher is better).

## Congestion classification

`src/classify_congestion.py` applies the 15-minute XGBoost speed pipeline. Each sensor's free-flow reference is its 85th-percentile `speed_lag_0` value calculated from the training period only. Actual and predicted 15-minute speeds are divided by that same sensor-specific reference and assigned these **project-defined operational thresholds**:

| Speed / free-flow reference | Category |
|---|---|
| `< 0.40` | Severe |
| `0.40` to `< 0.60` | Heavy |
| `0.60` to `< 0.80` | Moderate |
| `>= 0.80` | Free-flow |

These thresholds are not official traffic standards. Accuracy, macro precision, macro recall, macro F1, and a confusion matrix are recorded. The held-out records are imbalanced, with Free-flow much more common than the other classes; therefore, accuracy alone does not describe performance on the less frequent classes.

## Route recommendation and experiment

`src/route_recommendation.py` defines an undirected graph with nodes A–F and eight edges. The edge distances are illustrative miles, and sensor speeds are treated as miles per hour. A fixed METR-LA sensor is assigned to each edge. The recommendation compares shortest paths using edge travel time:

```text
edge travel time in minutes = edge distance / sensor speed × 60
```

Speeds are bounded below by 1 mph for this calculation. The dashboard uses actual historical feature rows for all eight assigned sensors and the saved 15-minute model. The six-node graph, distances, and sensor-to-edge mappings are simplifying assumptions; they do not represent actual Los Angeles road topology or validated road distances.

`src/evaluate_routing_pairs.py` compares current-speed and prediction-informed route selections for all 15 unordered node pairs. It requires valid features and actual future targets for the eight route sensors at a timestamp, then evaluates both selected routes against the same realized 15-minute-ahead speeds. This is a limited experiment on an illustrative graph, not evidence that the method improves real-world routing.

## Dashboard

Run the app from the repository root with `streamlit run dashboard/app.py`. The pages are:

- **Overview:** project context, key dataset/model counts, multi-horizon test results, and the historical hourly-speed figure.
- **Traffic Predictions:** select a sensor and 5-, 15-, or 30-minute horizon to run the corresponding saved pipeline on the latest valid historical feature row.
- **Model Performance:** validation/test metrics for the four 15-minute comparators and the multi-horizon table.
- **Congestion Analysis:** classification metrics, confusion matrix, and actual/predicted class distributions.
- **Route Intelligence:** select historical timestamp, origin, and destination to compare current-speed and predicted-speed shortest routes.
- **Routing Experiments:** all-pairs summary and a bounded, optional detail view.

CSV, pickle, and model loading is centralized in `dashboard/utils/data_loader.py`, using Streamlit's data/resource caches. The dashboard's predictions are demonstrations on **historical** observations, not live forecasts. Files excluded by `.gitignore` must be available locally for all pages that depend on them.

## Installation and use (Windows PowerShell)

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the source METR-LA HDF5 file at `data/raw/metr-la.h5`. Then build the local processed feature file:

```powershell
python src\preprocess_data.py
```

Launch the dashboard:

```powershell
streamlit run dashboard\app.py
```

The dashboard also expects the saved models and recorded result CSVs under `models/` and `results/`. The tracked model artifacts are included in this repository; the raw and processed datasets are not.

## Reproducing experiments

Run commands from the repository root. Start with the raw dataset in place:

```powershell
python src\inspect_data.py
python src\analyze_missing.py
python src\analyze_zero_patterns.py
python src\visualize_data.py
python src\preprocess_data.py
python src\train_models.py
python src\evaluate_horizons.py
python src\classify_congestion.py
python src\evaluate_routing.py
python src\evaluate_routing_pairs.py
python src\route_recommendation.py
```

These scripts train models or write result files. Run them only when intentionally reproducing the experiments; they are not needed to launch the dashboard when the required local inputs, models, figures, and results are already available. The project validation does not retrain the models or regenerate results.

## Recorded results

The tables below reproduce the project's existing result CSV values. Regression errors are in the dataset's speed units.

### 15-minute model comparison (test partition)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence Baseline | 3.0443 | 5.9651 | 0.7526 |
| Linear Regression | 2.9750 | 5.6584 | 0.7774 |
| Random Forest | 2.6491 | 5.1570 | 0.8151 |
| XGBoost | 2.6047 | 5.0575 | 0.8222 |

### XGBoost multi-horizon test performance

| Horizon | MAE | RMSE | R² |
|---|---:|---:|---:|
| 5 minutes | 2.0470 | 3.6191 | 0.9088 |
| 15 minutes | 2.6047 | 5.0575 | 0.8222 |
| 30 minutes | 3.1014 | 6.0774 | 0.7439 |

### 15-minute congestion classification

| Metric | Result |
|---|---:|
| Accuracy | 0.9297 |
| Macro precision | 0.6852 |
| Macro recall | 0.6498 |
| Macro F1 | 0.6636 |

Free-flow is the majority class, so the accuracy value should be read alongside the macro metrics and confusion matrix.

### All-pairs routing experiment

| Measure | Recorded result |
|---|---:|
| Origin-destination pairs | 15 |
| Valid historical timestamps | 4,616 |
| Comparisons | 69,240 |
| Route changes | 2.6488% |
| Mean estimated time saved | 0.003664 minutes |
| Predicted route better | 1.944% |
| Predicted route worse | 0.705% |
| Equal travel time | 97.351% |

The mean estimated savings are very small, and most evaluations produce equal travel time. These results do **not** demonstrate meaningful real-world routing improvement.

## Limitations and future work

- METR-LA is historical and cannot establish current traffic conditions or live forecast performance.
- The modelling table contains 20 selected sensors, not full network coverage.
- Zero-coded unavailable readings and complete rolling windows reduce usable observations; no missing-speed imputation is applied.
- Congestion cutoffs are project-defined and the class distribution is imbalanced.
- The route graph and sensor/edge relationships are illustrative assumptions, not a geographic road network.
- Results come from one chronological holdout and do not establish performance across other cities or time periods.

Potential future work includes using a validated road graph and sensor map, incorporating live traffic feeds only with separate evaluation, testing additional temporal/cross-sensor features, calibrating and externally validating congestion thresholds, and evaluating robustness across multiple chronological periods.
