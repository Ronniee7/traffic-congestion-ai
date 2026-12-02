from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path("data/processed/traffic_features.pkl")
MODEL_DIR = Path("models")
RESULTS_PATH = Path("results/model_comparison_15min.csv")
BEST_MODEL_PATH = MODEL_DIR / "best_model_15min.joblib"

TARGET = "target_15min"
EMBARGO = pd.Timedelta(minutes=30)

FEATURES = [
    "sensor_id",
    "speed_lag_0",
    "speed_lag_1",
    "speed_lag_2",
    "speed_lag_3",
    "speed_lag_6",
    "speed_lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12",
    "hour_sin",
    "hour_cos",
    "day_of_week",
]

NUMERIC_FEATURES = FEATURES[1:]


def evaluate(y_true, predictions):
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions),
    }


def create_pipeline(regressor):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "sensor",
                OneHotEncoder(handle_unknown="ignore"),
                ["sensor_id"],
            )
        ],
        remainder="passthrough",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def create_models():
    return {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=2,
            max_samples=0.7,
            random_state=42,
            n_jobs=-1,
        ),

        "XGBoost": xgb.XGBRegressor(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="reg:squarederror",
            eval_metric="mae",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        ),
    }


def main():
    print("Loading engineered dataset...")
    data = pd.read_pickle(DATA_PATH)

    timestamps = np.sort(data.index.unique())

    train_cutoff = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_cutoff = timestamps[int(len(timestamps) * 0.85) - 1]

    train_mask = data.index <= train_cutoff - EMBARGO

    validation_mask = (
        (data.index > train_cutoff)
        & (data.index <= validation_cutoff - EMBARGO)
    )

    test_mask = data.index > validation_cutoff

    required_columns = FEATURES + [TARGET]

    train = data.loc[train_mask].dropna(subset=required_columns)
    validation = data.loc[validation_mask].dropna(
        subset=required_columns
    )
    test = data.loc[test_mask].dropna(subset=required_columns)

    print("\nChronological data split:")
    print("Training cutoff:  ", train_cutoff)
    print("Validation cutoff:", validation_cutoff)
    print(f"Training samples:   {len(train):,}")
    print(f"Validation samples: {len(validation):,}")
    print(f"Test samples:       {len(test):,}")

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("One of the data partitions is empty.")

    X_train = train[FEATURES]
    y_train = train[TARGET]

    results = []

    # Persistence baseline.
    print("\nEvaluating persistence baseline...")

    for partition_name, partition in [
        ("Validation", validation),
        ("Test", test),
    ]:
        scores = evaluate(
            partition[TARGET],
            partition["speed_lag_0"],
        )

        results.append({
            "Partition": partition_name,
            "Model": "Persistence Baseline",
            **scores,
            "Training_seconds": 0,
        })

    # Train and evaluate ML models.
    models = create_models()
    trained_models = {}

    for model_name, regressor in models.items():
        print(f"\n{'=' * 55}")
        print(f"Training {model_name}...")
        print(f"{'=' * 55}")

        pipeline = create_pipeline(regressor)

        start_time = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_seconds = time.perf_counter() - start_time

        trained_models[model_name] = pipeline

        print(f"Training completed in {training_seconds:.2f} seconds.")

        for partition_name, partition in [
            ("Validation", validation),
            ("Test", test),
        ]:
            predictions = pipeline.predict(partition[FEATURES])

            scores = evaluate(
                partition[TARGET],
                predictions,
            )

            results.append({
                "Partition": partition_name,
                "Model": model_name,
                **scores,
                "Training_seconds": round(training_seconds, 2),
            })

            print(
                f"{partition_name}: "
                f"MAE={scores['MAE']:.4f}, "
                f"RMSE={scores['RMSE']:.4f}, "
                f"R2={scores['R2']:.4f}"
            )

    results_df = pd.DataFrame(results)

    # Select the winner using validation MAE only.
    validation_results = results_df[
        results_df["Partition"] == "Validation"
    ]

    best_row = validation_results.loc[
        validation_results["MAE"].idxmin()
    ]

    best_model_name = best_row["Model"]

    print("\n" + "=" * 55)
    print("MODEL SELECTION")
    print("=" * 55)
    print("Best validation model:", best_model_name)
    print(f"Validation MAE: {best_row['MAE']:.4f}")

    best_model = trained_models.get(best_model_name)

    if best_model is None:
        raise RuntimeError(
            "The persistence baseline cannot be saved as an ML model."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, BEST_MODEL_PATH)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\nFull comparison:")
    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved best model:", BEST_MODEL_PATH)
    print("Saved comparison:", RESULTS_PATH)
    print("\nModel comparison completed successfully.")


if __name__ == "__main__":
    main()