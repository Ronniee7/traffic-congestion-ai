
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path("data/processed/traffic_features.pkl")
RESULTS_PATH = Path("results/horizon_comparison.csv")
MODEL_DIR = Path("models")

HORIZONS = {
    "5 minutes": "target_5min",
    "15 minutes": "target_15min",
    "30 minutes": "target_30min",
}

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


def create_model():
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

    regressor = xgb.XGBRegressor(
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
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


def evaluate(y_true, predictions):
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions),
    }


def main():
    print("Loading processed traffic dataset...")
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

    print("\nChronological split:")
    print("Training cutoff:  ", train_cutoff)
    print("Validation cutoff:", validation_cutoff)

    results = []

    for horizon_name, target in HORIZONS.items():
        print("\n" + "=" * 55)
        print(f"Evaluating {horizon_name} prediction")
        print("=" * 55)

        required = FEATURES + [target]

        train = data.loc[train_mask].dropna(subset=required)
        validation = data.loc[validation_mask].dropna(subset=required)
        test = data.loc[test_mask].dropna(subset=required)

        print(f"Training samples:   {len(train):,}")
        print(f"Validation samples: {len(validation):,}")
        print(f"Test samples:       {len(test):,}")

        if min(len(train), len(validation), len(test)) == 0:
            raise ValueError(f"Empty partition for {horizon_name}")

        model = create_model()

        start = time.perf_counter()
        model.fit(train[FEATURES], train[target])
        training_seconds = time.perf_counter() - start

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / f"best_model_{target.replace('target_', '', 1)}.joblib"
        joblib.dump(model, model_path)
        print(f"Saved model: {model_path}")

        print(f"Training time: {training_seconds:.2f} seconds")

        for partition_name, partition in [
            ("Validation", validation),
            ("Test", test),
        ]:
            predictions = model.predict(partition[FEATURES])

            scores = evaluate(
                partition[target],
                predictions,
            )

            results.append({
                "Horizon": horizon_name,
                "Partition": partition_name,
                "Target": target,
                "Samples": len(partition),
                "Training_seconds": round(training_seconds, 2),
                **scores,
            })

            print(
                f"{partition_name}: "
                f"MAE={scores['MAE']:.4f}, "
                f"RMSE={scores['RMSE']:.4f}, "
                f"R2={scores['R2']:.4f}"
            )

    results_df = pd.DataFrame(results)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\n" + "=" * 65)
    print("MULTI-HORIZON COMPARISON")
    print("=" * 65)
    print(
        results_df[
            [
                "Horizon",
                "Partition",
                "Samples",
                "MAE",
                "RMSE",
                "R2",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", RESULTS_PATH)
    print("Multi-horizon evaluation completed successfully.")


if __name__ == "__main__":
    main()
