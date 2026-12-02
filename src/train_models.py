from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path("data/processed/traffic_features.pkl")
MODEL_PATH = Path("models/linear_regression_15min.joblib")
RESULTS_PATH = Path("results/model_comparison_15min.csv")

TARGET = "target_15min"
HORIZON = pd.Timedelta(minutes=15)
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


def evaluate(y_true, predictions):
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions),
    }


def main():
    print("Loading engineered dataset...")
    data = pd.read_pickle(DATA_PATH)

    timestamps = np.sort(data.index.unique())

    train_cutoff = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_cutoff = timestamps[int(len(timestamps) * 0.85) - 1]

    print("\nChronological split boundaries:")
    print("Training cutoff:  ", train_cutoff)
    print("Validation cutoff:", validation_cutoff)

    # Keep all sensors at a timestamp in the same partition.
    train_mask = data.index <= train_cutoff - EMBARGO

    validation_mask = (
        (data.index > train_cutoff)
        & (data.index <= validation_cutoff - EMBARGO)
    )

    test_mask = data.index > validation_cutoff

    def prepare_partition(mask):
        return data.loc[mask].dropna(
            subset=FEATURES + [TARGET]
        )

    train = prepare_partition(train_mask)
    validation = prepare_partition(validation_mask)
    test = prepare_partition(test_mask)

    print("\nUsable samples:")
    print(f"Training:   {len(train):,}")
    print(f"Validation: {len(validation):,}")
    print(f"Testing:    {len(test):,}")

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("One of the data partitions is empty.")

    X_train = train[FEATURES]
    y_train = train[TARGET]

    categorical_features = ["sensor_id"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "sensor",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            )
        ],
        remainder="passthrough",
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    print("\nTraining Linear Regression...")
    model.fit(X_train, y_train)

    results = []

    partitions = {
        "Validation": validation,
        "Test": test,
    }

    for partition_name, partition in partitions.items():
        X = partition[FEATURES]
        y = partition[TARGET]

        # Baseline: assume future speed equals current speed.
        baseline_predictions = partition["speed_lag_0"]

        # Machine learning model.
        model_predictions = model.predict(X)

        for model_name, predictions in [
            ("Persistence Baseline", baseline_predictions),
            ("Linear Regression", model_predictions),
        ]:
            scores = evaluate(y, predictions)

            results.append({
                "Partition": partition_name,
                "Model": model_name,
                **scores,
            })

    results_df = pd.DataFrame(results)

    print("\nModel evaluation:")
    print(results_df.to_string(index=False))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\nSaved model:", MODEL_PATH)
    print("Saved results:", RESULTS_PATH)
    print("\nTraining and evaluation completed.")


if __name__ == "__main__":
    main()