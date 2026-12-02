
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


DATA_PATH = Path("data/processed/traffic_features.pkl")
MODEL_PATH = Path("models/best_model_15min.joblib")

RESULTS_DIR = Path("results")
PREDICTIONS_PATH = RESULTS_DIR / "congestion_predictions.csv"
METRICS_PATH = RESULTS_DIR / "congestion_metrics.csv"
MATRIX_PATH = RESULTS_DIR / "congestion_confusion_matrix.csv"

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

CLASS_ORDER = [
    "Severe",
    "Heavy",
    "Moderate",
    "Free-flow",
]


def classify_speed(speed, free_flow_speed):
    ratio = speed / free_flow_speed

    if ratio < 0.40:
        return "Severe"
    elif ratio < 0.60:
        return "Heavy"
    elif ratio < 0.80:
        return "Moderate"
    else:
        return "Free-flow"


def main():
    print("Loading dataset and trained XGBoost model...")

    data = pd.read_pickle(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    timestamps = np.sort(data.index.unique())

    train_cutoff = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_cutoff = timestamps[int(len(timestamps) * 0.85) - 1]

    train_mask = data.index <= train_cutoff - EMBARGO
    test_mask = data.index > validation_cutoff

    # Calculate each sensor's free-flow reference
    # using training-period observations only.
    training_data = data.loc[train_mask].dropna(
        subset=["sensor_id", "speed_lag_0"]
    )

    free_flow = (
        training_data.groupby("sensor_id")["speed_lag_0"]
        .quantile(0.85)
    )

    print(f"\nFree-flow references calculated for {len(free_flow)} sensors.")

    # Prepare the held-out test set.
    test = data.loc[test_mask].dropna(
        subset=FEATURES + [TARGET]
    ).copy()

    # Keep only sensors with a valid reference.
    test = test[test["sensor_id"].isin(free_flow.index)].copy()

    print(f"Test samples: {len(test):,}")

    # Generate numerical speed predictions.
    print("\nGenerating 15-minute speed predictions...")

    predictions = model.predict(test[FEATURES])

    test["actual_speed"] = test[TARGET]
    test["predicted_speed"] = predictions

    test["free_flow_speed"] = (
        test["sensor_id"].map(free_flow)
    )

    # Predicted and actual speeds are compared against
    # the same training-derived sensor reference.
    test["actual_ratio"] = (
        test["actual_speed"] / test["free_flow_speed"]
    )

    test["predicted_ratio"] = (
        test["predicted_speed"] / test["free_flow_speed"]
    )

    test["actual_congestion"] = [
        classify_speed(speed, reference)
        for speed, reference in zip(
            test["actual_speed"],
            test["free_flow_speed"],
        )
    ]

    test["predicted_congestion"] = [
        classify_speed(speed, reference)
        for speed, reference in zip(
            test["predicted_speed"],
            test["free_flow_speed"],
        )
    ]

    y_true = test["actual_congestion"]
    y_pred = test["predicted_congestion"]

    # Classification metrics.
    accuracy = accuracy_score(y_true, y_pred)

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average="weighted",
        zero_division=0,
    )

    print("\nCONGESTION CLASSIFICATION RESULTS")
    print("=" * 55)

    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Macro precision:{macro_precision:.4f}")
    print(f"Macro recall:   {macro_recall:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1:    {weighted_f1:.4f}")

    print("\nDetailed classification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=CLASS_ORDER,
            zero_division=0,
        )
    )

    # Confusion matrix.
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_ORDER,
        columns=CLASS_ORDER,
    )

    print("\nConfusion matrix:")
    print(matrix_df)

    # Class distribution.
    print("\nActual congestion distribution:")
    print(y_true.value_counts(normalize=True).mul(100).round(2))

    print("\nPredicted congestion distribution:")
    print(y_pred.value_counts(normalize=True).mul(100).round(2))

    # Save outputs.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_columns = [
        "sensor_id",
        "actual_speed",
        "predicted_speed",
        "free_flow_speed",
        "actual_ratio",
        "predicted_ratio",
        "actual_congestion",
        "predicted_congestion",
    ]

    test[output_columns].to_csv(
        PREDICTIONS_PATH,
        index_label="timestamp",
    )

    pd.DataFrame([{
        "Accuracy": accuracy,
        "Macro_Precision": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1,
        "Test_Samples": len(test),
    }]).to_csv(METRICS_PATH, index=False)

    matrix_df.to_csv(MATRIX_PATH)

    print("\nSaved outputs:")
    print(PREDICTIONS_PATH)
    print(METRICS_PATH)
    print(MATRIX_PATH)

    print("\nCongestion classification completed successfully.")


if __name__ == "__main__":
    main()
