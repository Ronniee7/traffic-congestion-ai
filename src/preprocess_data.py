
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DATA_PATH = Path("data/raw/metr-la.h5")
OUTPUT_PATH = Path("data/processed/traffic_features.pkl")

SELECTED_SENSOR_COUNT = 20

LAGS = [0, 1, 2, 3, 6, 12]
ROLLING_WINDOWS = [3, 6, 12]

HORIZONS = {
    "target_5min": 1,
    "target_15min": 3,
    "target_30min": 6,
}


def load_data():
    with h5py.File(DATA_PATH, "r") as file:
        group = file["df"]

        sensors = [
            value.decode("utf-8")
            for value in group["axis0"][:]
        ]

        timestamps = pd.to_datetime(
            group["axis1"][:],
            unit="ns",
            utc=True
        )

        values = group["block0_values"][:]

    df = pd.DataFrame(
        values,
        index=timestamps,
        columns=sensors
    )

    df.index.name = "timestamp"

    return df


def select_sensors(df):
    missing_rates = df.eq(0).mean()

    selected = (
        missing_rates
        .sort_values()
        .head(SELECTED_SENSOR_COUNT)
        .index
        .tolist()
    )

    print(f"\nSelected {len(selected)} sensors:")
    print(selected)

    return selected


def engineer_sensor_features(series, sensor_id):
    # Convert zero-coded unavailable readings to NaN.
    speed = series.replace(0, np.nan)

    features = pd.DataFrame(index=speed.index)

    features["sensor_id"] = sensor_id

    # Historical speed features.
    for lag in LAGS:
        features[f"speed_lag_{lag}"] = speed.shift(lag)

    # Rolling averages include only the current and past readings.
    for window in ROLLING_WINDOWS:
        features[f"rolling_mean_{window}"] = (
            speed.rolling(
                window=window,
                min_periods=window
            ).mean()
        )

    # Time-based features.
    minutes = (
        speed.index.hour * 60
        + speed.index.minute
    )

    features["hour_sin"] = np.sin(
        2 * np.pi * minutes / 1440
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * minutes / 1440
    )

    features["day_of_week"] = speed.index.day_of_week

    # Future prediction targets.
    for name, steps in HORIZONS.items():
        features[name] = speed.shift(-steps)

    return features


def main():
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading METR-LA dataset...")
    df = load_data()

    print("Original shape:", df.shape)

    selected_sensors = select_sensors(df)

    print("\nEngineering features...")

    datasets = []

    for sensor in selected_sensors:
        sensor_features = engineer_sensor_features(
            df[sensor],
            sensor
        )

        datasets.append(sensor_features)

    combined = pd.concat(datasets)

    combined.index.name = "timestamp"

    # Retain rows with valid historical input features.
    feature_columns = [
        f"speed_lag_{lag}" for lag in LAGS
    ] + [
        f"rolling_mean_{window}"
        for window in ROLLING_WINDOWS
    ] + [
        "hour_sin",
        "hour_cos",
        "day_of_week",
    ]

    combined = combined.dropna(
        subset=feature_columns
    )

    print("\nFeature dataset shape:", combined.shape)

    print("\nMissing values by target:")
    for target in HORIZONS:
        print(
            target,
            combined[target].isna().sum()
        )

    print("\nFeature columns:")
    print(feature_columns)

    print("\nTarget columns:")
    print(list(HORIZONS.keys()))

    combined.to_pickle(OUTPUT_PATH)

    print("\nSaved processed dataset:")
    print(OUTPUT_PATH)

    print("\nPreview:")
    print(combined.head())

    print("\nFeature engineering completed successfully.")


if __name__ == "__main__":
    main()
