
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DATA_PATH = Path("data/raw/metr-la.h5")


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

    return pd.DataFrame(
        values,
        index=timestamps,
        columns=sensors
    )


def main():
    df = load_data()

    zero_mask = df.eq(0)

    total = df.size
    zero_count = int(zero_mask.sum().sum())

    print("=" * 60)
    print("METR-LA ZERO-VALUE ANALYSIS")
    print("=" * 60)

    print(f"\nTotal measurements: {total:,}")
    print(f"Zero measurements: {zero_count:,}")
    print(f"Non-zero measurements: {total - zero_count:,}")
    print(f"Zero percentage: {zero_count / total * 100:.2f}%")

    print("\nZero readings by sensor (top 15):")

    sensor_zeros = zero_mask.sum().sort_values(
        ascending=False
    )

    sensor_report = pd.DataFrame({
        "zero_count": sensor_zeros,
        "zero_percentage": (
            sensor_zeros / len(df) * 100
        )
    })

    print(sensor_report.head(15).round(2))

    print("\nObservations containing at least one zero:")
    print(int(zero_mask.any(axis=1).sum()))

    print("\nObservations where all sensors are zero:")
    print(int(zero_mask.all(axis=1).sum()))

    print("\nZero readings by month:")
    monthly_zeros = zero_mask.sum(axis=1).resample("ME").sum()
    print(monthly_zeros)

    Path("results").mkdir(exist_ok=True)

    sensor_report.to_csv(
        "results/sensor_missingness.csv"
    )

    print("\nSaved: results/sensor_missingness.csv")


if __name__ == "__main__":
    main()
