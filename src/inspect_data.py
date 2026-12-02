
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DATA_PATH = Path("data/raw/metr-la.h5")


def load_metr_la(path: Path) -> pd.DataFrame:
    """Load METR-LA traffic measurements from the original HDF5 file."""

    with h5py.File(path, "r") as file:
        group = file["df"]

        sensor_ids = [
            sensor.decode("utf-8")
            for sensor in group["axis0"][:]
        ]

        timestamps = group["axis1"][:]
        values = group["block0_values"][:]

    index = pd.to_datetime(
        timestamps,
        unit="ns",
        utc=True
    )

    df = pd.DataFrame(
        data=values,
        index=index,
        columns=sensor_ids
    )

    df.index.name = "timestamp"

    return df


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("=" * 60)
    print("METR-LA DATASET INSPECTION")
    print("=" * 60)

    df = load_metr_la(DATA_PATH)

    print("\nDataset successfully loaded.")
    print("Shape:", df.shape)

    print("\nFirst five observations:")
    print(df.head())

    print("\nLast five observations:")
    print(df.tail())

    print("\nDataset information:")
    df.info()

    missing = df.isna().sum().sum()

    print("\nMissing value analysis:")
    print("Total missing values:", missing)
    print(
        "Missing percentage:",
        round(missing / df.size * 100, 4),
        "%"
    )

    print("\nTimestamp analysis:")
    print("Start:", df.index.min())
    print("End:", df.index.max())
    print("Frequency:", df.index.to_series().diff().value_counts().head())

    print("\nDuplicate timestamps:", df.index.duplicated().sum())
    print("Duplicate sensor IDs:", df.columns.duplicated().sum())

    print("\nDescriptive statistics:")
    print(df.describe().round(2))

    print("\nSensor count:", df.shape[1])
    print("Observation count:", df.shape[0])

    print("\nData validation:")
    print("All values finite:", np.isfinite(df.to_numpy()).all())
    print("Timestamps ordered:", df.index.is_monotonic_increasing)


if __name__ == "__main__":
    main()
