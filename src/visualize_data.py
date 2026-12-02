
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_PATH = Path("data/raw/metr-la.h5")
FIGURES_PATH = Path("results/figures")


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

    # Preserve the original data in the HDF5 file.
    # Zero-coded unavailable readings become NaN in this working copy.
    df = df.replace(0, np.nan)

    return df


def main():
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    df = load_data()

    sns.set_theme(style="whitegrid")

    # --------------------------------------------------
    # Figure 1: Traffic speed over time for three sensors
    # --------------------------------------------------

    selected_sensors = ["773869", "767541", "767542"]

    sample = df.loc[
        "2012-03-01":"2012-03-07",
        selected_sensors
    ]

    plt.figure(figsize=(14, 6))

    for sensor in selected_sensors:
        plt.plot(
            sample.index,
            sample[sensor],
            label=f"Sensor {sensor}",
            linewidth=1
        )

    plt.title("Traffic Speed Over Time (First Seven Days)")
    plt.xlabel("Timestamp (UTC)")
    plt.ylabel("Traffic Speed")
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        FIGURES_PATH / "traffic_speed_timeseries.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------
    # Figure 2: Average traffic speed by hour
    # --------------------------------------------------

    hourly = df.groupby(df.index.hour).mean().mean(axis=1)

    plt.figure(figsize=(12, 5))

    plt.plot(
        hourly.index,
        hourly.values,
        marker="o",
        linewidth=2
    )

    plt.title("Average Traffic Speed by Hour of Day")
    plt.xlabel("Hour of Day (UTC)")
    plt.ylabel("Average Traffic Speed")
    plt.xticks(range(24))
    plt.tight_layout()

    plt.savefig(
        FIGURES_PATH / "average_speed_by_hour.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------
    # Figure 3: Traffic speed heatmap
    # --------------------------------------------------

    # First seven days, using the first 30 sensors.
    heatmap_data = df.iloc[:7 * 288, :30].T

    plt.figure(figsize=(16, 8))

    sns.heatmap(
        heatmap_data,
        cmap="RdYlGn",
        xticklabels=288,
        yticklabels=True,
        cbar_kws={"label": "Traffic Speed"}
    )

    plt.title("Traffic Speed Heatmap (First Seven Days)")
    plt.xlabel("Five-Minute Observations")
    plt.ylabel("Sensor ID")
    plt.tight_layout()

    plt.savefig(
        FIGURES_PATH / "traffic_speed_heatmap.png",
        dpi=300
    )
    plt.close()

    print("Visualization completed successfully.")

    print("\nGenerated figures:")
    for filename in [
        "traffic_speed_timeseries.png",
        "average_speed_by_hour.png",
        "traffic_speed_heatmap.png"
    ]:
        print(FIGURES_PATH / filename)


if __name__ == "__main__":
    main()
