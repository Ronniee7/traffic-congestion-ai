
from pathlib import Path

import h5py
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

    # Identify observations where every sensor reports zero.
    all_zero = zero_mask.all(axis=1)

    print("=" * 65)
    print("METR-LA ZERO-READING PATTERN ANALYSIS")
    print("=" * 65)

    # Monthly all-zero observations.
    print("\nAll-zero observations by month:")
    print(
        all_zero.resample("ME").sum()
    )

    # Find consecutive periods of all-zero observations.
    groups = all_zero.ne(all_zero.shift()).cumsum()

    intervals = []

    for _, segment in all_zero[all_zero].groupby(groups[all_zero]):
        start = segment.index[0]
        end = segment.index[-1]
        count = len(segment)

        intervals.append({
            "start": start,
            "end": end,
            "observations": count,
            "duration_minutes": count * 5
        })

    interval_df = pd.DataFrame(intervals)

    print("\nLongest all-zero intervals:")

    if not interval_df.empty:
        print(
            interval_df.sort_values(
                "observations",
                ascending=False
            ).head(15).to_string(index=False)
        )
    else:
        print("No all-zero intervals found.")

    # Daily missing-data analysis.
    daily = pd.DataFrame({
        "zero_measurements": zero_mask.sum(axis=1).resample("D").sum(),
        "total_measurements": df.notna().resample("D").sum().sum(axis=1)
    })

    daily["zero_percentage"] = (
        daily["zero_measurements"]
        / daily["total_measurements"]
        * 100
    )

    print("\nTen days with the highest zero percentages:")
    print(
        daily.sort_values(
            "zero_percentage",
            ascending=False
        ).head(10).round(2)
    )

    # Save results.
    Path("results").mkdir(exist_ok=True)

    interval_df.to_csv(
        "results/all_zero_intervals.csv",
        index=False
    )

    daily.to_csv(
        "results/daily_zero_summary.csv"
    )

    print("\nSaved:")
    print("- results/all_zero_intervals.csv")
    print("- results/daily_zero_summary.csv")


if __name__ == "__main__":
    main()
