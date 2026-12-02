
"""Evaluate current-speed and prediction-informed routing on the test set.

The road graph is illustrative. METR-LA sensor speeds and 15-minute
future targets are used to estimate travel times on its edges.
"""

from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "traffic_features.pkl"
MODEL_PATH = ROOT / "models" / "best_model_15min.joblib"
OUTPUT_PATH = ROOT / "results" / "routing_evaluation.csv"
SUMMARY_PATH = ROOT / "results" / "routing_evaluation_summary.csv"

EMBARGO = pd.Timedelta(minutes=30)
TARGET = "target_15min"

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

# Illustrative topology and distances, not actual mapped roads.
# Distances are miles; METR-LA speeds are treated as mph.
EDGES = [
    ("A", "B", 1.2, "767523"),
    ("A", "C", 1.8, "764106"),
    ("B", "C", 0.8, "717608"),
    ("B", "D", 1.5, "767541"),
    ("C", "D", 1.0, "767542"),
    ("C", "E", 1.7, "772596"),
    ("D", "F", 1.3, "767351"),
    ("E", "F", 1.1, "718066"),
]

ORIGIN = "A"
DESTINATION = "F"


def build_graph():
    graph = nx.Graph()

    for start, end, distance, sensor_id in EDGES:
        graph.add_edge(
            start,
            end,
            distance_miles=distance,
            sensor_id=sensor_id,
        )

    return graph


def route_for_speeds(graph, speeds):
    """Find the minimum estimated travel-time route."""
    weighted_graph = graph.copy()

    for start, end, distance, sensor_id in EDGES:
        speed = max(float(speeds[sensor_id]), 1.0)
        travel_time = distance / speed * 60.0

        weighted_graph[start][end]["travel_time"] = travel_time

    path = nx.shortest_path(
        weighted_graph,
        source=ORIGIN,
        target=DESTINATION,
        weight="travel_time",
    )

    return path


def evaluate_path(graph, path, actual_future_speeds):
    """Evaluate a chosen route under the same realized future speeds."""
    total_time = 0.0

    for start, end in zip(path[:-1], path[1:]):
        edge = graph[start][end]
        sensor_id = edge["sensor_id"]
        speed = max(float(actual_future_speeds[sensor_id]), 1.0)

        total_time += edge["distance_miles"] / speed * 60.0

    return total_time


def main():
    print("Loading data and trained model...")
    data = pd.read_pickle(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    sensor_ids = sorted({edge[3] for edge in EDGES})
    graph = build_graph()

    # Reproduce the chronological split from train_models.py.
    timestamps = np.sort(data.index.unique())

    validation_cutoff = timestamps[int(len(timestamps) * 0.85) - 1]
    test_start = validation_cutoff

    print(f"Validation cutoff: {validation_cutoff}")
    print(f"Test observations start after: {test_start}")

    test_data = data.loc[data.index > test_start].copy()

    required = FEATURES + [TARGET]
    results = []

    print("\nEvaluating routing decisions across test timestamps...")

    for timestamp, rows in test_data.groupby(level=0, sort=True):
        candidate = rows[
            rows["sensor_id"].astype(str).isin(sensor_ids)
        ].copy()

        candidate["sensor_id"] = candidate["sensor_id"].astype(str)

        # Require all eight sensors and valid features, current speeds,
        # and actual 15-minute future target speeds.
        if candidate["sensor_id"].nunique() != len(sensor_ids):
            continue

        candidate = candidate.set_index("sensor_id", drop=False)

        if not candidate.index.is_unique:
            continue

        candidate = candidate.reindex(sensor_ids)

        if candidate[required].isna().any().any():
            continue

        if (
            (candidate["speed_lag_0"] <= 0).any()
            or (candidate[TARGET] <= 0).any()
        ):
            continue

        # Predict future speed for the same sensors at this timestamp.
        predictions = model.predict(candidate[FEATURES])

        current_speeds = candidate["speed_lag_0"].to_dict()
        predicted_speeds = dict(zip(sensor_ids, predictions))
        actual_future_speeds = candidate[TARGET].to_dict()

        # Choose routes using information available at decision time.
        current_route = route_for_speeds(graph, current_speeds)
        predicted_route = route_for_speeds(graph, predicted_speeds)

        # Evaluate BOTH route choices using the same realized future speeds.
        current_route_actual_time = evaluate_path(
            graph, current_route, actual_future_speeds
        )
        predicted_route_actual_time = evaluate_path(
            graph, predicted_route, actual_future_speeds
        )

        difference = (
            predicted_route_actual_time - current_route_actual_time
        )

        results.append(
            {
                "timestamp": timestamp,
                "current_speed_route": " -> ".join(current_route),
                "predicted_speed_route": " -> ".join(predicted_route),
                "route_changed": current_route != predicted_route,
                "current_route_actual_future_minutes": current_route_actual_time,
                "predicted_route_actual_future_minutes": predicted_route_actual_time,
                "travel_time_difference_minutes": difference,
            }
        )

    if not results:
        raise RuntimeError(
            "No valid test timestamps found for routing evaluation."
        )

    result_df = pd.DataFrame(results)

    # Positive savings means prediction-informed routing was better.
    result_df["minutes_saved"] = (
        result_df["current_route_actual_future_minutes"]
        - result_df["predicted_route_actual_future_minutes"]
    )

    summary = pd.DataFrame(
        [
            {
                "observations_evaluated": len(result_df),
                "route_change_percentage": (
                    result_df["route_changed"].mean() * 100
                ),
                "mean_current_route_future_minutes": (
                    result_df["current_route_actual_future_minutes"].mean()
                ),
                "mean_predicted_route_future_minutes": (
                    result_df["predicted_route_actual_future_minutes"].mean()
                ),
                "mean_minutes_saved": result_df["minutes_saved"].mean(),
                "predicted_route_better_percentage": (
                    result_df["minutes_saved"].gt(0).mean() * 100
                ),
                "predicted_route_worse_percentage": (
                    result_df["minutes_saved"].lt(0).mean() * 100
                ),
                "equal_travel_time_percentage": (
                    np.isclose(result_df["minutes_saved"], 0).mean() * 100
                ),
            }
        ]
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)

    print("\nROUTING EVALUATION SUMMARY")
    print("=" * 48)

    for column, value in summary.iloc[0].items():
        if isinstance(value, (float, np.floating)):
            print(f"{column}: {value:.3f}")
        else:
            print(f"{column}: {value}")

    print(f"\nDetailed results: {OUTPUT_PATH}")
    print(f"Summary results:  {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
