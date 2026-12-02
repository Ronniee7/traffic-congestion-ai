
"""Evaluate predictive routing across every node pair in the test period."""

from itertools import combinations
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "traffic_features.pkl"
MODEL_PATH = ROOT / "models" / "best_model_15min.joblib"

DETAIL_PATH = ROOT / "results" / "routing_pair_evaluation.csv"
SUMMARY_PATH = ROOT / "results" / "routing_pair_summary.csv"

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

# Illustrative road topology and distances, not actual mapped roads.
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


def find_route(graph, source, destination, speeds):
    weighted_graph = graph.copy()

    for start, end, distance, sensor_id in EDGES:
        speed = max(float(speeds[sensor_id]), 1.0)
        weighted_graph[start][end]["travel_time"] = (
            distance / speed * 60.0
        )

    return nx.shortest_path(
        weighted_graph,
        source=source,
        target=destination,
        weight="travel_time",
    )


def evaluate_route(graph, path, actual_speeds):
    total_time = 0.0

    for start, end in zip(path[:-1], path[1:]):
        edge = graph[start][end]
        speed = max(float(actual_speeds[edge["sensor_id"]]), 1.0)

        total_time += edge["distance_miles"] / speed * 60.0

    return total_time


def main():
    print("Loading processed data and XGBoost pipeline...")
    data = pd.read_pickle(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    graph = build_graph()
    sensor_ids = sorted({edge[3] for edge in EDGES})
    node_pairs = list(combinations(sorted(graph.nodes), 2))

    # Reproduce the chronological test split from train_models.py.
    timestamps = np.sort(data.index.unique())
    validation_cutoff = timestamps[int(len(timestamps) * 0.85) - 1]

    test_data = data.loc[data.index > validation_cutoff]

    print(f"Validation cutoff: {validation_cutoff}")
    print(f"Origin-destination pairs: {len(node_pairs)}")

    results = []

    print("\nEvaluating all pairs across test timestamps...")

    for timestamp, rows in test_data.groupby(level=0, sort=True):
        candidate = rows[
            rows["sensor_id"].astype(str).isin(sensor_ids)
        ].copy()

        candidate["sensor_id"] = candidate["sensor_id"].astype(str)

        if candidate["sensor_id"].nunique() != len(sensor_ids):
            continue

        candidate = candidate.set_index("sensor_id", drop=False)

        if not candidate.index.is_unique:
            continue

        candidate = candidate.reindex(sensor_ids)

        required = FEATURES + [TARGET]

        if candidate[required].isna().any().any():
            continue

        # Exclude invalid speeds rather than replacing missing observations.
        if (
            (candidate["speed_lag_0"] <= 0).any()
            or (candidate[TARGET] <= 0).any()
        ):
            continue

        predictions = model.predict(candidate[FEATURES])

        current_speeds = candidate["speed_lag_0"].to_dict()
        predicted_speeds = dict(zip(sensor_ids, predictions))
        actual_future_speeds = candidate[TARGET].to_dict()

        for source, destination in node_pairs:
            current_route = find_route(
                graph, source, destination, current_speeds
            )

            predicted_route = find_route(
                graph, source, destination, predicted_speeds
            )

            # Both selected routes are evaluated using the same actual
            # 15-minute-ahead sensor speeds.
            current_time = evaluate_route(
                graph, current_route, actual_future_speeds
            )

            predicted_time = evaluate_route(
                graph, predicted_route, actual_future_speeds
            )

            results.append(
                {
                    "timestamp": timestamp,
                    "origin": source,
                    "destination": destination,
                    "current_route": " -> ".join(current_route),
                    "predicted_route": " -> ".join(predicted_route),
                    "route_changed": current_route != predicted_route,
                    "current_route_future_minutes": current_time,
                    "predicted_route_future_minutes": predicted_time,
                    "minutes_saved": current_time - predicted_time,
                }
            )

    if not results:
        raise RuntimeError("No valid route evaluations were produced.")

    details = pd.DataFrame(results)

    # Summarize performance separately for each origin-destination pair.
    pair_summary = (
        details.groupby(["origin", "destination"])
        .agg(
            observations=("timestamp", "count"),
            route_change_percentage=(
                "route_changed",
                lambda values: values.mean() * 100,
            ),
            mean_current_route_minutes=(
                "current_route_future_minutes", "mean"
            ),
            mean_predicted_route_minutes=(
                "predicted_route_future_minutes", "mean"
            ),
            mean_minutes_saved=("minutes_saved", "mean"),
            predicted_route_better_percentage=(
                "minutes_saved",
                lambda values: (values > 0).mean() * 100,
            ),
            predicted_route_worse_percentage=(
                "minutes_saved",
                lambda values: (values < 0).mean() * 100,
            ),
            equal_travel_time_percentage=(
                "minutes_saved",
                lambda values: np.isclose(values, 0).mean() * 100,
            ),
        )
        .reset_index()
    )

    # Overall summary across every pair and valid timestamp.
    overall = pd.DataFrame(
        [
            {
                "origin": "ALL",
                "destination": "ALL",
                "observations": len(details),
                "route_change_percentage": (
                    details["route_changed"].mean() * 100
                ),
                "mean_current_route_minutes": (
                    details["current_route_future_minutes"].mean()
                ),
                "mean_predicted_route_minutes": (
                    details["predicted_route_future_minutes"].mean()
                ),
                "mean_minutes_saved": details["minutes_saved"].mean(),
                "predicted_route_better_percentage": (
                    details["minutes_saved"].gt(0).mean() * 100
                ),
                "predicted_route_worse_percentage": (
                    details["minutes_saved"].lt(0).mean() * 100
                ),
                "equal_travel_time_percentage": (
                    np.isclose(details["minutes_saved"], 0).mean() * 100
                ),
            }
        ]
    )

    summary = pd.concat(
        [overall, pair_summary],
        ignore_index=True,
    )

    DETAIL_PATH.parent.mkdir(parents=True, exist_ok=True)
    details.to_csv(DETAIL_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)

    print("\nALL-PAIR ROUTING EVALUATION")
    print("=" * 48)
    print(f"Valid timestamps: {details['timestamp'].nunique():,}")
    print(f"Pairs evaluated: {len(node_pairs)}")
    print(f"Total comparisons: {len(details):,}")

    print("\nOverall results:")
    print(overall.T.to_string(header=False))

    print("\nResults by origin-destination pair:")
    print(
        pair_summary[
            [
                "origin",
                "destination",
                "route_change_percentage",
                "mean_minutes_saved",
                "predicted_route_better_percentage",
            ]
        ].round(3).to_string(index=False)
    )

    print(f"\nDetailed results: {DETAIL_PATH}")
    print(f"Summary results: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
