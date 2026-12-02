
"""Illustrative traffic-aware route recommendation using METR-LA speeds."""

from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "traffic_features.pkl"
MODEL_PATH = ROOT / "models" / "best_model_15min.joblib"
OUTPUT_PATH = ROOT / "results" / "route_comparison.csv"

# Illustrative topology and distances, not actual mapped Los Angeles roads.
# Distances are in miles; sensor speeds are treated as mph.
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


def main():
    print("Loading processed traffic features...")
    data = pd.read_pickle(DATA_PATH)

    model = joblib.load(MODEL_PATH)

    feature_columns = [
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

    graph = build_graph()
    sensor_ids = sorted({edge[3] for edge in EDGES})

    # Find a timestamp with valid features for every route sensor.
    timestamps = sorted(data.index.unique(), reverse=True)
    selected = None

    for timestamp in timestamps:
        rows = data.loc[timestamp]

        if isinstance(rows, pd.Series):
            rows = rows.to_frame().T

        candidate = rows[
            rows["sensor_id"].astype(str).isin(sensor_ids)
        ].copy()

        candidate["sensor_id"] = candidate["sensor_id"].astype(str)

        if (
            candidate["sensor_id"].nunique() == len(sensor_ids)
            and candidate[feature_columns].notna().all().all()
        ):
            selected = (
                candidate.set_index("sensor_id", drop=False)
                .loc[sensor_ids]
                .copy()
            )
            selected_timestamp = timestamp
            break

    if selected is None:
        raise RuntimeError(
            "Could not find a timestamp with complete features for all route sensors."
        )

    predictions = model.predict(selected[feature_columns])
    selected["predicted_speed"] = predictions    





    if "speed_lag_0" not in selected.columns:
        raise KeyError("speed_lag_0 is required for current-speed routing.")

    selected["current_speed"] = selected["speed_lag_0"]

    # Prevent invalid or zero speeds from producing impossible travel times.
    selected["current_speed"] = selected["current_speed"].clip(lower=1.0)
    selected["predicted_speed"] = selected["predicted_speed"].clip(lower=1.0)

    for _, _, _, sensor_id in EDGES:
        if sensor_id not in selected.index:
            raise ValueError(f"Missing sensor data for {sensor_id}")

    def calculate_route(speed_column):
        weighted_graph = graph.copy()

        for start, end, distance, sensor_id in EDGES:
            speed = float(selected.loc[sensor_id, speed_column])
            travel_time = (distance / speed) * 60.0

            weighted_graph[start][end]["speed_mph"] = speed
            weighted_graph[start][end]["travel_time_minutes"] = travel_time

        path = nx.shortest_path(
            weighted_graph,
            source="A",
            target="F",
            weight="travel_time_minutes",
        )

        total_time = nx.shortest_path_length(
            weighted_graph,
            source="A",
            target="F",
            weight="travel_time_minutes",
        )

        return path, total_time, weighted_graph

    current_path, current_time, current_graph = calculate_route(
        "current_speed"
    )
    predicted_path, predicted_time, predicted_graph = calculate_route(
        "predicted_speed"
    )

    print("\nROUTE RECOMMENDATION")
    print("=" * 45)
    print(f"Evaluation timestamp: {selected_timestamp}")
    print("Origin: A | Destination: F")
    print("\nCurrent-speed route:")
    print(" -> ".join(current_path))
    print(f"Estimated travel time: {current_time:.2f} minutes")

    print("\nPredicted-speed route (15 minutes ahead):")
    print(" -> ".join(predicted_path))
    print(f"Estimated travel time: {predicted_time:.2f} minutes")

    difference = predicted_time - current_time
    percentage = (difference / current_time) * 100

    print(f"\nTravel-time difference: {difference:+.2f} minutes")
    print(f"Percentage difference: {percentage:+.2f}%")

    # Record edge-level speeds and the two route choices.
    results = []

    for route_name, path, weighted_graph in [
        ("current_speed", current_path, current_graph),
        ("predicted_speed", predicted_path, predicted_graph),
    ]:
        for start, end in zip(path[:-1], path[1:]):
            edge = weighted_graph[start][end]
            results.append(
                {
                    "timestamp": selected_timestamp,
                    "route_type": route_name,
                    "from_node": start,
                    "to_node": end,
                    "sensor_id": edge["sensor_id"],
                    "distance_miles": edge["distance_miles"],
                    "speed_mph": edge["speed_mph"],
                    "travel_time_minutes": edge["travel_time_minutes"],
                    "route_total_minutes": (
                        current_time
                        if route_name == "current_speed"
                        else predicted_time
                    ),
                }
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved route details to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
