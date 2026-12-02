"""Streamlit dashboard for historical traffic prediction and route analysis."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.utils.data_loader import (  # noqa: E402
    load_congestion_confusion_matrix,
    load_congestion_metrics,
    load_congestion_predictions,
    load_horizon_results,
    load_model_comparison,
    load_model_pipeline,
    load_processed_traffic_features,
    load_routing_pair_evaluation,
    load_routing_pair_summary,
)
from src.route_recommendation import EDGES, build_graph  # noqa: E402


st.set_page_config(
    page_title="Traffic Intelligence | AI Traffic Analytics",
    page_icon="🚦",
    layout="wide",
)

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
NUMERIC_FEATURES = FEATURES[1:]
CONGESTION_CLASSES = ["Severe", "Heavy", "Moderate", "Free-flow"]
HORIZONS = {
    "5 minutes": ("5min", "target_5min"),
    "15 minutes": ("15min", "target_15min"),
    "30 minutes": ("30min", "target_30min"),
}
PAGES = [
    "Overview",
    "Traffic Predictions",
    "Model Performance",
    "Congestion Analysis",
    "Route Intelligence",
    "Routing Experiments",
]
PLOT_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0, 0, 0, 0)",
    "plot_bgcolor": "rgba(0, 0, 0, 0)",
    "font": {"color": "#dce8f5"},
    "margin": {"l": 24, "r": 24, "t": 48, "b": 24},
}

st.markdown(
    """
    <style>
    :root {
        --panel-border: #1c3a54;
        --cyan: #38d9f5;
        --muted: #9bb0c6;
        --text: #e8f1fa;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 70% 0%, #102b45 0%, transparent 42%),
            linear-gradient(145deg, #071321 0%, #091827 55%, #071321 100%);
        color: var(--text);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091827 0%, #0b1c2d 100%);
        border-right: 1px solid var(--panel-border);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #dce8f5;
        padding: 0.18rem 0;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #10263a, #0b1c2d);
        border: 1px solid var(--panel-border);
        border-radius: 14px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
    }
    [data-testid="stMetricValue"] {
        color: var(--cyan);
    }
    h1, h2, h3 {
        color: var(--text);
        letter-spacing: -0.02em;
    }
    .section-note {
        color: var(--muted);
        margin-top: -0.55rem;
        margin-bottom: 1.1rem;
    }
    .eyebrow {
        color: var(--cyan);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--panel-border);
        border-radius: 12px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_or_report(label: str, loader: Callable[[], Any]) -> Any | None:
    try:
        return loader()
    except (FileNotFoundError, OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Could not load {label}: {exc}")
        return None


def has_columns(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
) -> bool:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        st.error(f"{label} is missing required columns: {', '.join(missing)}")
        return False
    return True


def heading(title: str, description: str) -> None:
    st.markdown(f"## {title}")
    st.markdown(
        f'<p class="section-note">{description}</p>',
        unsafe_allow_html=True,
    )


def themed_plot(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(**PLOT_LAYOUT, height=height)
    return fig


def overview_page() -> None:
    st.markdown(
        '<p class="eyebrow">Traffic Intelligence</p>',
        unsafe_allow_html=True,
    )
    st.title("Historical Traffic Analytics")
    st.caption(
        "Prediction and route-analysis results from METR-LA. "
        "This dashboard is not a live traffic service."
    )

    columns = st.columns(4)
    for column, label, value in zip(
        columns,
        [
            "Original sensors",
            "Selected modelling sensors",
            "Prediction horizons",
            "15-minute test samples",
        ],
        ["207", "20", "3", "92,540"],
    ):
        column.metric(label, value)

    heading(
        "Multi-horizon test performance",
        "XGBoost test results. Lower MAE and higher R² indicate better fit.",
    )
    results = load_or_report(
        "multi-horizon evaluation results",
        load_horizon_results,
    )
    if results is not None and has_columns(
        results, ["Horizon", "Partition", "MAE", "R2"], "Horizon results"
    ):
        test_results = results[results["Partition"].eq("Test")]
        metric_columns = st.columns(3)
        for column, horizon in zip(
            metric_columns,
            ["5 minutes", "15 minutes", "30 minutes"],
        ):
            row = test_results[test_results["Horizon"].eq(horizon)]
            if row.empty:
                column.warning(f"No test result for {horizon}.")
                continue
            result = row.iloc[0]
            column.metric(f"{horizon} MAE", f"{result['MAE']:.3f} mph")
            column.caption(f"R²: {result['R2']:.3f}")

    heading(
        "Historical average speed",
        "Hourly average speed from the existing project figure.",
    )
    figure_path = ROOT / "results" / "figures" / "average_speed_by_hour.png"
    if figure_path.is_file():
        st.image(str(figure_path), width="stretch")
    else:
        st.warning(f"Overview figure is missing: {figure_path}")

    heading(
        "Project and dataset",
        "A historical-data demonstration, not a live traffic forecast.",
    )
    st.write(
        "The system uses recent speed observations and time-based features to "
        "estimate future traffic speed, classify congestion, and compare "
        "illustrative traffic-aware routes."
    )
    st.info(
        "METR-LA is historical Los Angeles traffic data from March to June "
        "2012. Dashboard results describe this historical dataset and do not "
        "represent current road conditions."
    )


def traffic_predictions_page() -> None:
    heading(
        "Traffic Predictions",
        "Choose a sensor and horizon to evaluate its latest valid historical feature row.",
    )
    st.info(
        "Historical-data demonstration only. Predictions are not live traffic "
        "forecasts and use only the feature columns from the horizon pipeline."
    )

    data = load_or_report(
        "processed traffic features",
        load_processed_traffic_features,
    )
    if data is None or not has_columns(data, FEATURES, "Processed features"):
        return
    if not isinstance(data.index, pd.DatetimeIndex):
        st.error("Processed traffic features must have a DatetimeIndex.")
        return

    sensors = sorted(data["sensor_id"].dropna().astype(str).unique())
    if not sensors:
        st.warning("No sensors are available in the processed dataset.")
        return

    sensor_col, horizon_col = st.columns(2)
    sensor_id = sensor_col.selectbox("Sensor", sensors)
    horizon_label = horizon_col.selectbox(
        "Prediction horizon",
        list(HORIZONS),
    )
    horizon_key, _target_column = HORIZONS[horizon_label]

    rows = data.loc[data["sensor_id"].astype(str).eq(sensor_id)].copy()
    numeric = rows[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = numeric.notna().all(axis=1) & np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all(axis=1)
    valid &= numeric["speed_lag_0"].gt(0)
    rows = rows.loc[valid].sort_index()

    if rows.empty:
        st.warning(
            f"Sensor {sensor_id} has no row with complete, finite, positive "
            "current speed and valid model features."
        )
        return

    latest = rows.iloc[[-1]]
    current_speed = float(latest["speed_lag_0"].iloc[0])

    try:
        model = load_model_pipeline(horizon_key)
        predicted_speed = float(model.predict(latest[FEATURES])[0])
    except (FileNotFoundError, OSError, ValueError, TypeError, KeyError) as exc:
        st.error(f"Could not generate the {horizon_label} prediction: {exc}")
        return

    if not np.isfinite(predicted_speed):
        st.warning("The saved model returned an invalid prediction.")
        return

    latest_timestamp = pd.Timestamp(latest.index[0])
    future_timestamp = latest_timestamp + pd.Timedelta(
        minutes=int(horizon_key.removesuffix("min"))
    )

    metrics = st.columns(3)
    metrics[0].metric("Current observed speed", f"{current_speed:.2f} mph")
    metrics[1].metric(
        f"Predicted speed in {horizon_label}",
        f"{predicted_speed:.2f} mph",
    )
    metrics[2].metric(
        "Predicted change",
        f"{predicted_speed - current_speed:+.2f} mph",
    )

    history = rows[["speed_lag_0"]].tail(72).copy()
    history["speed_lag_0"] = pd.to_numeric(
        history["speed_lag_0"],
        errors="coerce",
    )
    history = history.dropna()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history["speed_lag_0"],
            mode="lines+markers",
            name="Observed speed",
            line={"color": "#38d9f5", "width": 2},
            marker={"size": 4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[latest_timestamp, future_timestamp],
            y=[current_speed, predicted_speed],
            mode="lines",
            name="Prediction interval",
            line={"color": "#4c8dff", "width": 2, "dash": "dash"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[future_timestamp],
            y=[predicted_speed],
            mode="markers",
            name="Predicted future speed",
            marker={"color": "#ffca6a", "size": 12, "symbol": "diamond"},
        )
    )
    fig.update_layout(
        title="Recent observed speeds and predicted future point",
        xaxis_title="Historical timestamp (UTC)",
        yaxis_title="Speed (mph)",
        legend_title="Series",
    )
    st.plotly_chart(themed_plot(fig), width="stretch")
    st.caption(
        f"Selected historical row: {latest_timestamp:%Y-%m-%d %H:%M UTC}. "
        "The model input uses the exact FEATURES order from the horizon "
        "evaluation script. Target columns are not model inputs."
    )


def model_performance_page() -> None:
    heading(
        "Model Performance",
        "Validation and held-out test results for the 15-minute model comparison and all three XGBoost horizons.",
    )
    comparison = load_or_report(
        "15-minute model comparison",
        load_model_comparison,
    )
    if comparison is not None and has_columns(
        comparison,
        ["Partition", "Model", "MAE", "RMSE", "R2"],
        "Model comparison",
    ):
        st.caption(
            "The source CSV labels persistence as “Persistence Baseline”. "
            "Errors are in mph; lower MAE/RMSE and higher R² are preferable."
        )
        st.dataframe(
            comparison[["Partition", "Model", "MAE", "RMSE", "R2"]].round(4),
            hide_index=True,
            width="stretch",
        )

        test_results = comparison[comparison["Partition"].eq("Test")]
        if not test_results.empty:
            fig = px.bar(
                test_results,
                x="Model",
                y="MAE",
                color="Model",
                barmode="group",
                title="15-minute test MAE by model",
                labels={"MAE": "Mean absolute error (mph)"},
                color_discrete_sequence=[
                    "#38d9f5",
                    "#4c8dff",
                    "#70d6a5",
                    "#ffca6a",
                ],
            )
            st.plotly_chart(themed_plot(fig), width="stretch")

    st.divider()
    heading(
        "Multi-horizon performance",
        "Validation and test metrics for the saved XGBoost horizon pipelines.",
    )
    horizons = load_or_report(
        "multi-horizon evaluation results",
        load_horizon_results,
    )
    if horizons is not None and has_columns(
        horizons,
        ["Horizon", "Partition", "Target", "Samples", "MAE", "RMSE", "R2"],
        "Horizon results",
    ):
        st.dataframe(
            horizons[
                ["Horizon", "Partition", "Target", "Samples", "MAE", "RMSE", "R2"]
            ].round(4),
            hide_index=True,
            width="stretch",
        )


def congestion_analysis_page() -> None:
    heading(
        "Congestion Analysis",
        "Classification is derived from predicted speed relative to each sensor's training-period free-flow reference.",
    )

    metrics = load_or_report("congestion metrics", load_congestion_metrics)
    if metrics is not None and has_columns(
        metrics,
        ["Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1"],
        "Congestion metrics",
    ):
        result = metrics.iloc[0]
        columns = st.columns(4)
        for column, label, key in zip(
            columns,
            ["Accuracy", "Macro precision", "Macro recall", "Macro F1"],
            ["Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1"],
        ):
            column.metric(label, f"{result[key]:.1%}")

    st.markdown("**Categories:** Severe · Heavy · Moderate · Free-flow")
    st.caption(
        "These are project-defined operational thresholds based on speed "
        "divided by free-flow speed: below 0.40 is Severe, below 0.60 is "
        "Heavy, below 0.80 is Moderate, and 0.80 or above is Free-flow. "
        "They are not official traffic standards."
    )

    matrix = load_or_report(
        "congestion confusion matrix",
        load_congestion_confusion_matrix,
    )
    if matrix is not None:
        if not has_columns(matrix, CONGESTION_CLASSES, "Confusion matrix"):
            matrix = None
        elif not set(CONGESTION_CLASSES).issubset(
            set(matrix.index.astype(str))
        ):
            st.error("Confusion matrix is missing one or more classes.")
            matrix = None

    if matrix is not None:
        matrix = matrix.copy()
        matrix.index = matrix.index.astype(str)
        matrix = matrix.reindex(
            index=CONGESTION_CLASSES,
            columns=CONGESTION_CLASSES,
        )
        values = matrix.to_numpy()
        fig = go.Figure(
            go.Heatmap(
                z=values,
                x=CONGESTION_CLASSES,
                y=CONGESTION_CLASSES,
                text=values,
                texttemplate="%{text}",
                colorscale=[
                    [0, "#10263a"],
                    [0.5, "#176b91"],
                    [1, "#38d9f5"],
                ],
                colorbar={"title": "Samples"},
                hovertemplate=(
                    "Actual: %{y}<br>Predicted: %{x}"
                    "<br>Samples: %{z}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            title="Confusion matrix",
            xaxis_title="Predicted class",
            yaxis_title="Actual class",
        )
        st.plotly_chart(themed_plot(fig), width="stretch")

    predictions = load_or_report(
        "congestion predictions",
        load_congestion_predictions,
    )
    if predictions is not None and has_columns(
        predictions,
        ["actual_congestion", "predicted_congestion"],
        "Congestion predictions",
    ):
        actual = predictions["actual_congestion"].value_counts(normalize=True)
        predicted = predictions["predicted_congestion"].value_counts(
            normalize=True
        )
        distribution = pd.DataFrame(
            {
                "Congestion class": CONGESTION_CLASSES,
                "Actual": [
                    actual.get(label, 0) * 100
                    for label in CONGESTION_CLASSES
                ],
                "Predicted": [
                    predicted.get(label, 0) * 100
                    for label in CONGESTION_CLASSES
                ],
            }
        )
        fig = px.bar(
            distribution,
            x="Congestion class",
            y=["Actual", "Predicted"],
            barmode="group",
            title="Actual and predicted class distribution",
            labels={
                "value": "Share of records (%)",
                "variable": "Records",
            },
            color_discrete_map={
                "Actual": "#38d9f5",
                "Predicted": "#4c8dff",
            },
        )
        st.plotly_chart(themed_plot(fig), width="stretch")
        st.info(
            "The class distribution is imbalanced, with Free-flow representing "
            "many more records than the other classes. Accuracy alone can "
            "obscure performance on less frequent classes; consider the macro "
            "metrics and confusion matrix as well."
        )


def valid_route_snapshots(
    data: pd.DataFrame,
    sensor_ids: list[str],
    limit: int = 30,
) -> dict[pd.Timestamp, pd.DataFrame]:
    route_rows = data.loc[
        data["sensor_id"].astype(str).isin(sensor_ids),
        FEATURES,
    ].copy()
    route_rows["sensor_id"] = route_rows["sensor_id"].astype(str)

    numeric = route_rows[NUMERIC_FEATURES].apply(
        pd.to_numeric,
        errors="coerce",
    )
    finite = numeric.notna().all(axis=1) & np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all(axis=1)
    finite &= numeric["speed_lag_0"].gt(0)
    route_rows = route_rows.loc[finite]

    grouped = route_rows.groupby(level=0, sort=False)
    valid_timestamp_mask = (
        grouped.size().eq(len(sensor_ids))
        & grouped["sensor_id"].nunique().eq(len(sensor_ids))
    )
    timestamps = (
        valid_timestamp_mask[valid_timestamp_mask]
        .index.sort_values()[-limit:][::-1]
    )

    snapshots: dict[pd.Timestamp, pd.DataFrame] = {}
    for timestamp in timestamps:
        rows = route_rows.loc[route_rows.index == timestamp]
        snapshots[pd.Timestamp(timestamp)] = (
            rows.set_index("sensor_id", drop=False).reindex(sensor_ids)
        )
    return snapshots


def route_for_speeds(
    graph: nx.Graph,
    speeds: dict[str, float],
    origin: str,
    destination: str,
) -> tuple[list[str], float]:
    weighted_graph = graph.copy()
    for start, end, distance, sensor_id in EDGES:
        speed = max(float(speeds[sensor_id]), 1.0)
        weighted_graph[start][end]["travel_time_minutes"] = (
            distance / speed * 60.0
        )

    path = nx.shortest_path(
        weighted_graph,
        source=origin,
        target=destination,
        weight="travel_time_minutes",
    )
    travel_time = nx.shortest_path_length(
        weighted_graph,
        source=origin,
        target=destination,
        weight="travel_time_minutes",
    )
    return path, float(travel_time)


def route_intelligence_page() -> None:
    heading(
        "Route Intelligence",
        "Compare shortest routes by current observed speed and saved-model 15-minute speed predictions.",
    )
    st.warning(
        "The six-node road graph is illustrative and does not represent actual "
        "Los Angeles road topology. Route distances are illustrative "
        "assumptions from the project, not mapped road measurements."
    )

    data = load_or_report(
        "processed traffic features",
        load_processed_traffic_features,
    )
    if data is None or not has_columns(data, FEATURES, "Processed features"):
        return
    if not isinstance(data.index, pd.DatetimeIndex):
        st.error("Processed traffic features must have a DatetimeIndex.")
        return

    graph = build_graph()
    nodes = sorted(graph.nodes)
    sensor_ids = sorted({str(edge[3]) for edge in EDGES})
    snapshots = valid_route_snapshots(data, sensor_ids)
    if not snapshots:
        st.warning(
            "No historical timestamp has complete, finite, positive-speed "
            "features for every sensor used by the illustrative graph."
        )
        return

    timestamps = list(snapshots)
    timestamp = st.selectbox(
        "Historical snapshot (UTC)",
        timestamps,
        format_func=lambda value: value.strftime("%Y-%m-%d %H:%M"),
    )

    origin_col, destination_col, horizon_col = st.columns(3)
    origin = origin_col.selectbox("Origin", nodes, index=0)
    destinations = [node for node in nodes if node != origin]
    destination = destination_col.selectbox(
        "Destination",
        destinations,
        index=0,
    )
    horizon_col.caption("Prediction horizon: 15 minutes")

    snapshot = snapshots[timestamp]
    try:
        model = load_model_pipeline("15min")
        predictions = model.predict(snapshot[FEATURES])
    except (FileNotFoundError, OSError, ValueError, TypeError, KeyError) as exc:
        st.error(f"Could not calculate the predicted-speed route: {exc}")
        return

    current_speeds = snapshot["speed_lag_0"].astype(float).to_dict()
    predicted_speeds = dict(zip(sensor_ids, map(float, predictions)))
    if not all(np.isfinite(value) for value in predicted_speeds.values()):
        st.error("The model returned an invalid speed for a route sensor.")
        return

    try:
        current_path, current_time = route_for_speeds(
            graph,
            current_speeds,
            origin,
            destination,
        )
        predicted_path, predicted_time = route_for_speeds(
            graph,
            predicted_speeds,
            origin,
            destination,
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound, KeyError, ValueError) as exc:
        st.error(f"Could not calculate a route for this selection: {exc}")
        return

    metrics = st.columns(3)
    metrics[0].metric(
        "Recommended predicted-speed route",
        " → ".join(predicted_path),
    )
    metrics[1].metric(
        "Predicted-speed travel time",
        f"{predicted_time:.2f} min",
    )
    metrics[2].metric(
        "Time difference vs current-speed route",
        f"{current_time - predicted_time:+.2f} min",
    )
    st.write(f"**Current-speed route:** {' → '.join(current_path)}")
    st.caption(
        f"Current-speed estimate: {current_time:.2f} minutes. "
        f"Historical snapshot: {timestamp:%Y-%m-%d %H:%M UTC}. "
        "Positive time difference means the predicted-speed route is "
        "estimated to take less time."
    )


def routing_experiments_page() -> None:
    heading(
        "Routing Experiments",
        "Historical all-pairs comparison across origin-destination pairs and valid test timestamps.",
    )
    st.info(
        "The overall average estimated travel-time savings are very small "
        "and do not demonstrate meaningful real-world routing improvement. "
        "The six-node road graph and its distances are illustrative "
        "assumptions, not real Los Angeles road topology or mapped distances."
    )

    summary = load_or_report(
        "routing pair summary",
        load_routing_pair_summary,
    )
    required = [
        "origin",
        "destination",
        "observations",
        "route_change_percentage",
        "mean_current_route_minutes",
        "mean_predicted_route_minutes",
        "mean_minutes_saved",
        "predicted_route_better_percentage",
        "predicted_route_worse_percentage",
        "equal_travel_time_percentage",
    ]
    if summary is None or not has_columns(summary, required, "Routing summary"):
        return

    overall = summary[
        summary["origin"].eq("ALL") & summary["destination"].eq("ALL")
    ]
    pairs = summary[
        ~summary["origin"].eq("ALL")
        & ~summary["destination"].eq("ALL")
    ].copy()

    if not overall.empty:
        result = overall.iloc[0]
        columns = st.columns(4)
        columns[0].metric(
            "Evaluated comparisons",
            f"{int(result['observations']):,}",
        )
        columns[1].metric(
            "Route changed",
            f"{result['route_change_percentage']:.2f}%",
        )
        columns[2].metric(
            "Mean minutes saved",
            f"{result['mean_minutes_saved']:.4f}",
        )
        columns[3].metric(
            "Equal travel time",
            f"{result['equal_travel_time_percentage']:.2f}%",
        )

    if len(pairs) != 15:
        st.warning(f"Expected 15 origin-destination pairs; found {len(pairs)}.")

    pairs["Pair"] = (
        pairs["origin"].astype(str)
        + " → "
        + pairs["destination"].astype(str)
    )
    st.dataframe(
        pairs[
            [
                "Pair",
                "observations",
                "route_change_percentage",
                "mean_current_route_minutes",
                "mean_predicted_route_minutes",
                "mean_minutes_saved",
                "predicted_route_better_percentage",
                "predicted_route_worse_percentage",
                "equal_travel_time_percentage",
            ]
        ].round(4),
        hide_index=True,
        height=650,
        width="stretch",
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Route changes by pair",
            "Mean minutes saved by pair",
        ),
    )
    fig.add_trace(
        go.Bar(
            x=pairs["Pair"],
            y=pairs["route_change_percentage"],
            marker_color="#38d9f5",
            name="Route changed (%)",
            hovertemplate="%{x}<br>%{y:.3f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=pairs["Pair"],
            y=pairs["mean_minutes_saved"],
            marker_color="#4c8dff",
            name="Mean minutes saved",
            hovertemplate="%{x}<br>%{y:.5f} min<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(tickangle=-55)
    fig.update_yaxes(title_text="Route changes (%)", row=1, col=1)
    fig.update_yaxes(title_text="Minutes", row=1, col=2)
    st.plotly_chart(
        themed_plot(fig, height=480),
        width="stretch",
    )
    st.caption(
        "The overall average savings are only a few thousandths of a minute, "
        "and most comparisons have equal travel times. These results should "
        "not be presented as evidence of practically meaningful routing gains."
    )

    if st.checkbox("Show detailed pair evaluations"):
        details = load_or_report(
            "routing pair evaluation details",
            load_routing_pair_evaluation,
        )
        detail_columns = [
            "timestamp",
            "origin",
            "destination",
            "current_route",
            "predicted_route",
            "route_changed",
            "current_route_future_minutes",
            "predicted_route_future_minutes",
            "minutes_saved",
        ]
        if details is not None and has_columns(
            details,
            detail_columns,
            "Routing pair evaluation",
        ):
            st.dataframe(
                details[detail_columns].head(1000),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Showing at most 1,000 detail rows to keep rendering responsive."
            )


def main() -> None:
    with st.sidebar:
        st.markdown(
            '<p class="eyebrow">AI Traffic Analytics</p>',
            unsafe_allow_html=True,
        )
        st.title("Traffic Intelligence")
        st.caption("Historical prediction · congestion · routing")
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption("METR-LA · March–June 2012")

    page_functions = {
        "Overview": overview_page,
        "Traffic Predictions": traffic_predictions_page,
        "Model Performance": model_performance_page,
        "Congestion Analysis": congestion_analysis_page,
        "Route Intelligence": route_intelligence_page,
        "Routing Experiments": routing_experiments_page,
    }
    page_functions[page]()


if __name__ == "__main__":
    main()
