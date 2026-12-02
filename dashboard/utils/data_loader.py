"""Cached data-loading helpers for the Traffic Congestion dashboard."""

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]

HORIZON_RESULTS_PATH = ROOT / "results" / "horizon_comparison.csv"
MODEL_COMPARISON_PATH = ROOT / "results" / "model_comparison_15min.csv"
CONGESTION_METRICS_PATH = ROOT / "results" / "congestion_metrics.csv"
CONGESTION_CONFUSION_MATRIX_PATH = (
    ROOT / "results" / "congestion_confusion_matrix.csv"
)
CONGESTION_PREDICTIONS_PATH = (
    ROOT / "results" / "congestion_predictions.csv"
)
ROUTING_PAIR_SUMMARY_PATH = (
    ROOT / "results" / "routing_pair_summary.csv"
)
ROUTING_PAIR_EVALUATION_PATH = (
    ROOT / "results" / "routing_pair_evaluation.csv"
)
PROCESSED_TRAFFIC_PATH = (
    ROOT / "data" / "processed" / "traffic_features.pkl"
)

MODEL_PATHS = {
    "5min": ROOT / "models" / "best_model_5min.joblib",
    "15min": ROOT / "models" / "best_model_15min.joblib",
    "30min": ROOT / "models" / "best_model_30min.joblib",
}


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")
    return path


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    _require_file(path)
    return pd.read_csv(path, **kwargs)


@st.cache_data
def load_horizon_results() -> pd.DataFrame:
    return _read_csv(HORIZON_RESULTS_PATH)


@st.cache_data
def load_model_comparison() -> pd.DataFrame:
    return _read_csv(MODEL_COMPARISON_PATH)


@st.cache_data
def load_congestion_metrics() -> pd.DataFrame:
    return _read_csv(CONGESTION_METRICS_PATH)


@st.cache_data
def load_congestion_confusion_matrix() -> pd.DataFrame:
    return _read_csv(
        CONGESTION_CONFUSION_MATRIX_PATH,
        index_col=0,
    )


@st.cache_data
def load_congestion_predictions() -> pd.DataFrame:
    return _read_csv(CONGESTION_PREDICTIONS_PATH)


@st.cache_data
def load_routing_pair_summary() -> pd.DataFrame:
    return _read_csv(ROUTING_PAIR_SUMMARY_PATH)


@st.cache_data
def load_routing_pair_evaluation() -> pd.DataFrame:
    return _read_csv(ROUTING_PAIR_EVALUATION_PATH)


@st.cache_data
def load_processed_traffic_features() -> pd.DataFrame:
    path = _require_file(PROCESSED_TRAFFIC_PATH)
    return pd.read_pickle(path)


@st.cache_resource
def load_model_pipeline(
    horizon: Literal["5min", "15min", "30min"],
) -> Pipeline:
    path = _require_file(MODEL_PATHS[horizon])
    pipeline = joblib.load(path)

    if not isinstance(pipeline, Pipeline):
        raise TypeError(
            f"Expected a sklearn Pipeline at {path}, "
            f"but found {type(pipeline).__name__}"
        )

    return pipeline


@st.cache_resource
def load_model_5min() -> Pipeline:
    return load_model_pipeline("5min")


@st.cache_resource
def load_model_15min() -> Pipeline:
    return load_model_pipeline("15min")


@st.cache_resource
def load_model_30min() -> Pipeline:
    return load_model_pipeline("30min")


__all__ = [
    "load_horizon_results",
    "load_model_comparison",
    "load_congestion_metrics",
    "load_congestion_confusion_matrix",
    "load_congestion_predictions",
    "load_routing_pair_summary",
    "load_routing_pair_evaluation",
    "load_processed_traffic_features",
    "load_model_pipeline",
    "load_model_5min",
    "load_model_15min",
    "load_model_30min",
]
