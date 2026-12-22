"""Sprint 7 tests for statistical, Isolation Forest, and hybrid anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.anomaly_detection.anomaly_pipeline import run_anomaly_detection
from ml.anomaly_detection.statistical_detector import (
    detect_iqr_anomalies,
    detect_rolling_zscore_anomalies,
    detect_zscore_anomalies,
)
from ml.data_generation.dataset_generator import generate_synthetic_datasets
from ml.evaluation.anomaly_metrics import evaluate_anomaly_predictions
from ml.feature_engineering.feature_pipeline import build_usage_billing_features
from ml.preprocessing.data_cleaner import clean_usage_billing
from ml.preprocessing.data_transformer import merge_entitlements
from ml.preprocessing.missing_values import handle_missing_values


def test_anomaly_metrics_computation_and_per_scenario_recall() -> None:
    y_true = np.array([False, False, True, True, False])
    y_pred = np.array([False, True, True, False, False])
    scenarios = pd.Series(["normal", "normal", "spike_a", "spike_b", "normal"])

    m = evaluate_anomaly_predictions(y_true, y_pred, scenario_names=scenarios)
    assert m["tp"] == 1
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1_score"] == pytest.approx(0.5)
    assert m["per_scenario_recall"]["spike_a"]["recall"] == 1.0
    assert m["per_scenario_recall"]["spike_b"]["recall"] == 0.0


def test_statistical_detectors_flag_obvious_spike() -> None:
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    values = [10.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(30)]
    values[25] = 100.0  # clear 10x spike
    df = pd.DataFrame({"date": dates, "account_id": "a", "service": "S3", "resource_id": "r", "val": values})

    zf, _ = detect_zscore_anomalies(df, ("account_id", "service", "resource_id"), "val", threshold=3.0)
    iqf, _ = detect_iqr_anomalies(df, ("account_id", "service", "resource_id"), "val", factor=1.5)
    rzf, _ = detect_rolling_zscore_anomalies(df, ("account_id", "service", "resource_id"), "val", window=10, threshold=3.0)

    assert bool(zf.iloc[25]) is True
    assert bool(iqf.iloc[25]) is True
    assert bool(rzf.iloc[25]) is True


def test_anomaly_pipeline_excludes_delayed_billing_from_cost_flags() -> None:
    u_raw, ent_df, _ = generate_synthetic_datasets("2026-01-01", 90, seed=42)
    u_clean, _ = clean_usage_billing(u_raw)
    u_ready, _ = handle_missing_values(u_clean)
    u_merged = merge_entitlements(u_ready, ent_df)
    feat_df = build_usage_billing_features(u_merged)

    det_df, report = run_anomaly_detection(feat_df, random_state=42)

    delayed = det_df[det_df["is_billing_delayed"]]
    assert (~delayed["flag_cost_rolling_z"]).all()
    assert ((det_df["anomaly_score"] >= 0.0) & (det_df["anomaly_score"] <= 1.0)).all()
    assert "hybrid_ensemble" in report["detectors"]
    assert report["detectors"]["idle_ec2_cpu_rule"]["per_scenario_recall"]["idle_ec2"]["recall"] == 1.0