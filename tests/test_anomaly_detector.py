from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloud_cost_guard.features.engineer import ANOMALY_FEATURE_COLUMNS
from cloud_cost_guard.models.anomaly_detector import (
    BaseAnomalyDetector,
    HybridCostGuardDetector,
    IsolationForestDetector,
    RollingMedianMADDetector,
    ZScoreAnomalyDetector,
    evaluate_anomaly_predictions,
    get_detector_metadata,
    load_detector,
    save_detector,
)


def _make_synthetic_feature_df(n_normal: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {col: rng.normal(0.0, 0.2, size=n_normal + 2) for col in ANOMALY_FEATURE_COLUMNS}
    df = pd.DataFrame(data)
    df["has_cpu_metric"] = 1
    df["cpu_utilization_pct"] = 50.0
    df["cost_usd"] = 0.50
    df["cost_roll_mean_24h"] = 0.50
    # Inject 2 clear spikes at the end
    df.loc[n_normal:, ["cost_zscore_24h", "usage_ratio_24h", "cost_per_cpu", "cost_usd"]] = 15.0
    return df


def test_zscore_detector_flags_extreme_scores_and_preserves_input() -> None:
    df = pd.DataFrame({"cost_zscore_24h": [0.2, -0.5, 3.1, -4.0]})
    det = ZScoreAnomalyDetector(z_threshold=3.0).fit(df)

    preds = det.predict(df)
    assert preds.tolist() == [False, False, True, True]

    annotated = det.detect(df)
    assert "predicted_anomaly" not in df.columns
    assert annotated["predicted_anomaly"].tolist() == [False, False, True, True]
    assert annotated["anomaly_score"].tolist() == [0.2, 0.5, 3.1, 4.0]


def test_isolation_forest_assigns_higher_scores_to_outliers() -> None:
    df = _make_synthetic_feature_df(n_normal=60)
    det = IsolationForestDetector(contamination=0.05, random_state=42).fit(df)

    scores = det.score_samples(df)
    preds = det.predict(df)

    normal_median_score = float(np.median(scores[:60]))
    assert np.all(scores[60:] > normal_median_score)
    assert preds[60:].all()


def test_isolation_forest_is_reproducible() -> None:
    df = _make_synthetic_feature_df(n_normal=40)
    d1 = IsolationForestDetector(contamination=0.05, random_state=42).fit(df)
    d2 = IsolationForestDetector(contamination=0.05, random_state=42).fit(df)

    np.testing.assert_allclose(d1.score_samples(df), d2.score_samples(df))
    assert np.array_equal(d1.predict(df), d2.predict(df))


def test_hybrid_detector_catches_idle_and_filters_recovery_drop() -> None:
    df = _make_synthetic_feature_df(n_normal=60)
    # Row 0: simulate idle compute resource (zero cost spike, tiny CPU)
    df.loc[0, "cpu_utilization_pct"] = 1.5
    df.loc[0, "cost_usd"] = 0.40
    # Row 1: simulate post-spike recovery drop back to normal
    df.loc[1, "cost_zscore_24h"] = -3.5
    df.loc[1, "usage_ratio_24h"] = 0.25
    df.loc[1, "cpu_utilization_pct"] = 45.0

    det = HybridCostGuardDetector(contamination=0.05, random_state=42).fit(df)
    annotated = det.detect(df)

    assert annotated.loc[0, "predicted_anomaly"]
    assert annotated.loc[0, "predicted_type"] == "idle_resource"
    assert not annotated.loc[1, "predicted_anomaly"]
    assert annotated.loc[60:, "predicted_anomaly"].all()


def test_save_and_load_detector_round_trip(tmp_path: Path) -> None:
    df = _make_synthetic_feature_df(n_normal=40)
    det = HybridCostGuardDetector(contamination=0.05, random_state=42).fit(df)

    model_file = tmp_path / "artifacts" / "hybrid.joblib"
    save_detector(det, model_file)
    loaded = load_detector(model_file)

    assert np.array_equal(det.predict(df), loaded.predict(df))
    np.testing.assert_allclose(det.score_samples(df), loaded.score_samples(df))


def test_anomaly_detector_validation_errors() -> None:
    with pytest.raises(ValueError, match="contamination"):
        IsolationForestDetector(contamination=0.0)

    with pytest.raises(RuntimeError, match="fitted before"):
        IsolationForestDetector().predict(_make_synthetic_feature_df(10))

    metrics = evaluate_anomaly_predictions([True, False, True], [False, False, True])
    assert metrics.precision == 1.0
    assert metrics.recall == 0.5


def test_hybrid_detector_requires_sustained_idle_window() -> None:
    df = _make_synthetic_feature_df(n_normal=20)[:20].copy()
    df["timestamp"] = pd.date_range("2026-01-01", periods=20, freq="h", tz="UTC")
    df["resource_id"] = "i-dev-test"

    # Short 2-hour night dip should NOT trigger sustained idle
    df.loc[2:3, "cpu_utilization_pct"] = 2.0
    # Sustained 6-hour idle block (hours 10..15) SHOULD trigger starting at hour 15
    df.loc[10:15, "cpu_utilization_pct"] = 2.0

    det = HybridCostGuardDetector(
        contamination=0.05, idle_min_hours=6, score_offset=0.5, random_state=42
    ).fit(df)
    preds = det.predict(df)

    assert not preds[2:4].any()
    assert not preds[10:15].any()
    assert preds[15]


def test_save_detector_rejects_main_module(tmp_path: Path) -> None:
    main_cls = type("MainOnlyDetector", (BaseAnomalyDetector,), {"__module__": "__main__"})
    with pytest.raises(ValueError, match="__main__"):
        save_detector(main_cls(), tmp_path / "bad.joblib")


def test_rolling_median_mad_detector_flags_spike() -> None:
    df = pd.DataFrame({"cost_usd": [1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 10.0]})
    det = RollingMedianMADDetector(window=5, z_threshold=3.5).fit(df)
    preds = det.predict(df)
    assert not preds[:-1].any()
    assert preds[-1]


def test_save_and_load_verifies_sha256_integrity(tmp_path: Path) -> None:
    df = _make_synthetic_feature_df(n_normal=40)
    det = HybridCostGuardDetector(contamination=0.05, random_state=42).fit(df)

    model_file = tmp_path / "artifacts" / "hybrid.joblib"
    save_detector(det, model_file, version="v2", metadata={"source": "unit_test"})
    meta = get_detector_metadata(model_file)
    assert meta is not None
    assert meta["version"] == "v2"
    assert len(meta["artifact_sha256"]) == 64

    model_file.write_bytes(b"corrupted-artifact-bytes")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_detector(model_file)