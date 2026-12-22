"""End-to-end anomaly detection benchmark & output pipeline (Sprint 7).

Usage (from repository root):
    python -m ml.anomaly_detection.anomaly_pipeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config.constants import SERVICE_EC2, SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.data_generation.schema import SYNTHETIC_LABEL_COLUMNS
from ml.evaluation.anomaly_metrics import evaluate_anomaly_predictions
from ml.feature_engineering.feature_pipeline import FEATURES_USAGE_FILENAME
from ml.anomaly_detection.isolation_forest import detect_isolation_forest_anomalies
from ml.anomaly_detection.statistical_detector import (
    detect_iqr_anomalies,
    detect_rolling_zscore_anomalies,
    detect_zscore_anomalies,
)
from ml.utils.logger import get_logger

ANOMALY_METRICS_FILENAME = "anomaly_metrics.json"
ANOMALY_DETECTIONS_FILENAME = "anomaly_detections.csv"
GROUP_COLS = ("account_id", "service", "resource_id")


def run_anomaly_detection(
    features_df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run statistical + Isolation Forest detectors with zero label leakage.

    Synthetic labels (if present) are popped out BEFORE running any detector
    and used strictly afterward inside ``evaluate_anomaly_predictions``.
    """
    # Strictly isolate labels before any detector sees the data!
    has_labels = "is_anomaly" in features_df.columns
    y_true = features_df["is_anomaly"].astype(bool).copy() if has_labels else None
    scenarios = (
        features_df["scenario_name"].copy()
        if "scenario_name" in features_df.columns
        else None
    )

    drop_cols = [c for c in SYNTHETIC_LABEL_COLUMNS if c in features_df.columns]
    clean_df = features_df.drop(columns=drop_cols).copy()

    # Mask delayed billing rows so missing cost is NEVER flagged as a cost anomaly
    not_delayed = ~clean_df["is_billing_delayed"].astype(bool)

    usage_z_flag, usage_z_score = detect_zscore_anomalies(
        clean_df, GROUP_COLS, "usage_amount", threshold=3.0
    )
    usage_iqr_flag, usage_iqr_score = detect_iqr_anomalies(
        clean_df, GROUP_COLS, "usage_amount", factor=1.5
    )
    usage_rz_flag, usage_rz_score = detect_rolling_zscore_anomalies(
        clean_df, GROUP_COLS, "usage_amount", window=14, threshold=3.0
    )

    cost_rz_flag, cost_rz_score = detect_rolling_zscore_anomalies(
        clean_df, GROUP_COLS, "cost_usd", window=14, threshold=3.0
    )
    cost_rz_flag = cost_rz_flag & not_delayed

    iso_flag, iso_score = detect_isolation_forest_anomalies(
        clean_df, group_cols=GROUP_COLS, contamination=0.04, random_state=random_state
    )

    # Low-CPU deterministic rule for idle EC2 (full usage billed while CPU < 10%)
    idle_ec2_flag = (
        (clean_df["service"] == SERVICE_EC2)
        & (clean_df["usage_amount"] >= 20.0)
        & clean_df["avg_cpu_utilization"].notna()
        & (clean_df["avg_cpu_utilization"] < 10.0)
    )

    # Combined interpretable hybrid flag
    hybrid_flag = usage_rz_flag | cost_rz_flag | iso_flag | idle_ec2_flag

    # Normalize combined anomaly score in [0, 1] for Sprint 8 risk scoring
    raw_combined = (
        np.clip(usage_rz_score / 6.0, 0.0, 1.0) * 0.35
        + np.clip(cost_rz_score.where(not_delayed, 0.0) / 6.0, 0.0, 1.0) * 0.30
        + np.clip((iso_score + 0.2) / 0.4, 0.0, 1.0) * 0.25
        + idle_ec2_flag.astype(float) * 0.50
    ).clip(0.0, 1.0)

    out_df = clean_df[
        [
            "date",
            "billing_period",
            "account_id",
            "service",
            "resource_id",
            "usage_amount",
            "usage_unit",
            "cost_usd",
            "is_billing_delayed",
            "avg_cpu_utilization",
        ]
    ].copy()
    out_df["flag_usage_zscore"] = usage_z_flag
    out_df["flag_usage_iqr"] = usage_iqr_flag
    out_df["flag_usage_rolling_z"] = usage_rz_flag
    out_df["flag_cost_rolling_z"] = cost_rz_flag
    out_df["flag_isolation_forest"] = iso_flag
    out_df["flag_idle_ec2_rule"] = idle_ec2_flag
    out_df["detected_anomaly"] = hybrid_flag
    out_df["anomaly_score"] = np.round(raw_combined, 4)

    # Attach labels back at the very end purely for offline reporting/inspection
    if y_true is not None:
        out_df["true_is_anomaly"] = y_true.to_numpy()
    if scenarios is not None:
        out_df["true_scenario_name"] = scenarios.to_numpy()

    metrics_report: dict[str, Any] = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "total_rows": int(len(out_df)),
        "delayed_rows_excluded_from_cost_flags": int((~not_delayed).sum()),
        "detectors": {},
    }

    if y_true is not None:
        detector_cols = {
            "usage_zscore_3": usage_z_flag,
            "usage_iqr_1_5": usage_iqr_flag,
            "usage_rolling_z_14d": usage_rz_flag,
            "cost_rolling_z_14d": cost_rz_flag,
            "isolation_forest_per_resource": iso_flag,
            "idle_ec2_cpu_rule": idle_ec2_flag,
            "hybrid_ensemble": hybrid_flag,
        }
        for name, preds in detector_cols.items():
            metrics_report["detectors"][name] = evaluate_anomaly_predictions(
                y_true=y_true,
                y_pred=preds,
                scenario_names=scenarios,
            )

    return out_df, metrics_report


def main() -> None:
    """CLI entrypoint for Sprint 7 anomaly detection."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.anomaly_detection.anomaly_pipeline",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    feat_path = settings.data_processed_dir / FEATURES_USAGE_FILENAME
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing {feat_path}. Run: python -m ml.feature_engineering.feature_pipeline"
        )

    feat_df = pd.read_csv(feat_path, parse_dates=["date"])
    det_df, report = run_anomaly_detection(feat_df, random_state=settings.random_seed)

    det_path = settings.reports_metrics_dir / ANOMALY_DETECTIONS_FILENAME
    metrics_path = settings.reports_metrics_dir / ANOMALY_METRICS_FILENAME
    det_df.to_csv(det_path, index=False, encoding="utf-8")
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for name, m in report["detectors"].items():
        logger.info(
            "%-30s | P=%.3f | R=%.3f | F1=%.3f | TP=%d | FP=%d | FN=%d",
            name,
            m["precision"],
            m["recall"],
            m["f1_score"],
            m["tp"],
            m["fp"],
            m["fn"],
        )
    logger.info("Saved detections -> %s", det_path)
    logger.info("Saved metrics -> %s", metrics_path)


if __name__ == "__main__":
    main()