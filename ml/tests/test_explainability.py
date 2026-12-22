"""Sprint 10 tests for forecast, anomaly, and recommendation explainability."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.explainability.anomaly_explainer import explain_flagged_anomalies
from ml.explainability.forecast_explainer import compute_ridge_feature_importance
from ml.explainability.recommendation_explainer import explain_recommendations


def test_ridge_feature_importance_returns_sorted_attributions() -> None:
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    df = pd.DataFrame(
        {"date": dates, "total_cost_usd": np.linspace(5.0, 15.0, 40)}
    )
    imp = compute_ridge_feature_importance(df)
    assert len(imp) > 0
    mags = [abs(item["standardized_coefficient"]) for item in imp]
    assert mags == sorted(mags, reverse=True)


def test_anomaly_explainer_includes_non_causal_note_and_idle_details() -> None:
    det_df = pd.DataFrame(
        [
            {
                "date": "2026-06-20",
                "account_id": "a1",
                "service": "EC2",
                "resource_id": "ec2-01",
                "usage_amount": 24.0,
                "usage_unit": "instance-hours",
                "avg_cpu_utilization": 3.2,
                "anomaly_score": 0.65,
                "flag_usage_zscore": False,
                "flag_cost_rolling_z": False,
                "flag_idle_ec2_rule": True,
            },
            {
                "date": "2026-06-21",
                "account_id": "a1",
                "service": "DataTransfer",
                "resource_id": "egress-01",
                "usage_amount": 3.0,
                "usage_unit": "GB",
                "avg_cpu_utilization": None,
                "anomaly_score": 0.05,
                "flag_usage_zscore": False,
                "flag_cost_rolling_z": False,
                "flag_idle_ec2_rule": False,
            },
            {
                "date": "2026-06-22",
                "account_id": "a1",
                "service": "DataTransfer",
                "resource_id": "egress-01",
                "usage_amount": 18.0,
                "usage_unit": "GB",
                "avg_cpu_utilization": None,
                "anomaly_score": 0.85,
                "flag_usage_zscore": True,
                "flag_cost_rolling_z": False,
                "flag_idle_ec2_rule": False,
            },
        ]
    )
    exps = explain_flagged_anomalies(det_df)
    assert len(exps) == 2
    spike_exp = next(e for e in exps if e["service"] == "DataTransfer")
    assert spike_exp["usage_vs_baseline_ratio"] == 6.0
    assert "root cause" in spike_exp["human_explanation"].lower()


def test_recommendation_explainer_identifies_top_risk_driver() -> None:
    recs = [
        {
            "recommendation_id": "REC-001",
            "account_id": "a1",
            "service": "DataTransfer",
            "severity": "Critical",
            "category": "free_tier_limit",
            "explanation": "Projected to exceed quota.",
        }
    ]
    risk_df = pd.DataFrame(
        [
            {
                "account_id": "a1",
                "service": "DataTransfer",
                "quota_score": 1.0,
                "anomaly_score_component": 0.2,
                "financial_score": 0.3,
                "uncertainty_score": 0.1,
            }
        ]
    )
    enriched = explain_recommendations(recs, risk_df)
    assert enriched[0]["primary_risk_driver"] == "quota_pressure"