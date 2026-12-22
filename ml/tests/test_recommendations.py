"""Sprint 9 tests for read-only, evidence-backed FinOps recommendations."""

from __future__ import annotations

import pandas as pd

from ml.recommendations.recommendation_engine import generate_recommendations


def test_recommendations_cover_idle_ec2_free_tier_and_spikes() -> None:
    risk_df = pd.DataFrame(
        [
            {
                "account_id": "acct-startup-free",
                "service": "DataTransfer",
                "risk_score": 75.0,
                "severity": "Critical",
                "recent_flagged_days_14d": 1,
            },
            {
                "account_id": "acct-mature-paid",
                "service": "EC2",
                "risk_score": 10.0,
                "severity": "Low",
                "recent_flagged_days_14d": 10,
            },
        ]
    )
    limit_df = pd.DataFrame(
        [
            {
                "account_id": "acct-startup-free",
                "service": "DataTransfer",
                "billing_period": "2026-07",
                "usage_unit": "GB",
                "monthly_free_limit": 100.0,
                "projected_utilization_pct": 130.0,
                "status": "will_exhaust_likely",
                "estimated_exhaustion_date": "2026-07-23",
                "earliest_exhaustion_date": "2026-07-20",
            },
            {
                "account_id": "acct-mature-paid",
                "service": "EC2",
                "billing_period": "2026-07",
                "usage_unit": "instance-hours",
                "monthly_free_limit": None,
                "projected_utilization_pct": None,
                "status": "not_applicable",
                "estimated_exhaustion_date": None,
                "earliest_exhaustion_date": None,
            },
        ]
    )
    dates = pd.date_range("2026-06-20", periods=10, freq="D")
    rows = []
    for i, d in enumerate(dates):
        rows.append(
            {
                "date": d,
                "account_id": "acct-mature-paid",
                "service": "EC2",
                "resource_id": "ec2-batch-01",
                "usage_amount": 24.0,
                "cost_usd": 1.0,
                "avg_cpu_utilization": 3.5,
                "flag_usage_zscore": False,
                "flag_cost_rolling_z": False,
                "flag_idle_ec2_rule": True,
            }
        )
        rows.append(
            {
                "date": d,
                "account_id": "acct-startup-free",
                "service": "DataTransfer",
                "resource_id": "egress-nat-01",
                "usage_amount": 20.0 if i == 9 else 3.0,
                "cost_usd": 1.8 if i == 9 else 0.1,
                "avg_cpu_utilization": None,
                "flag_usage_zscore": i == 9,
                "flag_cost_rolling_z": False,
                "flag_idle_ec2_rule": False,
            }
        )
    det_df = pd.DataFrame(rows)

    recs = generate_recommendations(risk_df, limit_df, det_df)
    categories = {r.category for r in recs}

    assert {"idle_resource", "free_tier_limit", "anomaly_spike"} == categories
    assert recs[0].severity == "Critical"
    assert all(r.automated_action_allowed is False for r in recs)
    assert all(r.problem and r.suggested_action and r.explanation and r.evidence for r in recs)
    idle_rec = next(r for r in recs if r.category == "idle_resource")
    assert idle_rec.estimated_impact_usd == 21.0  # 1.0 * 30 * 0.70