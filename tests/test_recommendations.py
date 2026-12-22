import pandas as pd
import pytest

from cloud_cost_guard.recommendations.advisor import (
    build_recommendation_report,
    generate_recommendations,
)


def _make_annotated_df() -> pd.DataFrame:
    rows = []
    # 10 hours of idle EC2 at $0.20/hr
    for h in range(10):
        rows.append(
            {
                "timestamp": pd.Timestamp("2026-01-10T00:00:00Z") + pd.Timedelta(hours=h),
                "resource_id": "i-dev-01",
                "service": "EC2",
                "region": "us-west-2",
                "environment": "dev",
                "predicted_anomaly": True,
                "predicted_type": "idle_resource",
                "cost_usd": 0.20,
                "cost_roll_mean_24h": 0.20,
                "has_cpu_metric": 1,
                "cpu_utilization_pct": 1.5,
                "cost_per_cpu": 0.133,
                "network_ratio_24h": 0.2,
                "anomaly_score": 0.25,
            }
        )
    # 5 hours of S3 runaway at $5.00/hr vs $1.00/hr baseline
    for h in range(5):
        rows.append(
            {
                "timestamp": pd.Timestamp("2026-01-15T00:00:00Z") + pd.Timedelta(hours=h),
                "resource_id": "bucket-01",
                "service": "S3",
                "region": "us-east-1",
                "environment": "prod",
                "predicted_anomaly": True,
                "predicted_type": "storage_runaway",
                "cost_usd": 5.00,
                "cost_roll_mean_24h": 1.00,
                "has_cpu_metric": 0,
                "cpu_utilization_pct": 0.0,
                "cost_per_cpu": 0.0,
                "network_ratio_24h": 8.0,
                "anomaly_score": 0.19,
            }
        )
    return pd.DataFrame(rows)


def test_generate_recommendations_returns_empty_when_no_anomalies() -> None:
    df = _make_annotated_df()
    df["predicted_anomaly"] = False
    assert generate_recommendations(df) == []


def test_generate_recommendations_groups_and_calculates_savings() -> None:
    recs = generate_recommendations(_make_annotated_df(), min_hours=2)

    assert len(recs) == 2
    assert recs[0].resource_id == "bucket-01"
    assert recs[0].observed_waste_usd == pytest.approx(20.0)
    assert recs[0].severity == "high"
    assert any("8.0x" in d for d in recs[0].drivers)

    assert recs[1].resource_id == "i-dev-01"
    assert recs[1].observed_waste_usd == pytest.approx(2.0)
    assert "1.5%" in recs[1].explanation


def test_generate_recommendations_marks_crypto_critical_and_filters_short_bursts() -> None:
    df = _make_annotated_df().iloc[:3].copy()
    df["predicted_type"] = "crypto_mining_spike"
    df["cpu_utilization_pct"] = 97.0
    df.loc[2, "resource_id"] = "other-1hr-blip"

    recs = generate_recommendations(df, min_hours=2)
    assert len(recs) == 1
    assert recs[0].severity == "critical"
    assert recs[0].hours_flagged == 2


def test_build_recommendation_report_aggregates_and_filters_dust_alerts() -> None:
    df = _make_annotated_df()
    dust = df.iloc[:2].copy()
    dust["resource_id"] = "i-tiny-noise"
    dust["cost_usd"] = 0.05
    combined = pd.concat([df, dust], ignore_index=True)

    report = build_recommendation_report(combined, min_hours=2, min_waste_usd=1.0)
    assert report.total_recommendations == 2
    assert report.high_count == 2
    assert report.critical_count == 0
    assert report.total_observed_waste_usd == pytest.approx(22.0)
    assert '"bucket-01"' in report.model_dump_json()


def test_build_recommendation_report_handles_empty_anomalies() -> None:
    df = _make_annotated_df()
    df["predicted_anomaly"] = False
    report = build_recommendation_report(df)

    assert report.total_recommendations == 0
    assert report.total_observed_waste_usd == 0.0
    assert report.recommendations == []


def test_recommendations_skip_savings_when_billing_delayed_or_zero() -> None:
    df = _make_annotated_df().iloc[:4].copy()
    df["is_billing_delayed"] = True
    df["cost_usd"] = 0.0
    recs = generate_recommendations(df, min_hours=2)

    assert len(recs) == 1
    assert recs[0].savings_estimated is False
    assert recs[0].observed_waste_usd == 0.0
    assert any("delayed or zero billing" in d for d in recs[0].drivers)


def test_recommendations_scale_daily_rows_by_days_not_hours() -> None:
    df = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-06-01T00:00:00Z") + pd.Timedelta(days=d),
                "resource_id": "i-daily-idle",
                "service": "EC2",
                "region": "us-east-1",
                "environment": "dev",
                "predicted_anomaly": True,
                "predicted_type": "idle_resource",
                "cost_usd": 10.0,
                "cost_roll_mean_24h": 10.0,
                "has_cpu_metric": 1,
                "cpu_utilization_pct": 1.0,
                "cost_per_cpu": 10.0,
                "network_ratio_24h": 0.5,
                "anomaly_score": 0.30,
            }
            for d in range(2)
        ]
    )
    recs = generate_recommendations(df, min_hours=2)
    assert len(recs) == 1
    assert recs[0].hours_flagged == 48
    assert recs[0].observed_waste_usd == pytest.approx(20.0)
    # 10.0/day * (730 / 24) = 304.17/month rather than 7300.00/month
    assert recs[0].estimated_monthly_savings_usd == pytest.approx(304.17, abs=0.05)

    report = build_recommendation_report(df, min_hours=2, min_waste_usd=1.0)
    assert report.automated_action_allowed is False
    assert "Read-only" in report.disclaimer
