import pandas as pd
import pytest

from cloud_cost_guard.models.free_tier import FreeTierForecast
from cloud_cost_guard.models.risk_scorer import compute_risk_score


def _make_sample_annotated(
    anomaly_type: str = "none",
    predicted_anomaly: bool = False,
    cost_usd: float = 0.25,
    baseline_usd: float = 0.25,
) -> pd.DataFrame:
    rows = []
    for h in range(24):
        rows.append(
            {
                "timestamp": pd.Timestamp("2026-01-10T00:00:00Z") + pd.Timedelta(hours=h),
                "resource_id": "i-test-01",
                "service": "EC2",
                "usage_qty": 1.0,
                "network_out_gb": 0.1,
                "cost_usd": cost_usd,
                "cost_roll_mean_24h": baseline_usd,
                "predicted_anomaly": predicted_anomaly,
                "predicted_type": anomaly_type,
            }
        )
    return pd.DataFrame(rows)


def test_compute_risk_score_low_when_healthy() -> None:
    df = _make_sample_annotated()
    safe_quota = FreeTierForecast(
        service="EC2",
        unit="vCPU-hours",
        monthly_limit=750.0,
        used_qty=24.0,
        remaining_qty=726.0,
        utilization_pct=3.2,
        daily_burn_rate=24.0,
        status="ON_TRACK",
        expected_days_remaining=30.2,
        earliest_days_remaining=29.0,
        latest_days_remaining=31.0,
        exhaustion_date="2026-02-09",
        alert_message="EC2 on track",
    )
    report = compute_risk_score(df, free_tier_forecasts=[safe_quota])

    assert 0.0 <= report.overall_score < 25.0
    assert report.risk_tier == "low"
    assert report.top_risky_resources == []


def test_compute_risk_score_high_or_critical_on_crypto_spike_and_exceeded_quota() -> None:
    df = _make_sample_annotated(
        anomaly_type="crypto_mining_spike",
        predicted_anomaly=True,
        cost_usd=2.50,
        baseline_usd=0.50,
    )
    exceeded_quota = FreeTierForecast(
        service="EC2",
        unit="vCPU-hours",
        monthly_limit=750.0,
        used_qty=900.0,
        remaining_qty=0.0,
        utilization_pct=120.0,
        daily_burn_rate=90.0,
        status="EXCEEDED",
        expected_days_remaining=0.0,
        earliest_days_remaining=0.0,
        latest_days_remaining=0.0,
        exhaustion_date="2026-01-10",
        alert_message="Exceeded",
    )
    report = compute_risk_score(df, free_tier_forecasts=[exceeded_quota])

    assert report.overall_score >= 75.0
    assert report.risk_tier == "critical"
    assert len(report.top_risky_resources) == 1
    assert report.top_risky_resources[0].resource_id == "i-test-01"
    assert report.top_risky_resources[0].observed_waste_usd == pytest.approx(48.0)


def test_compute_risk_score_validates_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_risk_score(pd.DataFrame())

    bad = pd.DataFrame({"resource_id": ["r1"], "cost_usd": [1.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        compute_risk_score(bad)
