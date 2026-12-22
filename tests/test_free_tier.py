import pandas as pd
import pytest

from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import clean_usage_data
from cloud_cost_guard.models.free_tier import (
    FreeTierQuota,
    forecast_all_free_tier_services,
    forecast_service_exhaustion,
)


def test_free_tier_forecast_detects_at_risk_with_confidence_range() -> None:
    quota = FreeTierQuota(service="EC2", monthly_limit=750.0, unit="vCPU-hours")
    daily_usage = [45.0, 55.0, 50.0, 48.0, 52.0] * 2  # 10 days, mean=50/day, used=500
    last_date = pd.Timestamp("2026-01-10T00:00:00Z")

    result = forecast_service_exhaustion("EC2", daily_usage, last_date, quota, billing_cycle_days=30)

    assert result.used_qty == pytest.approx(500.0)
    assert result.remaining_qty == pytest.approx(250.0)
    assert result.utilization_pct == pytest.approx(66.67, abs=0.05)
    assert result.status == "AT_RISK"
    assert result.expected_days_remaining == pytest.approx(5.0)
    assert result.earliest_days_remaining <= result.expected_days_remaining <= result.latest_days_remaining
    assert result.exhaustion_date == "2026-01-15"
    assert "5.0 days" in result.alert_message


def test_free_tier_forecast_marks_exceeded_when_over_limit() -> None:
    quota = FreeTierQuota(service="EC2", monthly_limit=750.0, unit="vCPU-hours")
    result = forecast_service_exhaustion(
        "EC2", [100.0] * 10, pd.Timestamp("2026-01-10T00:00:00Z"), quota
    )
    assert result.status == "EXCEEDED"
    assert result.remaining_qty == 0.0
    assert result.expected_days_remaining == 0.0
    assert result.utilization_pct > 100.0


def test_free_tier_forecast_marks_on_track_when_burn_is_low() -> None:
    quota = FreeTierQuota(service="Lambda", monthly_limit=1.0, unit="1M-requests")
    result = forecast_service_exhaustion(
        "Lambda", [0.02] * 10, pd.Timestamp("2026-01-10T00:00:00Z"), quota
    )
    assert result.status == "ON_TRACK"
    assert result.expected_days_remaining == pytest.approx(40.0)


def test_forecast_all_free_tier_services_runs_on_clean_dataset() -> None:
    clean_df = clean_usage_data(generate_usage_dataset(days=10))
    forecasts = forecast_all_free_tier_services(clean_df)
    services = {f.service for f in forecasts}
    assert {"EC2", "S3", "RDS", "Lambda", "DATA_TRANSFER"}.issubset(services)


def test_free_tier_gauge_mode_uses_latest_snapshot_not_cumulative_sum() -> None:
    quota = FreeTierQuota(service="S3", monthly_limit=5.0, unit="GB", metric_type="gauge")
    # Daily snapshots: 3.0 -> 3.2 -> 3.4 -> 3.6 GB (+0.2 GB/day)
    result = forecast_service_exhaustion(
        "S3",
        [3.0, 3.2, 3.4, 3.6],
        pd.Timestamp("2026-01-04T00:00:00Z"),
        quota,
        billing_cycle_days=30,
    )
    assert result.used_qty == pytest.approx(3.6)
    assert result.remaining_qty == pytest.approx(1.4)
    assert result.daily_burn_rate == pytest.approx(0.2)
    assert result.expected_days_remaining == pytest.approx(7.0)
    assert result.status == "AT_RISK"