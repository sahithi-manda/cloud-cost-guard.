import pandas as pd
import pytest

from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import clean_usage_data
from cloud_cost_guard.models.free_tier import (
    FreeTierQuota,
    ServiceEntitlement,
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
    assert result.confidence == "low"
    assert result.predicted_usage_7_days == pytest.approx(5.0)
    assert result.predicted_usage_30_days == pytest.approx(9.6)
    assert "(4 days)" in result.data_period


def test_entitlements_override_limits_support_gauge_and_not_applicable() -> None:
    df = pd.DataFrame(
        [
            {
                "timestamp": "2026-06-01T00:00:00Z",
                "account_id": "123456789012",
                "service": "EC2",
                "region": "us-east-1",
                "environment": "prod",
                "resource_id": "i-01",
                "usage_qty": 24.0,
                "usage_unit": "instance-hours",
                "cpu_utilization_pct": 40.0,
                "network_out_gb": 1.0,
                "cost_usd": 0.5,
            },
            {
                "timestamp": "2026-06-01T00:00:00Z",
                "account_id": "123456789012",
                "service": "S3",
                "region": "us-east-1",
                "environment": "prod",
                "resource_id": "b-01",
                "usage_qty": 3.0,
                "usage_unit": "GB",
                "cpu_utilization_pct": None,
                "network_out_gb": 0.5,
                "cost_usd": 0.1,
            },
            {
                "timestamp": "2026-06-02T00:00:00Z",
                "account_id": "123456789012",
                "service": "DataTransfer",
                "region": "us-east-1",
                "environment": "prod",
                "resource_id": "nat-01",
                "usage_qty": 20.0,
                "usage_unit": "GB",
                "cpu_utilization_pct": None,
                "network_out_gb": 0.0,
                "cost_usd": 1.8,
            },
        ]
    )
    clean_df = clean_usage_data(df)
    entitlements = [
        ServiceEntitlement(
            service="EC2",
            free_tier_type="none",
            free_tier_applicable=False,
            monthly_free_limit=None,
        ),
        ServiceEntitlement(
            service="S3",
            usage_unit="GB",
            free_tier_type="12_month_free",
            free_tier_applicable=True,
            monthly_free_limit=10.0,
            metric_type="gauge",
        ),
        ServiceEntitlement(
            service="DataTransfer",
            usage_unit="GB",
            free_tier_type="always_free",
            free_tier_applicable=True,
            monthly_free_limit=100.0,
            metric_type="additive",
        ),
    ]
    forecasts = {f.service: f for f in forecast_all_free_tier_services(clean_df, entitlements=entitlements)}

    assert forecasts["EC2"].status == "NOT_APPLICABLE"
    assert forecasts["EC2"].monthly_limit == 0.0
    assert "not applicable" in forecasts["EC2"].alert_message.lower()
    assert forecasts["S3"].monthly_limit == pytest.approx(10.0)
    assert forecasts["S3"].used_qty == pytest.approx(3.0)
    assert forecasts["DataTransfer"].used_qty == pytest.approx(20.0)


def test_per_row_metric_type_selects_gauge_vs_additive_automatically() -> None:
    s3_gauge_df = clean_usage_data(
        pd.DataFrame(
            [
                {
                    "timestamp": "2026-06-01T00:00:00Z",
                    "account_id": "123456789012",
                    "service": "S3",
                    "region": "us-east-1",
                    "environment": "prod",
                    "resource_id": "bucket-01",
                    "usage_qty": 3.0,
                    "usage_unit": "GB",
                    "metric_type": "gauge",
                    "cpu_utilization_pct": None,
                    "network_out_gb": 0.0,
                    "cost_usd": 0.07,
                },
                {
                    "timestamp": "2026-06-02T00:00:00Z",
                    "account_id": "123456789012",
                    "service": "S3",
                    "region": "us-east-1",
                    "environment": "prod",
                    "resource_id": "bucket-01",
                    "usage_qty": 3.5,
                    "usage_unit": "GB",
                    "metric_type": "gauge",
                    "cpu_utilization_pct": None,
                    "network_out_gb": 0.0,
                    "cost_usd": 0.08,
                },
            ]
        )
    )
    by_svc = {f.service: f for f in forecast_all_free_tier_services(s3_gauge_df)}
    assert by_svc["S3"].used_qty == pytest.approx(3.5)
    assert by_svc["S3"].daily_burn_rate == pytest.approx(0.5)