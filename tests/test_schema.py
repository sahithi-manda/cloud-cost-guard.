from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from cloud_cost_guard.data.schema import (
    AWSRegion,
    AWSService,
    AnomalyType,
    Environment,
    UsageRecord,
)


def make_valid_ec2_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "timestamp": datetime(2026, 1, 15, 14, 0, tzinfo=timezone.utc),
        "account_id": "123456789012",
        "service": AWSService.EC2,
        "region": AWSRegion.US_EAST_1,
        "environment": Environment.PROD,
        "resource_id": "i-0a1b2c3d4e5f60001",
        "usage_qty": 4.0,
        "usage_unit": "vCPU-hours",
        "cpu_utilization_pct": 55.0,
        "network_out_gb": 1.2,
        "cost_usd": 0.384,
        "is_anomaly": False,
        "anomaly_type": AnomalyType.NONE,
    }
    payload.update(overrides)
    return payload


def test_valid_ec2_record_succeeds() -> None:
    record = UsageRecord(**make_valid_ec2_payload())
    assert record.service == AWSService.EC2
    assert record.cost_usd == 0.384


def test_s3_record_allows_none_cpu() -> None:
    record = UsageRecord(
        **make_valid_ec2_payload(
            service=AWSService.S3,
            resource_id="bucket-analytics-prod",
            usage_unit="GB-month",
            cpu_utilization_pct=None,
        )
    )
    assert record.cpu_utilization_pct is None


def test_ec2_requires_cpu_utilization() -> None:
    with pytest.raises(ValidationError, match="cpu_utilization_pct is required"):
        UsageRecord(**make_valid_ec2_payload(cpu_utilization_pct=None))


def test_negative_cost_is_rejected() -> None:
    with pytest.raises(ValidationError):
        UsageRecord(**make_valid_ec2_payload(cost_usd=-5.0))


def test_anomaly_label_mismatch_is_rejected() -> None:
    with pytest.raises(ValidationError, match="anomaly_type cannot be 'none'"):
        UsageRecord(
            **make_valid_ec2_payload(
                is_anomaly=True,
                anomaly_type=AnomalyType.NONE,
            )
        )


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        UsageRecord(
            **make_valid_ec2_payload(timestamp=datetime(2026, 1, 15, 14, 0))
        )


def test_invalid_service_usage_unit_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Invalid usage_unit"):
        UsageRecord(**make_valid_ec2_payload(service=AWSService.EC2, usage_unit="GB"))


def test_data_transfer_service_allows_gb_without_cpu() -> None:
    record = UsageRecord(
        **make_valid_ec2_payload(
            service=AWSService.DATA_TRANSFER,
            resource_id="nat-egress-prod",
            usage_qty=12.5,
            usage_unit="GB",
            cpu_utilization_pct=None,
        )
    )
    assert record.service == AWSService.DATA_TRANSFER
    assert record.cpu_utilization_pct is None