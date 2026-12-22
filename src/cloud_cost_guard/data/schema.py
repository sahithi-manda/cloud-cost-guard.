from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AWSService(StrEnum):
    EC2 = "EC2"
    S3 = "S3"
    RDS = "RDS"
    LAMBDA = "Lambda"
    EKS = "EKS"
    DATA_TRANSFER = "DataTransfer"


class AWSRegion(StrEnum):
    US_EAST_1 = "us-east-1"
    US_WEST_2 = "us-west-2"
    EU_WEST_1 = "eu-west-1"
    AP_SOUTH_1 = "ap-south-1"


class Environment(StrEnum):
    PROD = "prod"
    STAGING = "staging"
    DEV = "dev"


class AnomalyType(StrEnum):
    NONE = "none"
    CRYPTO_MINING_SPIKE = "crypto_mining_spike"
    IDLE_RESOURCE = "idle_resource"
    STORAGE_RUNAWAY = "storage_runaway"
    AUTOSCALING_BURST = "autoscaling_burst"


COMPUTE_SERVICES = frozenset({AWSService.EC2, AWSService.RDS, AWSService.EKS})

EXPECTED_USAGE_UNITS: dict[AWSService, frozenset[str]] = {
    AWSService.EC2: frozenset({"vCPU-hours", "instance-hours"}),
    AWSService.S3: frozenset({"GB-month", "GB"}),
    AWSService.RDS: frozenset({"DB-hours"}),
    AWSService.LAMBDA: frozenset({"1M-requests", "requests"}),
    AWSService.EKS: frozenset({"node-hours"}),
    AWSService.DATA_TRANSFER: frozenset({"GB"}),
}


class UsageRecord(BaseModel):
    """Validated schema for a single hourly AWS service usage and cost record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp: datetime
    account_id: str = Field(pattern=r"^\d{12}$", description="12-digit AWS account ID")
    service: AWSService
    region: AWSRegion
    environment: Environment
    resource_id: str = Field(min_length=1, max_length=64)
    usage_qty: float = Field(ge=0.0, description="Consumed units in this interval")
    usage_unit: str = Field(min_length=1, max_length=32)
    cpu_utilization_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    network_out_gb: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(ge=0.0, description="Hourly cost in USD")
    is_anomaly: bool = False
    anomaly_type: AnomalyType = AnomalyType.NONE

    @model_validator(mode="after")
    def validate_domain_rules(self) -> UsageRecord:
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware (e.g., UTC)")

        if self.service in COMPUTE_SERVICES and self.cpu_utilization_pct is None:
            raise ValueError(
                f"cpu_utilization_pct is required for compute service {self.service.value}"
            )

        allowed_units = EXPECTED_USAGE_UNITS.get(self.service)
        if allowed_units and self.usage_unit not in allowed_units:
            raise ValueError(
                f"Invalid usage_unit '{self.usage_unit}' for {self.service.value}; "
                f"expected one of {sorted(allowed_units)}"
            )

        if not self.is_anomaly and self.anomaly_type != AnomalyType.NONE:
            raise ValueError("anomaly_type must be 'none' when is_anomaly is False")

        if self.is_anomaly and self.anomaly_type == AnomalyType.NONE:
            raise ValueError("anomaly_type cannot be 'none' when is_anomaly is True")

        return self


if __name__ == "__main__":
    sample = UsageRecord(
        timestamp=datetime(2026, 1, 15, 14, 0, tzinfo=timezone.utc),
        account_id="123456789012",
        service=AWSService.EC2,
        region=AWSRegion.US_EAST_1,
        environment=Environment.PROD,
        resource_id="i-0a1b2c3d4e5f60001",
        usage_qty=4.0,
        usage_unit="vCPU-hours",
        cpu_utilization_pct=62.5,
        network_out_gb=1.8,
        cost_usd=0.384,
    )
    print("Valid record created:")
    print(sample.model_dump_json(indent=2))