"""Synthetic AWS service and account profiles for Cloud Cost Guard.

IMPORTANT DISCLAIMER:
Every unit price, baseline consumption value, and free-tier quota defined here
is an ILLUSTRATIVE SYNTHETIC ASSUMPTION for software development and ML testing.
They are NOT live AWS pricing quotes or guarantees of actual account entitlements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from ml.config.constants import (
    FREE_TIER_12_MONTH,
    FREE_TIER_ALWAYS_FREE,
    FREE_TIER_NONE,
    SERVICE_DATA_TRANSFER,
    SERVICE_EC2,
    SERVICE_LAMBDA,
    SERVICE_METADATA,
    SERVICE_S3,
)


@dataclass(frozen=True)
class ServiceEntitlementProfile:
    """Account-specific free-tier rule for a single AWS service."""

    service: str
    free_tier_type: str
    free_tier_applicable: bool
    monthly_free_limit: float | None  # None when not applicable


@dataclass(frozen=True)
class ResourceProfile:
    """Baseline synthetic behavior for one simulated AWS resource."""

    account_id: str
    region: str
    service: str
    resource_id: str
    usage_type: str
    usage_unit: str
    metric_type: str
    base_daily_usage: float
    daily_growth_rate: float  # Compound daily fractional trend (e.g., 0.002 = +0.2%/day)
    weekly_amplitude: float  # Fractional weekday/weekend swing (0.0 to 0.5)
    noise_std_fraction: float  # Relative Gaussian noise std dev
    synthetic_unit_price_usd: float  # Illustrative synthetic price per billable unit
    base_cpu_utilization: float | None  # EC2 only (0-100); None for non-EC2 services


@dataclass(frozen=True)
class AccountProfile:
    """Simulated AWS account containing its resources and entitlement rules."""

    account_id: str
    description: str
    region: str
    resources: tuple[ResourceProfile, ...]
    entitlements: dict[str, ServiceEntitlementProfile]


# Explicit illustrative pricing notes exported into dataset_metadata.json
SYNTHETIC_PRICING_ASSUMPTIONS: Final[dict[str, str]] = {
    SERVICE_EC2: "Illustrative $0.0104/instance-hour (t3.micro) or $0.0416/instance-hour (t3.medium); synthetic only.",
    SERVICE_S3: "Illustrative $0.023/GB-Month (prorated daily by days in month); synthetic only.",
    SERVICE_LAMBDA: "Illustrative $0.0000002/request ($0.20 per 1M requests); synthetic only.",
    SERVICE_DATA_TRANSFER: "Illustrative $0.09/GB outbound internet egress; synthetic only.",
}


def _make_resource(
    account_id: str,
    region: str,
    service: str,
    resource_id: str,
    usage_type: str,
    base_daily_usage: float,
    daily_growth_rate: float,
    weekly_amplitude: float,
    noise_std_fraction: float,
    synthetic_unit_price_usd: float,
    base_cpu_utilization: float | None = None,
) -> ResourceProfile:
    """Create a ResourceProfile bound to canonical unit/metric_type metadata."""
    meta = SERVICE_METADATA[service]
    return ResourceProfile(
        account_id=account_id,
        region=region,
        service=service,
        resource_id=resource_id,
        usage_type=usage_type,
        usage_unit=meta["usage_unit"],
        metric_type=meta["metric_type"],
        base_daily_usage=base_daily_usage,
        daily_growth_rate=daily_growth_rate,
        weekly_amplitude=weekly_amplitude,
        noise_std_fraction=noise_std_fraction,
        synthetic_unit_price_usd=synthetic_unit_price_usd,
        base_cpu_utilization=base_cpu_utilization,
    )


def get_account_profiles() -> tuple[AccountProfile, ...]:
    """Return three distinct synthetic AWS account profiles.

    Profiles intentionally differ in free-tier eligibility, resource sizing, and
    growth patterns so downstream ML logic never assumes identical AWS accounts.
    """
    # 1. Newer startup account eligible for 12-month & always-free allowances
    startup = AccountProfile(
        account_id="acct-startup-free",
        description="Newer account inside its first 12 months with low/moderate workloads.",
        region="us-east-1",
        resources=(
            _make_resource(
                account_id="acct-startup-free",
                region="us-east-1",
                service=SERVICE_EC2,
                resource_id="ec2-web-01",
                usage_type="t3.micro",
                base_daily_usage=24.0,
                daily_growth_rate=0.0,
                weekly_amplitude=0.0,
                noise_std_fraction=0.01,
                synthetic_unit_price_usd=0.0104,
                base_cpu_utilization=32.0,
            ),
            _make_resource(
                account_id="acct-startup-free",
                region="us-east-1",
                service=SERVICE_S3,
                resource_id="s3-app-assets",
                usage_type="standard-storage",
                base_daily_usage=3.8,
                daily_growth_rate=0.004,
                weekly_amplitude=0.0,
                noise_std_fraction=0.02,
                synthetic_unit_price_usd=0.023,
            ),
            _make_resource(
                account_id="acct-startup-free",
                region="us-east-1",
                service=SERVICE_LAMBDA,
                resource_id="lambda-api-handler",
                usage_type="invocations",
                base_daily_usage=28_000.0,
                daily_growth_rate=0.003,
                weekly_amplitude=0.20,
                noise_std_fraction=0.08,
                synthetic_unit_price_usd=0.0000002,
            ),
            _make_resource(
                account_id="acct-startup-free",
                region="us-east-1",
                service=SERVICE_DATA_TRANSFER,
                resource_id="egress-nat-01",
                usage_type="internet-egress",
                base_daily_usage=2.8,
                daily_growth_rate=0.0025,
                weekly_amplitude=0.18,
                noise_std_fraction=0.09,
                synthetic_unit_price_usd=0.09,
            ),
        ),
        entitlements={
            SERVICE_EC2: ServiceEntitlementProfile(
                SERVICE_EC2, FREE_TIER_12_MONTH, True, 750.0
            ),
            SERVICE_S3: ServiceEntitlementProfile(
                SERVICE_S3, FREE_TIER_12_MONTH, True, 5.0
            ),
            SERVICE_LAMBDA: ServiceEntitlementProfile(
                SERVICE_LAMBDA, FREE_TIER_ALWAYS_FREE, True, 1_000_000.0
            ),
            SERVICE_DATA_TRANSFER: ServiceEntitlementProfile(
                SERVICE_DATA_TRANSFER, FREE_TIER_ALWAYS_FREE, True, 100.0
            ),
        },
    )

    # 2. Growing SaaS account: non-free-tier EC2 instance, growing S3/Lambda/egress
    growing = AccountProfile(
        account_id="acct-growing-mixed",
        description="Growing workload account using non-free-tier EC2 sizing with rising traffic.",
        region="ap-south-1",
        resources=(
            _make_resource(
                account_id="acct-growing-mixed",
                region="ap-south-1",
                service=SERVICE_EC2,
                resource_id="ec2-api-01",
                usage_type="t3.medium",
                base_daily_usage=24.0,
                daily_growth_rate=0.0,
                weekly_amplitude=0.0,
                noise_std_fraction=0.01,
                synthetic_unit_price_usd=0.0416,
                base_cpu_utilization=54.0,
            ),
            _make_resource(
                account_id="acct-growing-mixed",
                region="ap-south-1",
                service=SERVICE_S3,
                resource_id="s3-analytics-lake",
                usage_type="standard-storage",
                base_daily_usage=45.0,
                daily_growth_rate=0.006,
                weekly_amplitude=0.0,
                noise_std_fraction=0.015,
                synthetic_unit_price_usd=0.023,
            ),
            _make_resource(
                account_id="acct-growing-mixed",
                region="ap-south-1",
                service=SERVICE_LAMBDA,
                resource_id="lambda-etl-worker",
                usage_type="invocations",
                base_daily_usage=95_000.0,
                daily_growth_rate=0.0045,
                weekly_amplitude=0.25,
                noise_std_fraction=0.10,
                synthetic_unit_price_usd=0.0000002,
            ),
            _make_resource(
                account_id="acct-growing-mixed",
                region="ap-south-1",
                service=SERVICE_DATA_TRANSFER,
                resource_id="egress-cdn-origin",
                usage_type="internet-egress",
                base_daily_usage=14.0,
                daily_growth_rate=0.005,
                weekly_amplitude=0.22,
                noise_std_fraction=0.10,
                synthetic_unit_price_usd=0.09,
            ),
        ),
        entitlements={
            SERVICE_EC2: ServiceEntitlementProfile(
                SERVICE_EC2, FREE_TIER_NONE, False, None
            ),
            SERVICE_S3: ServiceEntitlementProfile(
                SERVICE_S3, FREE_TIER_12_MONTH, True, 5.0
            ),
            SERVICE_LAMBDA: ServiceEntitlementProfile(
                SERVICE_LAMBDA, FREE_TIER_ALWAYS_FREE, True, 1_000_000.0
            ),
            SERVICE_DATA_TRANSFER: ServiceEntitlementProfile(
                SERVICE_DATA_TRANSFER, FREE_TIER_ALWAYS_FREE, True, 100.0
            ),
        },
    )

    # 3. Mature production-like account past its 12-month free tier
    mature = AccountProfile(
        account_id="acct-mature-paid",
        description="Older account (>12 months) billed on standard usage without 12-month offers.",
        region="us-west-2",
        resources=(
            _make_resource(
                account_id="acct-mature-paid",
                region="us-west-2",
                service=SERVICE_EC2,
                resource_id="ec2-batch-01",
                usage_type="t3.medium",
                base_daily_usage=24.0,
                daily_growth_rate=0.0,
                weekly_amplitude=0.0,
                noise_std_fraction=0.01,
                synthetic_unit_price_usd=0.0416,
                base_cpu_utilization=48.0,
            ),
            _make_resource(
                account_id="acct-mature-paid",
                region="us-west-2",
                service=SERVICE_S3,
                resource_id="s3-backups-prod",
                usage_type="standard-storage",
                base_daily_usage=180.0,
                daily_growth_rate=0.002,
                weekly_amplitude=0.0,
                noise_std_fraction=0.01,
                synthetic_unit_price_usd=0.023,
            ),
            _make_resource(
                account_id="acct-mature-paid",
                region="us-west-2",
                service=SERVICE_LAMBDA,
                resource_id="lambda-notifier",
                usage_type="invocations",
                base_daily_usage=160_000.0,
                daily_growth_rate=0.001,
                weekly_amplitude=0.18,
                noise_std_fraction=0.07,
                synthetic_unit_price_usd=0.0000002,
            ),
            _make_resource(
                account_id="acct-mature-paid",
                region="us-west-2",
                service=SERVICE_DATA_TRANSFER,
                resource_id="egress-api-gw",
                usage_type="internet-egress",
                base_daily_usage=28.0,
                daily_growth_rate=0.0015,
                weekly_amplitude=0.16,
                noise_std_fraction=0.08,
                synthetic_unit_price_usd=0.09,
            ),
        ),
        entitlements={
            SERVICE_EC2: ServiceEntitlementProfile(
                SERVICE_EC2, FREE_TIER_NONE, False, None
            ),
            SERVICE_S3: ServiceEntitlementProfile(
                SERVICE_S3, FREE_TIER_NONE, False, None
            ),
            SERVICE_LAMBDA: ServiceEntitlementProfile(
                SERVICE_LAMBDA, FREE_TIER_ALWAYS_FREE, True, 1_000_000.0
            ),
            SERVICE_DATA_TRANSFER: ServiceEntitlementProfile(
                SERVICE_DATA_TRANSFER, FREE_TIER_ALWAYS_FREE, True, 100.0
            ),
        },
    )

    return (startup, growing, mature)