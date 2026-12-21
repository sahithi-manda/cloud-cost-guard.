from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from cloud_cost_guard.data.schema import AWSRegion, AWSService, Environment

DEFAULT_SEED = 42
DEFAULT_ACCOUNT_ID = "123456789012"
EGRESS_PRICE_PER_GB_USD = 0.09
HOURS_PER_MONTH = 730.0


@dataclass(frozen=True)
class ResourceProfile:
    """Configuration describing a single simulated AWS resource."""

    resource_id: str
    service: AWSService
    region: AWSRegion
    environment: Environment
    usage_unit: str
    unit_price_usd: float
    base_usage: float
    capacity_elasticity: float
    diurnal_amplitude: float
    weekend_factor: float
    monthly_growth_rate: float
    base_cpu_pct: Optional[float]
    base_network_gb: float


DEFAULT_RESOURCE_PROFILES: tuple[ResourceProfile, ...] = (
    ResourceProfile(
        resource_id="i-0prod-api-01",
        service=AWSService.EC2,
        region=AWSRegion.US_EAST_1,
        environment=Environment.PROD,
        usage_unit="vCPU-hours",
        unit_price_usd=0.048,
        base_usage=8.0,
        capacity_elasticity=1.0,
        diurnal_amplitude=0.35,
        weekend_factor=0.80,
        monthly_growth_rate=0.08,
        base_cpu_pct=52.0,
        base_network_gb=2.4,
    ),
    ResourceProfile(
        resource_id="i-0dev-sandbox-02",
        service=AWSService.EC2,
        region=AWSRegion.US_WEST_2,
        environment=Environment.DEV,
        usage_unit="vCPU-hours",
        unit_price_usd=0.048,
        base_usage=4.0,
        capacity_elasticity=1.0,
        diurnal_amplitude=0.50,
        weekend_factor=0.30,
        monthly_growth_rate=0.0,
        base_cpu_pct=28.0,
        base_network_gb=0.6,
    ),
    ResourceProfile(
        resource_id="rds-prod-orders-01",
        service=AWSService.RDS,
        region=AWSRegion.US_EAST_1,
        environment=Environment.PROD,
        usage_unit="DB-hours",
        unit_price_usd=0.26,
        base_usage=1.0,
        capacity_elasticity=0.0,
        diurnal_amplitude=0.25,
        weekend_factor=0.85,
        monthly_growth_rate=0.02,
        base_cpu_pct=45.0,
        base_network_gb=1.1,
    ),
    ResourceProfile(
        resource_id="bucket-datalake-prod",
        service=AWSService.S3,
        region=AWSRegion.US_EAST_1,
        environment=Environment.PROD,
        usage_unit="GB-month",
        unit_price_usd=0.023,
        base_usage=15_000.0 / HOURS_PER_MONTH,
        capacity_elasticity=0.0,
        diurnal_amplitude=0.25,
        weekend_factor=0.75,
        monthly_growth_rate=0.12,
        base_cpu_pct=None,
        base_network_gb=3.5,
    ),
    ResourceProfile(
        resource_id="fn-billing-webhook",
        service=AWSService.LAMBDA,
        region=AWSRegion.EU_WEST_1,
        environment=Environment.PROD,
        usage_unit="1M-requests",
        unit_price_usd=0.25,
        base_usage=1.2,
        capacity_elasticity=1.0,
        diurnal_amplitude=0.45,
        weekend_factor=0.70,
        monthly_growth_rate=0.10,
        base_cpu_pct=None,
        base_network_gb=0.4,
    ),
    ResourceProfile(
        resource_id="eks-staging-workers",
        service=AWSService.EKS,
        region=AWSRegion.AP_SOUTH_1,
        environment=Environment.STAGING,
        usage_unit="node-hours",
        unit_price_usd=0.192,
        base_usage=3.0,
        capacity_elasticity=1.0,
        diurnal_amplitude=0.30,
        weekend_factor=0.45,
        monthly_growth_rate=0.03,
        base_cpu_pct=38.0,
        base_network_gb=1.5,
    ),
)