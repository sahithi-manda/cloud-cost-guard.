"""Canonical domain constants shared across the Cloud Cost Guard AI/ML division.

All future modules (synthetic data generation, preprocessing, feature engineering,
forecasting, anomaly detection, risk scoring, recommendations, and API schemas)
must import names and units from here to prevent typos and incompatible unit bugs.
"""

from __future__ import annotations

from typing import Final

# Runtime configuration values
VALID_ENVIRONMENTS: Final[tuple[str, ...]] = ("development", "testing", "production")
VALID_LOG_LEVELS: Final[tuple[str, ...]] = (
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
)

# Metric aggregation behavior
# - additive: sum values within a billing period (e.g., EC2 hours, Lambda requests, egress GB)
# - gauge:    level/snapshot metric averaged across the period (e.g., S3 GB-Month)
METRIC_TYPE_ADDITIVE: Final[str] = "additive"
METRIC_TYPE_GAUGE: Final[str] = "gauge"
VALID_METRIC_TYPES: Final[tuple[str, ...]] = (
    METRIC_TYPE_ADDITIVE,
    METRIC_TYPE_GAUGE,
)

# Canonical AWS service definitions (Sprint 1 scope)
SERVICE_EC2: Final[str] = "EC2"
SERVICE_S3: Final[str] = "S3"
SERVICE_LAMBDA: Final[str] = "Lambda"
SERVICE_DATA_TRANSFER: Final[str] = "DataTransfer"

SERVICE_METADATA: Final[dict[str, dict[str, str]]] = {
    SERVICE_EC2: {
        "usage_unit": "instance-hours",
        "metric_type": METRIC_TYPE_ADDITIVE,
        "description": "Compute instance runtime hours (virtual machines).",
    },
    SERVICE_S3: {
        "usage_unit": "GB",
        "metric_type": METRIC_TYPE_GAUGE,
        "description": "Daily stored object volume snapshot (billed as GB-Month).",
    },
    SERVICE_LAMBDA: {
        "usage_unit": "requests",
        "metric_type": METRIC_TYPE_ADDITIVE,
        "description": "Serverless function invocation count.",
    },
    SERVICE_DATA_TRANSFER: {
        "usage_unit": "GB",
        "metric_type": METRIC_TYPE_ADDITIVE,
        "description": "Outbound data transfer (internet egress) in gigabytes.",
    },
}

SUPPORTED_SERVICES: Final[tuple[str, ...]] = tuple(SERVICE_METADATA.keys())

# Free-tier entitlement categories (account-specific — never assumed identical)
FREE_TIER_ALWAYS_FREE: Final[str] = "always_free"
FREE_TIER_12_MONTH: Final[str] = "12_month_free"
FREE_TIER_TRIAL: Final[str] = "trial"
FREE_TIER_NONE: Final[str] = "none"
VALID_FREE_TIER_TYPES: Final[tuple[str, ...]] = (
    FREE_TIER_ALWAYS_FREE,
    FREE_TIER_12_MONTH,
    FREE_TIER_TRIAL,
    FREE_TIER_NONE,
)

# Risk severity levels ordered from lowest to highest urgency
SEVERITY_LEVELS: Final[tuple[str, ...]] = ("Low", "Medium", "High", "Critical")

# Explicit disclaimer attached to synthetic dataset metadata/docs
SYNTHETIC_DATA_DISCLAIMER: Final[str] = (
    "Synthetic data generated using illustrative pricing and entitlement assumptions "
    "for development and testing only. It does not represent live AWS pricing or "
    "actual production AWS account behavior."
)