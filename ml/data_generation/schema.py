"""Dataset schema definitions for Cloud Cost Guard synthetic AWS data.

Separates data into two normalized tables aligned with a relational ETL backend:
1. ``usage_billing_daily``: Daily service/resource usage and billing records.
2. ``free_tier_entitlements``: Account- and period-specific free-tier quotas.

Synthetic ground-truth evaluation labels are explicitly isolated in
``SYNTHETIC_LABEL_COLUMNS`` so downstream ML models never leak them as features.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# Table 1: usage_billing_daily.csv
# ---------------------------------------------------------------------------
# Production columns expected from real AWS ETL (Cost Explorer / CloudWatch)
USAGE_BILLING_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "date",
    "billing_period",
    "account_id",
    "region",
    "service",
    "resource_id",
    "usage_type",
    "usage_amount",
    "usage_unit",
    "metric_type",
    "cost_usd",
    "currency",
    "is_billing_delayed",
    "avg_cpu_utilization",
)

# Synthetic-only labels used STRICTLY for offline evaluation (NEVER model input!)
SYNTHETIC_LABEL_COLUMNS: Final[tuple[str, ...]] = (
    "is_anomaly",
    "anomaly_type",
    "scenario_name",
)

USAGE_BILLING_ALL_COLUMNS: Final[tuple[str, ...]] = (
    USAGE_BILLING_FEATURE_COLUMNS + SYNTHETIC_LABEL_COLUMNS
)

# Canonical column dtypes (useful for validation and consistent CSV loading)
USAGE_BILLING_REQUIRED_NON_NULL: Final[tuple[str, ...]] = (
    "date",
    "billing_period",
    "account_id",
    "region",
    "service",
    "resource_id",
    "usage_type",
    "usage_amount",
    "usage_unit",
    "metric_type",
    "currency",
    "is_billing_delayed",
    "is_anomaly",
    "anomaly_type",
    "scenario_name",
)

# Columns allowed to be NaN/null by design:
# - cost_usd: NaN when `is_billing_delayed` is True (simulating Cost Explorer lag)
# - avg_cpu_utilization: populated for EC2 compute rows only
USAGE_BILLING_NULLABLE_COLUMNS: Final[tuple[str, ...]] = (
    "cost_usd",
    "avg_cpu_utilization",
)

# Valid synthetic anomaly / scenario labels
VALID_ANOMALY_TYPES: Final[tuple[str, ...]] = (
    "none",
    "usage_spike",
    "cost_spike",
    "idle_resource",
    "gradual_drift",
)

# ---------------------------------------------------------------------------
# Table 2: free_tier_entitlements.csv
# ---------------------------------------------------------------------------
ENTITLEMENTS_COLUMNS: Final[tuple[str, ...]] = (
    "account_id",
    "billing_period",
    "service",
    "usage_unit",
    "free_tier_type",
    "free_tier_applicable",
    "monthly_free_limit",
    "period_start",
    "period_end",
)

ENTITLEMENTS_REQUIRED_NON_NULL: Final[tuple[str, ...]] = (
    "account_id",
    "billing_period",
    "service",
    "usage_unit",
    "free_tier_type",
    "free_tier_applicable",
    "period_start",
    "period_end",
)

# Natural primary keys used for duplicate detection
USAGE_BILLING_PRIMARY_KEY: Final[tuple[str, ...]] = (
    "date",
    "account_id",
    "service",
    "resource_id",
)
ENTITLEMENTS_PRIMARY_KEY: Final[tuple[str, ...]] = (
    "account_id",
    "billing_period",
    "service",
)

# Default output filenames inside ml/data/synthetic/
USAGE_BILLING_FILENAME: Final[str] = "usage_billing_daily.csv"
ENTITLEMENTS_FILENAME: Final[str] = "free_tier_entitlements.csv"
METADATA_FILENAME: Final[str] = "dataset_metadata.json"