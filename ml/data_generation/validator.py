"""Validation checks for synthetic AWS usage/billing and entitlement datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ml.config.constants import (
    SERVICE_EC2,
    SERVICE_METADATA,
    SUPPORTED_SERVICES,
    VALID_FREE_TIER_TYPES,
)
from ml.data_generation.schema import (
    ENTITLEMENTS_COLUMNS,
    ENTITLEMENTS_PRIMARY_KEY,
    ENTITLEMENTS_REQUIRED_NON_NULL,
    USAGE_BILLING_ALL_COLUMNS,
    USAGE_BILLING_PRIMARY_KEY,
    USAGE_BILLING_REQUIRED_NON_NULL,
    VALID_ANOMALY_TYPES,
)


@dataclass
class ValidationReport:
    """Structured result of running all synthetic dataset validations."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def validate_usage_billing(df: pd.DataFrame) -> list[str]:
    """Validate schema, unit integrity, labels, and billing delay rules."""
    errors: list[str] = []

    expected_cols = list(USAGE_BILLING_ALL_COLUMNS)
    if list(df.columns) != expected_cols:
        errors.append(
            f"usage_billing columns mismatch. Expected {expected_cols}, "
            f"got {list(df.columns)}."
        )
        return errors

    if df.empty:
        errors.append("usage_billing DataFrame is empty.")
        return errors

    for col in USAGE_BILLING_REQUIRED_NON_NULL:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            errors.append(f"Column '{col}' has {null_count} unexpected null values.")

    dup_count = int(df.duplicated(subset=list(USAGE_BILLING_PRIMARY_KEY)).sum())
    if dup_count > 0:
        errors.append(
            f"Found {dup_count} duplicate rows on primary key {USAGE_BILLING_PRIMARY_KEY}."
        )

    bad_services = sorted(set(df["service"].unique()) - set(SUPPORTED_SERVICES))
    if bad_services:
        errors.append(f"Unsupported services found: {bad_services}.")

    # Ensure every service matches its canonical usage_unit and metric_type
    for service, meta in SERVICE_METADATA.items():
        svc_rows = df[df["service"] == service]
        if svc_rows.empty:
            continue
        if not (svc_rows["usage_unit"] == meta["usage_unit"]).all():
            errors.append(
                f"Service '{service}' contains invalid usage_unit values "
                f"(expected '{meta['usage_unit']}')."
            )
        if not (svc_rows["metric_type"] == meta["metric_type"]).all():
            errors.append(
                f"Service '{service}' contains invalid metric_type values "
                f"(expected '{meta['metric_type']}')."
            )

    if (df["usage_amount"] < 0).any():
        errors.append("usage_amount contains negative values.")

    non_null_costs = df["cost_usd"].dropna()
    if (non_null_costs < 0).any():
        errors.append("cost_usd contains negative values.")

    # Delayed billing consistency: delayed <=> cost_usd is NaN
    delayed_with_cost = int((df["is_billing_delayed"] & df["cost_usd"].notna()).sum())
    if delayed_with_cost > 0:
        errors.append(
            f"{delayed_with_cost} rows have is_billing_delayed=True but non-null cost_usd."
        )
    missing_cost_not_delayed = int(
        ((~df["is_billing_delayed"]) & df["cost_usd"].isna()).sum()
    )
    if missing_cost_not_delayed > 0:
        errors.append(
            f"{missing_cost_not_delayed} rows have is_billing_delayed=False but null cost_usd."
        )

    # CPU utilization rules: EC2 in [0, 100], non-EC2 strictly NaN
    cpu_non_null = df["avg_cpu_utilization"].dropna()
    if ((cpu_non_null < 0.0) | (cpu_non_null > 100.0)).any():
        errors.append("avg_cpu_utilization contains values outside [0, 100].")
    non_ec2_cpu = int(
        ((df["service"] != SERVICE_EC2) & df["avg_cpu_utilization"].notna()).sum()
    )
    if non_ec2_cpu > 0:
        errors.append(
            f"{non_ec2_cpu} non-EC2 rows unexpectedly contain avg_cpu_utilization."
        )

    # Anomaly label consistency
    bad_types = sorted(set(df["anomaly_type"].unique()) - set(VALID_ANOMALY_TYPES))
    if bad_types:
        errors.append(f"Invalid anomaly_type values found: {bad_types}.")

    false_with_type = int(((~df["is_anomaly"]) & (df["anomaly_type"] != "none")).sum())
    true_with_none = int((df["is_anomaly"] & (df["anomaly_type"] == "none")).sum())
    if false_with_type > 0 or true_with_none > 0:
        errors.append(
            "Inconsistent anomaly labels "
            f"(is_anomaly=False with type!='none': {false_with_type}, "
            f"is_anomaly=True with type=='none': {true_with_none})."
        )

    return errors


def validate_entitlements(df: pd.DataFrame) -> list[str]:
    """Validate schema, keys, units, and quota rules for entitlements table."""
    errors: list[str] = []

    expected_cols = list(ENTITLEMENTS_COLUMNS)
    if list(df.columns) != expected_cols:
        errors.append(
            f"entitlements columns mismatch. Expected {expected_cols}, "
            f"got {list(df.columns)}."
        )
        return errors

    if df.empty:
        errors.append("entitlements DataFrame is empty.")
        return errors

    for col in ENTITLEMENTS_REQUIRED_NON_NULL:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            errors.append(f"Entitlements column '{col}' has {null_count} nulls.")

    dup_count = int(df.duplicated(subset=list(ENTITLEMENTS_PRIMARY_KEY)).sum())
    if dup_count > 0:
        errors.append(
            f"Found {dup_count} duplicate rows on key {ENTITLEMENTS_PRIMARY_KEY}."
        )

    bad_services = sorted(set(df["service"].unique()) - set(SUPPORTED_SERVICES))
    if bad_services:
        errors.append(f"Unsupported services in entitlements: {bad_services}.")

    bad_types = sorted(set(df["free_tier_type"].unique()) - set(VALID_FREE_TIER_TYPES))
    if bad_types:
        errors.append(f"Invalid free_tier_type values: {bad_types}.")

    for service, meta in SERVICE_METADATA.items():
        svc_rows = df[df["service"] == service]
        if svc_rows.empty:
            continue
        if not (svc_rows["usage_unit"] == meta["usage_unit"]).all():
            errors.append(
                f"Entitlements for '{service}' have invalid usage_unit "
                f"(expected '{meta['usage_unit']}')."
            )

    app_missing_limit = int(
        (df["free_tier_applicable"] & df["monthly_free_limit"].isna()).sum()
    )
    app_non_pos_limit = int(
        (df["free_tier_applicable"] & (df["monthly_free_limit"] <= 0)).sum()
    )
    non_app_with_limit = int(
        ((~df["free_tier_applicable"]) & df["monthly_free_limit"].notna()).sum()
    )
    if app_missing_limit > 0 or app_non_pos_limit > 0 or non_app_with_limit > 0:
        errors.append(
            "Invalid monthly_free_limit configuration "
            f"(applicable missing: {app_missing_limit}, "
            f"applicable <=0: {app_non_pos_limit}, "
            f"not applicable with limit: {non_app_with_limit})."
        )

    if (df["period_start"] > df["period_end"]).any():
        errors.append("Entitlements contain period_start > period_end.")

    return errors


def validate_referential_integrity(
    usage_df: pd.DataFrame,
    entitlements_df: pd.DataFrame,
) -> list[str]:
    """Ensure every usage row has a matching account/period/service entitlement."""
    usage_keys = set(
        zip(
            usage_df["account_id"].astype(str),
            usage_df["billing_period"].astype(str),
            usage_df["service"].astype(str),
        )
    )
    ent_keys = set(
        zip(
            entitlements_df["account_id"].astype(str),
            entitlements_df["billing_period"].astype(str),
            entitlements_df["service"].astype(str),
        )
    )
    missing_keys = sorted(usage_keys - ent_keys)
    if missing_keys:
        sample = missing_keys[:5]
        return [
            f"Missing entitlement records for {len(missing_keys)} keys. Sample: {sample}"
        ]
    return []


def validate_datasets(
    usage_df: pd.DataFrame,
    entitlements_df: pd.DataFrame,
) -> ValidationReport:
    """Run all validation checks and compile a summary report."""
    errors = validate_usage_billing(usage_df)
    errors.extend(validate_entitlements(entitlements_df))

    if not errors:
        errors.extend(validate_referential_integrity(usage_df, entitlements_df))

    summary: dict[str, Any] = {}
    if not usage_df.empty and {"date", "account_id", "service", "is_anomaly", "is_billing_delayed", "cost_usd", "scenario_name"}.issubset(usage_df.columns):
        scenario_counts = {
            str(k): int(v)
            for k, v in usage_df[usage_df["is_anomaly"]]["scenario_name"]
            .value_counts()
            .to_dict()
            .items()
        }
        summary = {
            "usage_rows": int(len(usage_df)),
            "entitlement_rows": int(len(entitlements_df)),
            "accounts": int(usage_df["account_id"].nunique()),
            "services": int(usage_df["service"].nunique()),
            "date_start": str(usage_df["date"].min()),
            "date_end": str(usage_df["date"].max()),
            "anomaly_rows": int(usage_df["is_anomaly"].sum()),
            "delayed_billing_rows": int(usage_df["is_billing_delayed"].sum()),
            "total_observed_synthetic_cost_usd": round(
                float(usage_df["cost_usd"].sum()), 4
            ),
            "scenario_counts": scenario_counts,
        }

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        summary=summary,
    )