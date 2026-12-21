"""Relational joins and unit-safe aggregations for Cloud Cost Guard (Sprint 3)."""

from __future__ import annotations

import pandas as pd


def merge_entitlements(
    usage_df: pd.DataFrame,
    entitlements_df: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join monthly account-specific free-tier entitlements onto usage rows.

    Uses ``validate="many_to_one"`` so duplicate entitlement keys fail fast
    instead of silently multiplying usage/cost rows.
    """
    ent_cols = [
        "account_id",
        "billing_period",
        "service",
        "free_tier_type",
        "free_tier_applicable",
        "monthly_free_limit",
        "period_start",
        "period_end",
    ]
    merged = usage_df.merge(
        entitlements_df[ent_cols],
        on=["account_id", "billing_period", "service"],
        how="left",
        validate="many_to_one",
    )
    if merged["free_tier_applicable"].isna().any():
        missing_count = int(merged["free_tier_applicable"].isna().sum())
        raise ValueError(
            f"Entitlement join left {missing_count} unmatched usage rows."
        )
    return merged


def aggregate_daily_account_cost(usage_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily total spend in USD per account (never combines usage units).

    Uses ``min_count=1`` when summing ``cost_usd`` so days where every row is
    delayed remain ``NaN`` rather than becoming fake ``$0.00`` spend.
    """
    agg_spec: dict[str, tuple[str, str | object]] = {
        "total_cost_usd": ("cost_usd", lambda s: s.sum(min_count=1)),
        "row_count": ("cost_usd", "size"),
        "finalized_row_count": ("cost_is_finalized", "sum"),
        "delayed_row_count": ("is_billing_delayed", "sum"),
    }
    if "is_anomaly" in usage_df.columns:
        agg_spec["any_anomaly"] = ("is_anomaly", "any")

    daily = (
        usage_df.groupby(["date", "billing_period", "account_id", "currency"], as_index=False)
        .agg(**agg_spec)
        .sort_values(["account_id", "date"], ignore_index=True)
    )
    daily["is_fully_finalized"] = daily["delayed_row_count"] == 0
    return daily


def aggregate_daily_service_usage(usage_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily usage strictly within ``(account, service, usage_unit, metric_type)``."""
    agg_spec: dict[str, tuple[str, str | object]] = {
        "usage_amount": ("usage_amount", "sum"),
        "cost_usd": ("cost_usd", lambda s: s.sum(min_count=1)),
        "resource_count": ("resource_id", "nunique"),
        "delayed_row_count": ("is_billing_delayed", "sum"),
    }
    if "is_anomaly" in usage_df.columns:
        agg_spec["any_anomaly"] = ("is_anomaly", "any")

    return (
        usage_df.groupby(
            ["date", "billing_period", "account_id", "service", "usage_unit", "metric_type"],
            as_index=False,
        )
        .agg(**agg_spec)
        .sort_values(["account_id", "service", "date"], ignore_index=True)
    )