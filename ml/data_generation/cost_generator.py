"""Compute daily synthetic AWS costs from usage, unit prices, and entitlements.

Handles both metric aggregation types correctly:
- ``additive`` (EC2, Lambda, DataTransfer): cumulative monthly quota tracking so
  the exact boundary day where usage crosses free tier is split accurately.
- ``gauge`` (S3): prorated daily charge = max(0, GB - free_limit) / days_in_month * price.

All prices come from ``service_profiles.py`` and are illustrative synthetic values.
"""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from ml.config.constants import METRIC_TYPE_ADDITIVE, METRIC_TYPE_GAUGE
from ml.data_generation.service_profiles import AccountProfile


def _build_price_lookup(accounts: tuple[AccountProfile, ...]) -> dict[tuple[str, str], float]:
    """Map ``(account_id, resource_id)`` to synthetic USD unit price."""
    lookup: dict[tuple[str, str], float] = {}
    for account in accounts:
        for resource in account.resources:
            lookup[(account.account_id, resource.resource_id)] = (
                resource.synthetic_unit_price_usd
            )
    return lookup


def _days_in_billing_period(billing_period: str) -> int:
    """Return total calendar days for a ``YYYY-MM`` billing period string."""
    year_str, month_str = billing_period.split("-")
    return calendar.monthrange(int(year_str), int(month_str))[1]


def calculate_daily_costs(
    usage_df: pd.DataFrame,
    entitlements_df: pd.DataFrame,
    accounts: tuple[AccountProfile, ...],
) -> pd.DataFrame:
    """Populate ``cost_usd`` for every row using account-specific entitlements.

    Args:
        usage_df: Daily usage DataFrame (baseline or post-anomaly injection).
        entitlements_df: Monthly account/service free-tier rules table.
        accounts: Account profiles holding illustrative synthetic unit prices.

    Returns:
        New DataFrame with ``cost_usd`` filled (rounded to 6 decimal places so
        small Lambda charges are preserved).

    Raises:
        ValueError: If pricing or entitlement rules are missing, or if an
            unknown ``metric_type`` is encountered.
    """
    df = usage_df.copy().sort_values(
        by=["account_id", "billing_period", "service", "date", "resource_id"],
        ignore_index=True,
    )

    price_lookup = _build_price_lookup(accounts)

    ent_lookup: dict[tuple[str, str, str], tuple[bool, float | None]] = {}
    for row in entitlements_df.itertuples(index=False):
        limit_val = None if pd.isna(row.monthly_free_limit) else float(row.monthly_free_limit)
        ent_lookup[(row.account_id, row.billing_period, row.service)] = (
            bool(row.free_tier_applicable),
            limit_val,
        )

    costs = np.zeros(len(df), dtype=float)

    for (account_id, billing_period, service), group_idx in df.groupby(
        ["account_id", "billing_period", "service"], sort=False
    ).groups.items():
        ent_key = (str(account_id), str(billing_period), str(service))
        if ent_key not in ent_lookup:
            raise ValueError(f"Missing free-tier entitlement rule for {ent_key}.")

        applicable, monthly_limit = ent_lookup[ent_key]
        effective_quota = (
            float(monthly_limit)
            if applicable and monthly_limit is not None
            else 0.0
        )

        ordered_idx = list(group_idx)
        metric_type = str(df.loc[ordered_idx[0], "metric_type"])
        days_in_month = _days_in_billing_period(str(billing_period))

        if metric_type == METRIC_TYPE_ADDITIVE:
            cumulative_usage = 0.0
            prev_billable = 0.0
            for idx in ordered_idx:
                usage_today = float(df.loc[idx, "usage_amount"])
                resource_id = str(df.loc[idx, "resource_id"])
                price_key = (str(account_id), resource_id)
                if price_key not in price_lookup:
                    raise ValueError(f"Missing synthetic unit price for {price_key}.")

                cumulative_usage += usage_today
                new_billable = max(0.0, cumulative_usage - effective_quota)
                billable_today = new_billable - prev_billable
                costs[idx] = billable_today * price_lookup[price_key]
                prev_billable = new_billable

        elif metric_type == METRIC_TYPE_GAUGE:
            for idx in ordered_idx:
                stored_gb = float(df.loc[idx, "usage_amount"])
                resource_id = str(df.loc[idx, "resource_id"])
                price_key = (str(account_id), resource_id)
                if price_key not in price_lookup:
                    raise ValueError(f"Missing synthetic unit price for {price_key}.")

                excess_gb = max(0.0, stored_gb - effective_quota)
                costs[idx] = (excess_gb / days_in_month) * price_lookup[price_key]

        else:
            raise ValueError(
                f"Unsupported metric_type '{metric_type}' for {ent_key}."
            )

    df["cost_usd"] = np.round(costs, 6)
    df = df.sort_values(
        by=["date", "account_id", "service", "resource_id"],
        ignore_index=True,
    )
    return df