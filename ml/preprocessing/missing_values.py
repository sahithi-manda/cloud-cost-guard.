"""Domain-aware missing-value handling with zero future data leakage (Sprint 3).

Key FinOps rules enforced here:
- Delayed/missing ``cost_usd`` is NEVER replaced with ``0.0``.
- ``cost_is_finalized`` marks rows safe for supervised cost-model training.
- Non-EC2 ``avg_cpu_utilization`` stays ``NaN`` (structural missingness).
- Any optional imputation uses strictly past observations (``ffill`` sorted by
  date within each resource group) so future values never leak backward.
"""

from __future__ import annotations

import pandas as pd

from ml.config.constants import SERVICE_EC2


def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Annotate missingness flags and safely handle structural/lag nulls.

    Returns:
        Tuple of ``(processed_df, missing_value_stats)``.
    """
    out = df.copy().sort_values(
        by=["account_id", "service", "resource_id", "date"],
        ignore_index=True,
    )

    delayed_cost_rows = int((out["is_billing_delayed"] | out["cost_usd"].isna()).sum())
    ec2_mask = out["service"] == SERVICE_EC2
    ec2_cpu_missing_before = int(out.loc[ec2_mask, "avg_cpu_utilization"].isna().sum())

    # 1. Explicit data-quality flags
    out["cost_is_finalized"] = (~out["is_billing_delayed"]) & out["cost_usd"].notna()
    out["is_cpu_applicable"] = ec2_mask

    # 2. Past-only forward fill ONLY for missing EC2 CPU (never touches non-EC2!)
    if ec2_cpu_missing_before > 0:
        filled_cpu = (
            out.loc[ec2_mask]
            .groupby(["account_id", "resource_id"], sort=False)["avg_cpu_utilization"]
            .ffill()
        )
        out.loc[ec2_mask, "avg_cpu_utilization"] = filled_cpu

    ec2_cpu_missing_after = int(out.loc[ec2_mask, "avg_cpu_utilization"].isna().sum())

    # Compute stats BEFORE the final re-sort so `ec2_mask` stays aligned!
    stats = {
        "delayed_or_missing_cost_rows": delayed_cost_rows,
        "finalized_cost_rows": int(out["cost_is_finalized"].sum()),
        "ec2_cpu_missing_before": ec2_cpu_missing_before,
        "ec2_cpu_filled_past_only": ec2_cpu_missing_before - ec2_cpu_missing_after,
        "ec2_cpu_missing_after": ec2_cpu_missing_after,
        "non_ec2_cpu_kept_null": int(out.loc[~ec2_mask, "avg_cpu_utilization"].isna().sum()),
    }

    out = out.sort_values(
        by=["date", "account_id", "service", "resource_id"],
        ignore_index=True,
    )
    return out, stats