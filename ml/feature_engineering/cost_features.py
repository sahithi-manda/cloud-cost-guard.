"""Cost trend, cumulative MTD, and baseline-deviation features (Sprint 4)."""

from __future__ import annotations

import pandas as pd

from ml.feature_engineering.usage_features import _safe_pct_change, _safe_ratio


def add_resource_cost_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add MTD observed cost, growth %, and ratio vs. past 7-day baseline."""
    out = df.copy().sort_values(
        by=["account_id", "service", "resource_id", "date"],
        ignore_index=True,
    )

    out["mtd_cost_usd"] = (
        out.groupby(
            ["account_id", "billing_period", "service", "resource_id"], sort=False
        )["cost_usd"]
        .cumsum()
        .round(6)
    )
    if "cost_usd_lag_1" in out.columns:
        out["cost_growth_1d_pct"] = _safe_pct_change(out["cost_usd"], out["cost_usd_lag_1"])
    if "cost_usd_roll_mean_7" in out.columns:
        out["cost_vs_roll7_ratio"] = _safe_ratio(
            out["cost_usd"], out["cost_usd_roll_mean_7"]
        )

    return out


def add_account_daily_cost_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add MTD total spend, growth %, and ratio vs. past 7-day baseline per account."""
    out = df.copy().sort_values(by=["account_id", "date"], ignore_index=True)

    out["mtd_total_cost_usd"] = (
        out.groupby(["account_id", "billing_period"], sort=False)["total_cost_usd"]
        .cumsum()
        .round(6)
    )
    if "total_cost_usd_lag_1" in out.columns:
        out["total_cost_growth_1d_pct"] = _safe_pct_change(
            out["total_cost_usd"], out["total_cost_usd_lag_1"]
        )
    if "total_cost_roll_mean_7" in out.columns:
        out["total_cost_vs_roll7_ratio"] = _safe_ratio(
            out["total_cost_usd"], out["total_cost_roll_mean_7"]
        )

    return out