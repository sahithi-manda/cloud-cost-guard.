"""Unit-aware usage, cumulative MTD, and free-tier quota features (Sprint 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config.constants import METRIC_TYPE_ADDITIVE, METRIC_TYPE_GAUGE


def _safe_pct_change(current: pd.Series, baseline: pd.Series) -> pd.Series:
    """Compute ``(current - baseline) / baseline * 100`` with zero/null safety."""
    valid = current.notna() & baseline.notna() & (baseline > 0)
    result = pd.Series(np.nan, index=current.index, dtype=float)
    result.loc[valid] = (current.loc[valid] - baseline.loc[valid]) / baseline.loc[valid] * 100.0
    return result.round(4)


def _safe_ratio(current: pd.Series, baseline: pd.Series) -> pd.Series:
    """Compute ``current / baseline`` with zero/null safety."""
    valid = current.notna() & baseline.notna() & (baseline > 0)
    result = pd.Series(np.nan, index=current.index, dtype=float)
    result.loc[valid] = current.loc[valid] / baseline.loc[valid]
    return result.round(4)


def add_usage_and_quota_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add MTD usage, free-tier utilization, remaining quota, and growth features.

    Note: ``usage_growth_1d_pct``, ``usage_growth_7d_pct``, and
    ``usage_vs_roll7_ratio`` compare observed day-``t`` usage against past
    baselines. Use them for anomaly detection (Sprint 7) or lag them before
    using in next-day forecasting models (Sprint 5/6).
    """
    out = df.copy().sort_values(
        by=["account_id", "service", "resource_id", "date"],
        ignore_index=True,
    )

    if "days_in_billing_period" not in out.columns:
        out["days_in_billing_period"] = pd.to_datetime(out["date"]).dt.days_in_month

    # Compute raw cumulative sum inside each (account, billing_period, service)
    cum_usage = out.groupby(
        ["account_id", "billing_period", "service"], sort=False
    )["usage_amount"].cumsum()

    # Metric-type aware MTD consumption:
    # - additive: sum of usage so far in billing period
    # - gauge (S3): running GB-Month accrued so far = sum(daily GB) / days_in_month
    mtd_metric = pd.Series(np.nan, index=out.index, dtype=float)
    additive_mask = out["metric_type"] == METRIC_TYPE_ADDITIVE
    gauge_mask = out["metric_type"] == METRIC_TYPE_GAUGE
    mtd_metric.loc[additive_mask] = cum_usage.loc[additive_mask]
    mtd_metric.loc[gauge_mask] = (
        cum_usage.loc[gauge_mask] / out.loc[gauge_mask, "days_in_billing_period"]
    )
    out["mtd_usage_metric"] = mtd_metric.round(4)

    # Free-tier quota metrics (strictly NaN when account has no applicable limit)
    applicable = out["free_tier_applicable"].astype(bool) & out["monthly_free_limit"].notna() & (
        out["monthly_free_limit"] > 0
    )
    util_pct = pd.Series(np.nan, index=out.index, dtype=float)
    remaining = pd.Series(np.nan, index=out.index, dtype=float)
    util_pct.loc[applicable] = (
        out.loc[applicable, "mtd_usage_metric"] / out.loc[applicable, "monthly_free_limit"] * 100.0
    ).clip(lower=0.0)
    remaining.loc[applicable] = (
        out.loc[applicable, "monthly_free_limit"] - out.loc[applicable, "mtd_usage_metric"]
    ).clip(lower=0.0)

    out["free_tier_utilization_pct"] = util_pct.round(4)
    out["remaining_free_quota"] = remaining.round(4)

    # Growth rates & baseline deviation ratios (requires lag/rolling cols if present)
    if "usage_amount_lag_1" in out.columns:
        out["usage_growth_1d_pct"] = _safe_pct_change(
            out["usage_amount"], out["usage_amount_lag_1"]
        )
    if "usage_amount_lag_7" in out.columns:
        out["usage_growth_7d_pct"] = _safe_pct_change(
            out["usage_amount"], out["usage_amount_lag_7"]
        )
    if "usage_amount_roll_mean_7" in out.columns:
        out["usage_vs_roll7_ratio"] = _safe_ratio(
            out["usage_amount"], out["usage_amount_roll_mean_7"]
        )

    return out