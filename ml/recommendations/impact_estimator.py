"""Conservative financial impact estimators for recommendations (Sprint 9)."""

from __future__ import annotations

import pandas as pd


def estimate_idle_ec2_monthly_savings(idle_rows: pd.DataFrame) -> float | None:
    """Estimate conservative monthly spend tied to an idle EC2 resource.

    Uses observed finalized daily cost on idle days extrapolated to 30 days.
    Returns ``None`` if no finalized cost observations exist.
    """
    costs = idle_rows["cost_usd"].dropna()
    if costs.empty:
        return None
    avg_daily_cost = float(costs.mean())
    if avg_daily_cost <= 0:
        return None
    # Conservative 70% recoverable factor (assumes right-sizing or scheduled stops)
    return round(avg_daily_cost * 30.0 * 0.70, 2)


def estimate_spike_excess_cost(
    service_df: pd.DataFrame,
    flagged_mask: pd.Series,
) -> float | None:
    """Estimate excess cost observed on flagged anomaly days vs. normal median."""
    normal_costs = service_df.loc[~flagged_mask, "cost_usd"].dropna()
    flagged_costs = service_df.loc[flagged_mask, "cost_usd"].dropna()
    if normal_costs.empty or flagged_costs.empty:
        return None

    baseline_daily = float(normal_costs.median())
    excess = (flagged_costs - baseline_daily).clip(lower=0.0).sum()
    return round(float(excess), 2) if excess > 0 else None


def estimate_growth_monthly_exposure(
    cost_forecast_30d_df: pd.DataFrame,
    account_id: str,
    recent_daily_avg_cost: float | None,
) -> float | None:
    """Estimate projected 30-day overrun above recent baseline pace (if positive)."""
    if recent_daily_avg_cost is None:
        return None
    acct_fc = cost_forecast_30d_df[cost_forecast_30d_df["account_id"] == account_id]
    if acct_fc.empty:
        return None
    proj_30d = float(acct_fc["forecast_cost_usd"].sum())
    baseline_30d = recent_daily_avg_cost * 30.0
    delta = proj_30d - baseline_30d
    return round(delta, 2) if delta > 0.5 else None