"""Inject labeled synthetic anomalies and delayed billing into AWS usage data.

All scenario labels (``is_anomaly``, ``anomaly_type``, ``scenario_name``) are
synthetic ground-truth annotations strictly for offline model evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config.constants import (
    SERVICE_DATA_TRANSFER,
    SERVICE_EC2,
    SERVICE_LAMBDA,
    SERVICE_S3,
)


def _select_date_window(
    unique_dates: list[str],
    start_idx: int,
    length: int,
) -> set[str]:
    """Return a bounded set of ISO date strings inside ``unique_dates``."""
    safe_start = max(0, min(start_idx, len(unique_dates) - 1))
    safe_end = min(len(unique_dates), safe_start + length)
    return set(unique_dates[safe_start:safe_end])


def inject_usage_anomalies(
    usage_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Inject labeled usage anomalies into a copy of the baseline DataFrame.

    Scenarios are placed using relative offsets so generation works cleanly
    across different dataset lengths (minimum ~45 days recommended for full
    scenario coverage).

    Args:
        usage_df: Baseline usage DataFrame from ``generate_baseline_usage``.
        rng: NumPy random generator for reproducibility.

    Returns:
        New DataFrame with usage anomaly scenarios applied and labeled.
    """
    df = usage_df.copy()
    unique_dates = sorted(df["date"].unique().tolist())
    num_days = len(unique_dates)
    if num_days < 45:
        return df

    # 1. Silent free-tier burn: 2nd EC2 VM left running (~16 days starting day 38)
    ec2_leak_dates = _select_date_window(unique_dates, start_idx=37, length=16)
    leak_mask = (
        (df["account_id"] == "acct-startup-free")
        & (df["service"] == SERVICE_EC2)
        & (df["date"].isin(ec2_leak_dates))
    )
    if leak_mask.any():
        df.loc[leak_mask, "usage_amount"] = 48.0
        df.loc[leak_mask, "avg_cpu_utilization"] = np.round(
            rng.uniform(22.0, 38.0, size=int(leak_mask.sum())), 2
        )
        df.loc[leak_mask, "is_anomaly"] = True
        df.loc[leak_mask, "anomaly_type"] = "usage_spike"
        df.loc[leak_mask, "scenario_name"] = "multi_vm_leak"

    # 2. Runaway Lambda loop: 6x invocation surge for 3 days
    lambda_start = int(num_days * 0.45)
    lambda_dates = _select_date_window(unique_dates, start_idx=lambda_start, length=3)
    lambda_mask = (
        (df["account_id"] == "acct-growing-mixed")
        & (df["service"] == SERVICE_LAMBDA)
        & (df["date"].isin(lambda_dates))
    )
    if lambda_mask.any():
        multipliers = rng.uniform(5.2, 6.8, size=int(lambda_mask.sum()))
        df.loc[lambda_mask, "usage_amount"] = np.round(
            df.loc[lambda_mask, "usage_amount"].to_numpy() * multipliers, 0
        )
        df.loc[lambda_mask, "is_anomaly"] = True
        df.loc[lambda_mask, "anomaly_type"] = "usage_spike"
        df.loc[lambda_mask, "scenario_name"] = "runaway_lambda"

    # 3. Unexpected outbound data transfer spike: 5x egress for 4 days
    egress_start = int(num_days * 0.62)
    egress_dates = _select_date_window(unique_dates, start_idx=egress_start, length=4)
    egress_mask = (
        (df["account_id"] == "acct-mature-paid")
        & (df["service"] == SERVICE_DATA_TRANSFER)
        & (df["date"].isin(egress_dates))
    )
    if egress_mask.any():
        multipliers = rng.uniform(4.5, 5.8, size=int(egress_mask.sum()))
        df.loc[egress_mask, "usage_amount"] = np.round(
            df.loc[egress_mask, "usage_amount"].to_numpy() * multipliers, 2
        )
        df.loc[egress_mask, "is_anomaly"] = True
        df.loc[egress_mask, "anomaly_type"] = "usage_spike"
        df.loc[egress_mask, "scenario_name"] = "egress_spike"

    # 4. Idle EC2 resource: full 24 hrs/day billed with very low CPU (2-5.5%)
    idle_start = int(num_days * 0.72)
    idle_dates = _select_date_window(unique_dates, start_idx=idle_start, length=14)
    idle_mask = (
        (df["account_id"] == "acct-mature-paid")
        & (df["service"] == SERVICE_EC2)
        & (df["date"].isin(idle_dates))
    )
    if idle_mask.any():
        df.loc[idle_mask, "usage_amount"] = 24.0
        df.loc[idle_mask, "avg_cpu_utilization"] = np.round(
            rng.uniform(2.0, 5.5, size=int(idle_mask.sum())), 2
        )
        df.loc[idle_mask, "is_anomaly"] = True
        df.loc[idle_mask, "anomaly_type"] = "idle_resource"
        df.loc[idle_mask, "scenario_name"] = "idle_ec2"

    # 5. Gradual S3 storage drift pushing startup account past 5 GB-Month
    drift_start = int(num_days * 0.55)
    drift_length = min(18, max(7, num_days - drift_start - 5))
    drift_dates = _select_date_window(
        unique_dates, start_idx=drift_start, length=drift_length
    )
    drift_mask = (
        (df["account_id"] == "acct-startup-free")
        & (df["service"] == SERVICE_S3)
        & (df["date"].isin(drift_dates))
    )
    if drift_mask.any():
        drift_indices = df.loc[drift_mask].sort_values("date").index
        ramp = np.linspace(1.3, 2.6, num=len(drift_indices))
        df.loc[drift_indices, "usage_amount"] = np.round(
            df.loc[drift_indices, "usage_amount"].to_numpy() * ramp, 2
        )
        df.loc[drift_indices, "is_anomaly"] = True
        df.loc[drift_indices, "anomaly_type"] = "gradual_drift"
        df.loc[drift_indices, "scenario_name"] = "s3_growth_drift"

    return df


def inject_cost_spikes(
    billing_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Inject an unexpected cost surge where usage stays normal (pricing/tier jump).

    Must be called AFTER ``cost_generator.calculate_daily_costs``.
    """
    df = billing_df.copy()
    unique_dates = sorted(df["date"].unique().tolist())
    num_days = len(unique_dates)
    if num_days < 45:
        return df

    spike_start = int(num_days * 0.84)
    spike_dates = _select_date_window(unique_dates, start_idx=spike_start, length=3)
    spike_mask = (
        (df["account_id"] == "acct-growing-mixed")
        & (df["service"] == SERVICE_DATA_TRANSFER)
        & (df["date"].isin(spike_dates))
        & (~df["is_anomaly"])
        & (df["cost_usd"].notna())
    )
    if spike_mask.any():
        multipliers = rng.uniform(3.2, 4.0, size=int(spike_mask.sum()))
        df.loc[spike_mask, "cost_usd"] = np.round(
            df.loc[spike_mask, "cost_usd"].to_numpy() * multipliers, 6
        )
        df.loc[spike_mask, "is_anomaly"] = True
        df.loc[spike_mask, "anomaly_type"] = "cost_spike"
        df.loc[spike_mask, "scenario_name"] = "unexpected_cost_surge"

    return df


def inject_delayed_billing(
    billing_df: pd.DataFrame,
    rng: np.random.Generator,
    trailing_delay_days: int = 2,
    random_delay_probability: float = 0.01,
) -> pd.DataFrame:
    """Simulate delayed/pending Cost Explorer billing records.

    Sets ``cost_usd = NaN`` and ``is_billing_delayed = True`` WITHOUT marking
    the row as an anomaly (missing billing data is a lag issue, not a spike).

    Args:
        billing_df: DataFrame with computed ``cost_usd``.
        rng: NumPy random generator for reproducibility.
        trailing_delay_days: Number of most recent dates marked as pending.
        random_delay_probability: Probability of an earlier record lagging.

    Returns:
        New DataFrame containing delayed billing flags and ``NaN`` costs.

    Raises:
        ValueError: If parameters are out of valid range.
    """
    if trailing_delay_days < 0:
        raise ValueError("trailing_delay_days cannot be negative.")
    if not (0.0 <= random_delay_probability <= 1.0):
        raise ValueError("random_delay_probability must be between 0.0 and 1.0.")

    df = billing_df.copy()
    unique_dates = sorted(df["date"].unique().tolist())

    trailing_mask = pd.Series(False, index=df.index)
    if trailing_delay_days > 0 and unique_dates:
        delayed_dates = set(unique_dates[-trailing_delay_days:])
        trailing_mask = df["date"].isin(delayed_dates)

    # Random historical billing lag (avoid colliding with labeled cost spikes)
    random_draws = rng.random(size=len(df))
    random_mask = (
        pd.Series(random_draws < random_delay_probability, index=df.index)
        & (~df["is_anomaly"])
    )

    delayed_mask = trailing_mask | random_mask
    df.loc[delayed_mask, "cost_usd"] = np.nan
    df.loc[delayed_mask, "is_billing_delayed"] = True
    return df