"""Generate reproducible baseline daily AWS usage records with trend and seasonality."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.config.constants import SERVICE_EC2, SERVICE_LAMBDA
from ml.data_generation.schema import USAGE_BILLING_ALL_COLUMNS
from ml.data_generation.service_profiles import AccountProfile, ResourceProfile

# Relative weekday multipliers (0=Mon .. 6=Sun): higher on business days, lower on weekends
_WEEKDAY_SIGNAL: dict[int, float] = {
    0: 0.5,   # Monday
    1: 1.0,   # Tuesday
    2: 1.0,   # Wednesday
    3: 0.9,   # Thursday
    4: 0.6,   # Friday
    5: -0.9,  # Saturday
    6: -1.0,  # Sunday
}


def build_date_range(start_date: str, num_days: int) -> pd.DatetimeIndex:
    """Create a contiguous daily DatetimeIndex starting at ``start_date``.

    Args:
        start_date: ISO date string (e.g., ``"2026-01-01"``).
        num_days: Number of consecutive daily observations to generate.

    Returns:
        Daily ``pd.DatetimeIndex``.

    Raises:
        ValueError: If ``num_days <= 0``.
    """
    if num_days <= 0:
        raise ValueError(f"num_days must be > 0, got {num_days}.")
    return pd.date_range(start=start_date, periods=num_days, freq="D")


def _compute_daily_usage(
    resource: ResourceProfile,
    date: pd.Timestamp,
    day_index: int,
    rng: np.random.Generator,
) -> float:
    """Compute one day's baseline usage for a resource."""
    trend_factor = (1.0 + resource.daily_growth_rate) ** day_index
    weekly_factor = 1.0 + resource.weekly_amplitude * _WEEKDAY_SIGNAL[date.weekday()]

    # Gentle annual seasonality for variable workloads (traffic/requests/egress)
    if resource.weekly_amplitude > 0:
        day_of_year = date.timetuple().tm_yday
        yearly_factor = 1.0 + 0.05 * math.sin(2.0 * math.pi * day_of_year / 365.25)
    else:
        yearly_factor = 1.0

    noise_factor = float(rng.normal(loc=1.0, scale=resource.noise_std_fraction))
    raw_usage = resource.base_daily_usage * trend_factor * weekly_factor * yearly_factor * noise_factor
    usage = max(0.0, raw_usage)

    # A single normal EC2 instance cannot exceed 24 instance-hours in one day
    if resource.service == SERVICE_EC2:
        usage = min(usage, 24.0)
        return round(usage, 2)

    if resource.service == SERVICE_LAMBDA:
        return float(round(usage, 0))

    return round(usage, 2)


def generate_baseline_usage(
    accounts: tuple[AccountProfile, ...],
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    currency: str = "USD",
) -> pd.DataFrame:
    """Generate baseline normal usage rows for all accounts, resources, and dates.

    Note: ``cost_usd`` is initialized to ``NaN`` and populated later by
    ``cost_generator.py`` after anomalies are injected.

    Args:
        accounts: Tuple of simulated AWS account profiles.
        dates: Daily date range to simulate.
        rng: NumPy random generator for reproducible output.
        currency: 3-letter ISO currency label.

    Returns:
        DataFrame matching ``USAGE_BILLING_ALL_COLUMNS``.

    Raises:
        ValueError: If ``accounts`` or ``dates`` is empty.
    """
    if not accounts:
        raise ValueError("accounts cannot be empty.")
    if len(dates) == 0:
        raise ValueError("dates cannot be empty.")

    rows: list[dict[str, Any]] = []

    for account in accounts:
        for resource in account.resources:
            for day_index, current_date in enumerate(dates):
                usage_amount = _compute_daily_usage(
                    resource=resource,
                    date=current_date,
                    day_index=day_index,
                    rng=rng,
                )

                if resource.base_cpu_utilization is not None:
                    cpu_noise = float(rng.normal(loc=0.0, scale=4.0))
                    cpu_util = round(
                        float(np.clip(resource.base_cpu_utilization + cpu_noise, 1.0, 99.0)),
                        2,
                    )
                else:
                    cpu_util = np.nan

                rows.append(
                    {
                        "date": current_date.strftime("%Y-%m-%d"),
                        "billing_period": current_date.strftime("%Y-%m"),
                        "account_id": account.account_id,
                        "region": resource.region,
                        "service": resource.service,
                        "resource_id": resource.resource_id,
                        "usage_type": resource.usage_type,
                        "usage_amount": usage_amount,
                        "usage_unit": resource.usage_unit,
                        "metric_type": resource.metric_type,
                        "cost_usd": np.nan,  # filled by cost_generator.py
                        "currency": currency,
                        "is_billing_delayed": False,
                        "avg_cpu_utilization": cpu_util,
                        "is_anomaly": False,
                        "anomaly_type": "none",
                        "scenario_name": "normal",
                    }
                )

    df = pd.DataFrame(rows, columns=list(USAGE_BILLING_ALL_COLUMNS))
    df = df.sort_values(
        by=["date", "account_id", "service", "resource_id"],
        ignore_index=True,
    )
    return df