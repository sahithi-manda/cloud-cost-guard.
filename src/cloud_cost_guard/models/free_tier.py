from __future__ import annotations

from datetime import timedelta
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict


class FreeTierQuota(BaseModel):
    """Monthly AWS Free Tier quota specification for a cloud metric."""

    model_config = ConfigDict(frozen=True)

    service: str
    monthly_limit: float
    unit: str
    metric_type: Literal["additive", "gauge"] = "additive"


AWS_FREE_TIER_LIMITS: dict[str, FreeTierQuota] = {
    "EC2": FreeTierQuota(service="EC2", monthly_limit=750.0, unit="vCPU-hours"),
    "RDS": FreeTierQuota(service="RDS", monthly_limit=750.0, unit="DB-hours"),
    "S3": FreeTierQuota(service="S3", monthly_limit=5.0, unit="GB-month"),
    "Lambda": FreeTierQuota(service="Lambda", monthly_limit=1.0, unit="1M-requests"),
    "DATA_TRANSFER": FreeTierQuota(service="DATA_TRANSFER", monthly_limit=100.0, unit="GB"),
}


class FreeTierForecast(BaseModel):
    """Current consumption and predicted exhaustion window against a Free Tier limit."""

    model_config = ConfigDict(frozen=True)

    service: str
    unit: str
    monthly_limit: float
    used_qty: float
    remaining_qty: float
    utilization_pct: float
    daily_burn_rate: float
    status: str
    expected_days_remaining: float | None
    earliest_days_remaining: float | None
    latest_days_remaining: float | None
    exhaustion_date: str | None
    alert_message: str


def forecast_service_exhaustion(
    service: str,
    daily_usage: pd.Series | np.ndarray | list[float],
    last_date: pd.Timestamp,
    quota: FreeTierQuota,
    billing_cycle_days: int = 30,
) -> FreeTierForecast:
    """Forecast when a service will exhaust its monthly Free Tier quota with 95% bounds."""
    rates = np.asarray(daily_usage, dtype=float)
    if len(rates) == 0:
        raise ValueError(f"daily_usage cannot be empty for {service}")
    if (rates < 0.0).any():
        raise ValueError("daily_usage cannot contain negative values")

    if quota.metric_type == "gauge":
        used_qty = float(rates[-1])
        deltas = np.diff(rates) if len(rates) >= 2 else np.array([0.0])
        rate_mean = max(float(np.mean(deltas)), 0.0)
        se = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas))) if len(deltas) >= 2 else 0.0
    else:
        used_qty = float(np.sum(rates))
        rate_mean = float(np.mean(rates))
        se = float(np.std(rates, ddof=1) / np.sqrt(len(rates))) if len(rates) >= 2 else 0.0

    remaining_qty = max(quota.monthly_limit - used_qty, 0.0)
    utilization_pct = (used_qty / quota.monthly_limit) * 100.0
    days_elapsed = len(rates)
    days_left_in_cycle = max(billing_cycle_days - days_elapsed, 0)

    rate_high = max(rate_mean + 1.96 * se, rate_mean)
    rate_low = max(rate_mean - 1.96 * se, 0.1 * rate_mean) if rate_mean > 0 else 0.0

    last_ts = pd.Timestamp(last_date)
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")

    if remaining_qty == 0.0:
        status = "EXCEEDED"
        expected_days = 0.0
        earliest_days = 0.0
        latest_days = 0.0
        exhaustion_date = last_ts.date().isoformat()
        alert_msg = (
            f"Free tier limit exceeded for {service}: "
            f"{used_qty:.2f}/{quota.monthly_limit:.1f} {quota.unit} used ({utilization_pct:.1f}%)."
        )
    elif rate_mean <= 1e-9:
        status = "SAFE"
        expected_days = None
        earliest_days = None
        latest_days = None
        exhaustion_date = None
        alert_msg = f"{service} has zero recent consumption ({used_qty:.2f}/{quota.monthly_limit:.1f} {quota.unit})."
    else:
        expected_days = round(remaining_qty / rate_mean, 1)
        earliest_days = round(remaining_qty / rate_high, 1)
        latest_days = round(remaining_qty / rate_low, 1)
        exhaustion_date = (last_ts + timedelta(days=round(expected_days))).date().isoformat()

        if expected_days <= days_left_in_cycle:
            status = "AT_RISK"
            alert_msg = (
                f"Your {service} free tier ({quota.monthly_limit:.1f} {quota.unit}) is projected "
                f"to run out in {expected_days:.1f} days (95% range: {earliest_days:.1f}-"
                f"{latest_days:.1f} days, around {exhaustion_date})."
            )
        else:
            status = "ON_TRACK"
            alert_msg = (
                f"{service} is on track at {utilization_pct:.1f}% used "
                f"({used_qty:.2f}/{quota.monthly_limit:.1f} {quota.unit}); "
                f"projected exhaustion in {expected_days:.1f} days."
            )

    return FreeTierForecast(
        service=service,
        unit=quota.unit,
        monthly_limit=quota.monthly_limit,
        used_qty=round(used_qty, 2),
        remaining_qty=round(remaining_qty, 2),
        utilization_pct=round(utilization_pct, 2),
        daily_burn_rate=round(rate_mean, 4),
        status=status,
        expected_days_remaining=expected_days,
        earliest_days_remaining=earliest_days,
        latest_days_remaining=latest_days,
        exhaustion_date=exhaustion_date,
        alert_message=alert_msg,
    )


def forecast_all_free_tier_services(
    clean_df: pd.DataFrame,
    quotas: dict[str, FreeTierQuota] = AWS_FREE_TIER_LIMITS,
    billing_cycle_days: int = 30,
) -> list[FreeTierForecast]:
    """Compute Free Tier usage & exhaustion forecasts across all tracked AWS services."""
    if clean_df.empty:
        raise ValueError("Cannot compute Free Tier forecasts on an empty DataFrame")

    work = clean_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["date"] = work["timestamp"].dt.floor("D")
    last_date = work["date"].max()

    results: list[FreeTierForecast] = []
    for key, quota in quotas.items():
        agg_fn = "max" if quota.metric_type == "gauge" else "sum"
        if key == "DATA_TRANSFER":
            daily_series = work.groupby("date")["network_out_gb"].agg(agg_fn).sort_index()
        else:
            svc_df = work[work["service"] == key]
            if svc_df.empty:
                continue
            daily_series = svc_df.groupby("date")["usage_qty"].agg(agg_fn).sort_index()

        results.append(
            forecast_service_exhaustion(
                service=key,
                daily_usage=daily_series,
                last_date=last_date,
                quota=quota,
                billing_cycle_days=billing_cycle_days,
            )
        )

    priority = {"EXCEEDED": 0, "AT_RISK": 1, "ON_TRACK": 2, "SAFE": 3}
    results.sort(key=lambda r: (priority.get(r.status, 9), -r.utilization_pct))
    return results


if __name__ == "__main__":
    from cloud_cost_guard.data.preprocess import clean_usage_data, load_raw_usage_csv

    df = clean_usage_data(load_raw_usage_csv("data/raw/aws_usage_30d.csv"))
    # Simulate evaluating mid-month (first 15 days of usage)
    cutoff = df["timestamp"].min() + pd.Timedelta(days=15)
    mid_month_df = df[df["timestamp"] < cutoff]

    forecasts = forecast_all_free_tier_services(mid_month_df)
    for item in forecasts:
        print(f"[{item.status:8s}] {item.service:13s} | {item.alert_message}")