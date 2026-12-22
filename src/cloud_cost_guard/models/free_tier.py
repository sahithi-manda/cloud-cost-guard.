from __future__ import annotations

from datetime import timedelta
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FreeTierQuota(BaseModel):
    """Monthly AWS Free Tier quota specification for a cloud metric."""

    model_config = ConfigDict(frozen=True)

    service: str
    monthly_limit: float
    unit: str
    metric_type: Literal["additive", "gauge"] = "additive"


class ServiceEntitlement(BaseModel):
    """Account-specific free-tier entitlement override supplied by backend/ETL."""

    model_config = ConfigDict(frozen=True)

    service: str
    usage_unit: str | None = None
    free_tier_type: Literal["always_free", "12_month_free", "trial", "none"] = "12_month_free"
    free_tier_applicable: bool = True
    monthly_free_limit: float | None = Field(default=None, gt=0.0)
    metric_type: Literal["additive", "gauge"] | None = None

    @model_validator(mode="after")
    def validate_entitlement_flags(self) -> ServiceEntitlement:
        if self.free_tier_type == "none" and self.free_tier_applicable:
            raise ValueError("free_tier_applicable must be False when free_tier_type is 'none'")
        return self


def _normalize_service_key(service: str) -> str:
    clean = service.strip()
    if clean in {"DataTransfer", "DATA_TRANSFER"}:
        return "DATA_TRANSFER"
    return clean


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
    predicted_usage_7_days: float = 0.0
    predicted_usage_30_days: float = 0.0
    confidence: Literal["low", "medium", "high"] = "medium"
    data_period: str = ""
    alert_message: str


def _assess_confidence(n_days: int) -> Literal["low", "medium", "high"]:
    if n_days < 7:
        return "low"
    if n_days < 21:
        return "medium"
    return "high"


def _compute_usage_and_burn_rate(
    daily_usage: pd.Series | np.ndarray | list[float],
    service: str,
    metric_type: Literal["additive", "gauge"],
) -> tuple[np.ndarray, float, float, float]:
    rates = np.asarray(daily_usage, dtype=float)
    if len(rates) == 0:
        raise ValueError(f"daily_usage cannot be empty for {service}")
    if (rates < 0.0).any():
        raise ValueError("daily_usage cannot contain negative values")

    if metric_type == "gauge":
        used_qty = float(rates[-1])
        deltas = np.diff(rates) if len(rates) >= 2 else np.array([0.0])
        rate_mean = max(float(np.mean(deltas)), 0.0)
        se = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas))) if len(deltas) >= 2 else 0.0
    else:
        used_qty = float(np.sum(rates))
        rate_mean = float(np.mean(rates))
        se = float(np.std(rates, ddof=1) / np.sqrt(len(rates))) if len(rates) >= 2 else 0.0

    return rates, used_qty, rate_mean, se


def _build_period_metadata(
    days_elapsed: int,
    last_date: pd.Timestamp,
    start_date: pd.Timestamp | None,
) -> tuple[pd.Timestamp, str, Literal["low", "medium", "high"]]:
    last_ts = pd.Timestamp(last_date)
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    start_ts = (
        pd.Timestamp(start_date).tz_localize("UTC")
        if start_date is not None and pd.Timestamp(start_date).tzinfo is None
        else pd.Timestamp(start_date)
        if start_date is not None
        else last_ts - timedelta(days=max(days_elapsed - 1, 0))
    )
    data_period = (
        f"{start_ts.date().isoformat()} to {last_ts.date().isoformat()} ({days_elapsed} days)"
    )
    return last_ts, data_period, _assess_confidence(days_elapsed)


def forecast_service_exhaustion(
    service: str,
    daily_usage: pd.Series | np.ndarray | list[float],
    last_date: pd.Timestamp,
    quota: FreeTierQuota,
    billing_cycle_days: int = 30,
    start_date: pd.Timestamp | None = None,
    free_tier_applicable: bool = True,
) -> FreeTierForecast:
    """Forecast when a service will exhaust its monthly Free Tier quota with 95% bounds."""
    rates, used_qty, rate_mean, se = _compute_usage_and_burn_rate(
        daily_usage, service, quota.metric_type
    )
    days_elapsed = len(rates)
    last_ts, data_period, confidence = _build_period_metadata(days_elapsed, last_date, start_date)
    pred_7d = round(used_qty + rate_mean * 7.0, 2)
    pred_30d = round(used_qty + rate_mean * 30.0, 2)

    if not free_tier_applicable:
        return FreeTierForecast(
            service=service,
            unit=quota.unit,
            monthly_limit=0.0,
            used_qty=round(used_qty, 2),
            remaining_qty=0.0,
            utilization_pct=0.0,
            daily_burn_rate=round(rate_mean, 4),
            status="NOT_APPLICABLE",
            expected_days_remaining=None,
            earliest_days_remaining=None,
            latest_days_remaining=None,
            exhaustion_date=None,
            predicted_usage_7_days=pred_7d,
            predicted_usage_30_days=pred_30d,
            confidence=confidence,
            data_period=data_period,
            alert_message=(
                f"Free tier is not applicable for {service} on this account; "
                f"{used_qty:.2f} {quota.unit} billed at standard rates."
            ),
        )

    remaining_qty = max(quota.monthly_limit - used_qty, 0.0)
    utilization_pct = (used_qty / quota.monthly_limit) * 100.0
    days_left_in_cycle = max(billing_cycle_days - days_elapsed, 0)

    rate_high = max(rate_mean + 1.96 * se, rate_mean)
    rate_low = max(rate_mean - 1.96 * se, 0.1 * rate_mean) if rate_mean > 0 else 0.0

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
        predicted_usage_7_days=pred_7d,
        predicted_usage_30_days=pred_30d,
        confidence=confidence,
        data_period=data_period,
        alert_message=alert_msg,
    )


def _select_service_rows(work: pd.DataFrame, key: str) -> pd.DataFrame | None:
    if key == "DATA_TRANSFER":
        dt_df = work[work["service"].isin({"DataTransfer", "DATA_TRANSFER"})]
        return dt_df if not dt_df.empty else work
    svc_df = work[work["service"] == key]
    return svc_df if not svc_df.empty else None


def _resolve_row_metric_type(svc_df: pd.DataFrame, service_key: str) -> Literal["additive", "gauge"] | None:
    if "metric_type" not in svc_df.columns:
        return None
    if service_key == "DATA_TRANSFER" and not svc_df["service"].isin({"DataTransfer", "DATA_TRANSFER"}).any():
        return None
    non_null = [str(v) for v in svc_df["metric_type"].dropna().unique()]
    if not non_null:
        return None
    if len(non_null) > 1:
        raise ValueError(
            f"Mixed metric_type values {non_null} provided for service {service_key}"
        )
    chosen = non_null[0]
    if chosen not in {"additive", "gauge"}:
        raise ValueError(f"Unsupported metric_type '{chosen}' for service {service_key}")
    return chosen  # type: ignore[return-value]


def _extract_service_daily_usage(
    work: pd.DataFrame,
    svc_df: pd.DataFrame,
    key: str,
    agg_fn: Literal["max", "sum"],
) -> tuple[str, pd.Series]:
    if key == "DATA_TRANSFER":
        if svc_df["service"].isin({"DataTransfer", "DATA_TRANSFER"}).any():
            return str(svc_df["service"].iloc[0]), (
                svc_df.groupby("date")["usage_qty"].agg(agg_fn).sort_index()
            )
        return key, work.groupby("date")["network_out_gb"].agg(agg_fn).sort_index()

    return key, svc_df.groupby("date")["usage_qty"].agg(agg_fn).sort_index()


def forecast_all_free_tier_services(
    clean_df: pd.DataFrame,
    quotas: dict[str, FreeTierQuota] = AWS_FREE_TIER_LIMITS,
    billing_cycle_days: int = 30,
    entitlements: list[ServiceEntitlement] | None = None,
) -> list[FreeTierForecast]:
    """Compute Free Tier usage & exhaustion forecasts across tracked AWS services."""
    if clean_df.empty:
        raise ValueError("Cannot compute Free Tier forecasts on an empty DataFrame")

    work = clean_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["date"] = work["timestamp"].dt.floor("D")
    start_date = work["date"].min()
    last_date = work["date"].max()

    entitlement_map: dict[str, ServiceEntitlement] = {
        _normalize_service_key(ent.service): ent for ent in (entitlements or [])
    }
    ordered_keys = list(quotas.keys()) + [
        k for k in entitlement_map if k not in quotas
    ]

    results: list[FreeTierForecast] = []
    for key in ordered_keys:
        base_quota = quotas.get(key)
        ent = entitlement_map.get(key)
        if base_quota is None and ent is None:
            continue

        svc_df = _select_service_rows(work, key)
        if svc_df is None:
            continue

        row_metric_type = _resolve_row_metric_type(svc_df, key)
        metric_type = (
            ent.metric_type
            if ent is not None and ent.metric_type is not None
            else (row_metric_type if row_metric_type is not None else (base_quota.metric_type if base_quota else "additive"))
        )
        unit = (
            ent.usage_unit
            if ent is not None and ent.usage_unit is not None
            else (base_quota.unit if base_quota else "units")
        )
        free_tier_applicable = ent.free_tier_applicable if ent is not None else True
        monthly_limit = (
            ent.monthly_free_limit
            if ent is not None and ent.monthly_free_limit is not None
            else (base_quota.monthly_limit if base_quota else 0.0)
        )
        if monthly_limit <= 0.0:
            free_tier_applicable = False
            effective_limit = 1.0
        else:
            effective_limit = monthly_limit

        display_service, daily_series = _extract_service_daily_usage(
            work, svc_df, key, "max" if metric_type == "gauge" else "sum"
        )
        if ent is not None:
            display_service = ent.service

        effective_quota = FreeTierQuota(
            service=display_service,
            monthly_limit=effective_limit,
            unit=unit,
            metric_type=metric_type,
        )
        results.append(
            forecast_service_exhaustion(
                service=display_service,
                daily_usage=daily_series,
                last_date=last_date,
                quota=effective_quota,
                billing_cycle_days=billing_cycle_days,
                start_date=start_date,
                free_tier_applicable=free_tier_applicable,
            )
        )

    priority = {"EXCEEDED": 0, "AT_RISK": 1, "ON_TRACK": 2, "SAFE": 3, "NOT_APPLICABLE": 4}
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