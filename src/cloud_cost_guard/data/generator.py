from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from cloud_cost_guard.config import (
    DEFAULT_ACCOUNT_ID,
    DEFAULT_RESOURCE_PROFILES,
    DEFAULT_SEED,
    EGRESS_PRICE_PER_GB_USD,
    ResourceProfile,
)
from cloud_cost_guard.data.schema import (
    AWSService,
    AnomalyType,
    COMPUTE_SERVICES,
    Environment,
    UsageRecord,
)


def _compute_cost_usd(
    usage_qty: np.ndarray | pd.Series,
    network_out_gb: np.ndarray | pd.Series,
    unit_price_usd: float,
) -> np.ndarray | pd.Series:
    """Compute hourly AWS cost from usage quantity and network egress."""
    return np.round(
        usage_qty * unit_price_usd + network_out_gb * EGRESS_PRICE_PER_GB_USD,
        4,
    )


def _compute_traffic_factors(
    timestamps: pd.DatetimeIndex,
    diurnal_amplitude: float,
    weekend_factor: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute hourly activity multipliers combining diurnal, weekend, and noise terms."""
    hours = timestamps.hour.to_numpy(dtype=float)
    is_weekend = timestamps.day_of_week.to_numpy() >= 5

    diurnal = 1.0 + diurnal_amplitude * np.sin(2.0 * np.pi * (hours - 8.0) / 24.0)
    weekly = np.where(is_weekend, weekend_factor, 1.0)
    noise = rng.normal(loc=1.0, scale=0.06, size=len(timestamps))

    return np.clip(diurnal * weekly * noise, 0.15, 2.5)


def generate_baseline_usage(
    start_date: datetime | str = "2026-01-01T00:00:00Z",
    days: int = 30,
    profiles: tuple[ResourceProfile, ...] = DEFAULT_RESOURCE_PROFILES,
    account_id: str = DEFAULT_ACCOUNT_ID,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Generate a reproducible, schema-validated baseline AWS usage DataFrame."""
    if days <= 0:
        raise ValueError("days must be positive")

    start_ts = pd.Timestamp(start_date)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize(timezone.utc)
    else:
        start_ts = start_ts.tz_convert(timezone.utc)

    timestamps = pd.date_range(start=start_ts, periods=days * 24, freq="h")
    n_hours = len(timestamps)
    rng = np.random.default_rng(seed)

    records: list[dict[str, object]] = []
    progress = np.linspace(0.0, days / 30.0, n_hours)

    for profile in profiles:
        trend = 1.0 + profile.monthly_growth_rate * progress
        traffic = _compute_traffic_factors(
            timestamps=timestamps,
            diurnal_amplitude=profile.diurnal_amplitude,
            weekend_factor=profile.weekend_factor,
            rng=rng,
        )

        usage_multiplier = 1.0 + profile.capacity_elasticity * (traffic - 1.0)
        usage_qty = np.round(profile.base_usage * trend * usage_multiplier, 4)

        net_noise = rng.normal(loc=1.0, scale=0.08, size=n_hours)
        network_out_gb = np.round(
            np.clip(profile.base_network_gb * traffic * net_noise, 0.01, None), 4
        )

        if profile.service in COMPUTE_SERVICES and profile.base_cpu_pct is not None:
            cpu_noise = rng.normal(loc=0.0, scale=4.0, size=n_hours)
            cpu_vals = np.round(
                np.clip(profile.base_cpu_pct * traffic + cpu_noise, 2.0, 95.0), 2
            )
        else:
            cpu_vals = None

        cost_usd = _compute_cost_usd(usage_qty, network_out_gb, profile.unit_price_usd)

        for idx, ts in enumerate(timestamps):
            record = UsageRecord(
                timestamp=ts.to_pydatetime(),
                account_id=account_id,
                service=profile.service,
                region=profile.region,
                environment=profile.environment,
                resource_id=profile.resource_id,
                usage_qty=float(usage_qty[idx]),
                usage_unit=profile.usage_unit,
                cpu_utilization_pct=float(cpu_vals[idx]) if cpu_vals is not None else None,
                network_out_gb=float(network_out_gb[idx]),
                cost_usd=float(cost_usd[idx]),
            )
            records.append(record.model_dump())

    df = pd.DataFrame(records)
    return df.sort_values(["timestamp", "resource_id"]).reset_index(drop=True)


def _apply_window(
    df: pd.DataFrame,
    profile: ResourceProfile,
    window_timestamps: pd.DatetimeIndex,
    anomaly_type: AnomalyType,
    usage_vals: np.ndarray,
    network_vals: np.ndarray,
    cpu_vals: np.ndarray | None,
) -> None:
    """Apply modified telemetry to a resource window and validate each updated row."""
    mask = (df["resource_id"] == profile.resource_id) & (
        df["timestamp"].isin(window_timestamps)
    )
    usage_rounded = np.round(usage_vals, 4)
    network_rounded = np.round(network_vals, 4)

    df.loc[mask, "usage_qty"] = usage_rounded
    df.loc[mask, "network_out_gb"] = network_rounded
    if cpu_vals is not None:
        df.loc[mask, "cpu_utilization_pct"] = np.round(cpu_vals, 2)

    df.loc[mask, "cost_usd"] = _compute_cost_usd(
        usage_rounded, network_rounded, profile.unit_price_usd
    )
    df.loc[mask, "is_anomaly"] = True
    df.loc[mask, "anomaly_type"] = anomaly_type.value

    for row in df.loc[mask].to_dict(orient="records"):
        if pd.isna(row["cpu_utilization_pct"]):
            row["cpu_utilization_pct"] = None
        UsageRecord(**row)


def inject_anomalies(
    df: pd.DataFrame,
    profiles: tuple[ResourceProfile, ...] = DEFAULT_RESOURCE_PROFILES,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Inject realistic labeled AWS cost and utilization anomalies into baseline data."""
    unique_ts = pd.DatetimeIndex(sorted(df["timestamp"].unique()))
    n_hours = len(unique_ts)
    if n_hours < 48:
        raise ValueError("Need at least 48 hours of data to inject anomaly windows")

    out = df.copy()
    rng = np.random.default_rng(seed + 1)

    ec2_prod = next(
        (p for p in profiles if p.service == AWSService.EC2 and p.environment == Environment.PROD),
        None,
    )
    ec2_dev = next(
        (p for p in profiles if p.service == AWSService.EC2 and p.environment != Environment.PROD),
        None,
    )
    s3_prod = next((p for p in profiles if p.service == AWSService.S3), None)
    burst_target = next(
        (p for p in profiles if p.service in {AWSService.LAMBDA, AWSService.EKS}),
        None,
    )

    scenarios = [
        (ec2_prod, AnomalyType.CRYPTO_MINING_SPIKE, 0.20, min(18, max(4, n_hours // 20))),
        (ec2_dev, AnomalyType.IDLE_RESOURCE, 0.40, min(48, max(6, n_hours // 10))),
        (s3_prod, AnomalyType.STORAGE_RUNAWAY, 0.60, min(36, max(6, n_hours // 12))),
        (burst_target, AnomalyType.AUTOSCALING_BURST, 0.80, min(8, max(3, n_hours // 30))),
    ]

    for profile, anomaly_type, start_frac, duration in scenarios:
        if profile is None:
            continue
        start_idx = int(start_frac * n_hours)
        end_idx = min(start_idx + duration, n_hours)
        window_ts = unique_ts[start_idx:end_idx]
        mask = (out["resource_id"] == profile.resource_id) & (out["timestamp"].isin(window_ts))
        n = int(mask.sum())
        if n == 0:
            continue

        cur_usage = out.loc[mask, "usage_qty"].to_numpy(dtype=float)
        cur_net = out.loc[mask, "network_out_gb"].to_numpy(dtype=float)
        cpu_vals: np.ndarray | None = None

        if anomaly_type == AnomalyType.CRYPTO_MINING_SPIKE:
            usage_vals = cur_usage * rng.uniform(2.8, 3.8, size=n)
            network_vals = cur_net * rng.uniform(1.6, 2.4, size=n)
            cpu_vals = rng.uniform(94.0, 99.5, size=n)
        elif anomaly_type == AnomalyType.IDLE_RESOURCE:
            usage_vals = np.full(n, profile.base_usage, dtype=float)
            network_vals = rng.uniform(0.01, 0.04, size=n)
            cpu_vals = rng.uniform(0.5, 2.5, size=n)
        elif anomaly_type == AnomalyType.STORAGE_RUNAWAY:
            usage_vals = cur_usage * rng.uniform(3.2, 4.8, size=n)
            network_vals = cur_net * rng.uniform(6.0, 11.0, size=n)
        else:  # AnomalyType.AUTOSCALING_BURST
            usage_vals = cur_usage * rng.uniform(4.5, 6.5, size=n)
            network_vals = cur_net * rng.uniform(3.0, 5.0, size=n)
            if profile.service in COMPUTE_SERVICES:
                cpu_vals = rng.uniform(85.0, 95.0, size=n)

        _apply_window(
            df=out,
            profile=profile,
            window_timestamps=window_ts,
            anomaly_type=anomaly_type,
            usage_vals=usage_vals,
            network_vals=network_vals,
            cpu_vals=cpu_vals,
        )

    return out


def generate_usage_dataset(
    start_date: datetime | str = "2026-01-01T00:00:00Z",
    days: int = 30,
    profiles: tuple[ResourceProfile, ...] = DEFAULT_RESOURCE_PROFILES,
    account_id: str = DEFAULT_ACCOUNT_ID,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Generate a complete synthetic AWS usage dataset with labeled anomalies."""
    baseline = generate_baseline_usage(
        start_date=start_date,
        days=days,
        profiles=profiles,
        account_id=account_id,
        seed=seed,
    )
    return inject_anomalies(baseline, profiles=profiles, seed=seed)


if __name__ == "__main__":
    df = generate_usage_dataset(days=30)
    print(f"Dataset shape: {df.shape}")
    print(f"Anomaly rate: {df['is_anomaly'].mean():.2%}")
    print("\nBreakdown by anomaly_type:")
    print(df.groupby("anomaly_type")[["cost_usd", "cpu_utilization_pct"]].agg(["count", "mean"]).round(3))