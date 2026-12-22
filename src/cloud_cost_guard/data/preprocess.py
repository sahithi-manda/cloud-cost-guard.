from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cloud_cost_guard.data.schema import AnomalyType, COMPUTE_SERVICES


def infer_step_hours(timestamps: pd.Series) -> float:
    """Infer nominal sampling interval in hours (24.0 for daily series, else 1.0)."""
    unique_ts = pd.to_datetime(timestamps, utc=True).drop_duplicates().sort_values()
    if len(unique_ts) < 2:
        return 1.0
    median_hours = float(unique_ts.diff().dropna().dt.total_seconds().median() / 3600.0)
    return 24.0 if median_hours >= 20.0 else 1.0


def load_raw_usage_csv(csv_path: Path | str) -> pd.DataFrame:
    """Load raw AWS usage CSV while preserving string account IDs and UTC timestamps."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Usage CSV not found at {path}")

    df = pd.read_csv(path, dtype={"account_id": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["is_anomaly"] = df["is_anomaly"].astype(bool)
    df["anomaly_type"] = df["anomaly_type"].fillna(AnomalyType.NONE.value).astype(str)
    return df


def clean_usage_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, deduplicate, and handle structural vs sporadic missing values."""
    if df.empty:
        raise ValueError("Cannot preprocess an empty DataFrame")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out["account_id"] = out["account_id"].astype(str).str.zfill(12)

    out = (
        out.sort_values(["timestamp", "resource_id"])
        .drop_duplicates(subset=["timestamp", "resource_id"], keep="last")
        .reset_index(drop=True)
    )

    for col in ("usage_qty", "network_out_gb"):
        out[col] = out[col].astype(float).fillna(0.0).clip(lower=0.0)

    out["cost_usd"] = out["cost_usd"].astype(float)
    delayed_mask = out["cost_usd"].isna()
    if "is_billing_delayed" in out.columns:
        delayed_mask = delayed_mask | out["is_billing_delayed"].fillna(False).astype(bool)
    out["is_billing_delayed"] = delayed_mask

    if out["cost_usd"].isna().any():
        filled_cost = (
            out.groupby("resource_id")["cost_usd"]
            .transform(lambda series: series.ffill().bfill())
        )
        out["cost_usd"] = filled_cost.fillna(0.0)
    out["cost_usd"] = out["cost_usd"].clip(lower=0.0)

    if "metric_type" in out.columns:
        out["metric_type"] = (
            out["metric_type"]
            .where(out["metric_type"].notna(), np.nan)
            .apply(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else np.nan)
        )

    out["cpu_utilization_pct"] = out["cpu_utilization_pct"].astype(float).clip(0.0, 100.0)

    compute_names = {s.value for s in COMPUTE_SERVICES}
    is_compute = out["service"].isin(compute_names)
    out["has_cpu_metric"] = is_compute.astype(int)

    if is_compute.any():
        filled_compute_cpu = (
            out.loc[is_compute]
            .groupby("resource_id")["cpu_utilization_pct"]
            .transform(lambda series: series.ffill().bfill())
        )
        out.loc[is_compute, "cpu_utilization_pct"] = filled_compute_cpu.fillna(0.0)

    out.loc[~is_compute, "cpu_utilization_pct"] = 0.0
    return out


def aggregate_daily_spend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly resource usage into a daily account-level spend time series."""
    if df.empty:
        raise ValueError("Cannot aggregate an empty DataFrame")

    out = df.copy()
    out["date"] = out["timestamp"].dt.floor("D")
    out["compute_cpu"] = out["cpu_utilization_pct"].where(out["has_cpu_metric"] == 1)

    daily = (
        out.groupby("date", as_index=False)
        .agg(
            total_cost_usd=("cost_usd", "sum"),
            total_network_out_gb=("network_out_gb", "sum"),
            avg_compute_cpu_pct=("compute_cpu", "mean"),
            anomaly_count=("is_anomaly", "sum"),
            resource_count=("resource_id", "nunique"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    daily["total_cost_usd"] = daily["total_cost_usd"].round(4)
    daily["total_network_out_gb"] = daily["total_network_out_gb"].round(4)
    daily["avg_compute_cpu_pct"] = daily["avg_compute_cpu_pct"].fillna(0.0).round(2)
    daily["anomaly_count"] = daily["anomaly_count"].astype(int)
    daily["resource_count"] = daily["resource_count"].astype(int)
    return daily


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    time_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame strictly by timestamp cutoff with zero leakage."""
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be strictly between 0 and 1")

    unique_times = df[time_col].drop_duplicates().sort_values().reset_index(drop=True)
    if len(unique_times) < 2:
        raise ValueError("Need at least 2 unique timestamps to perform a split")

    split_idx = max(1, min(len(unique_times) - 1, int(len(unique_times) * train_ratio)))
    cutoff = unique_times.iloc[split_idx]

    train_df = df[df[time_col] < cutoff].copy().reset_index(drop=True)
    test_df = df[df[time_col] >= cutoff].copy().reset_index(drop=True)
    return train_df, test_df


def run_preprocessing_pipeline(
    raw_csv_path: Path | str = "data/raw/aws_usage_30d.csv",
    processed_dir: Path | str = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, clean, aggregate, and persist processed datasets."""
    raw_df = load_raw_usage_csv(raw_csv_path)
    clean_df = clean_usage_data(raw_df)
    daily_df = aggregate_daily_spend(clean_df)

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_dir / "usage_clean.csv", index=False)
    daily_df.to_csv(out_dir / "daily_spend.csv", index=False)
    return clean_df, daily_df


if __name__ == "__main__":
    clean_df, daily_df = run_preprocessing_pipeline()
    train_daily, test_daily = chronological_split(daily_df, train_ratio=0.8, time_col="date")

    print(f"Clean hourly rows: {len(clean_df)} | Daily rows: {len(daily_df)}")
    print(f"Daily train window: {train_daily['date'].min().date()} -> {train_daily['date'].max().date()} ({len(train_daily)} days)")
    print(f"Daily test window:  {test_daily['date'].min().date()} -> {test_daily['date'].max().date()} ({len(test_daily)} days)")
    print("\nTop 5 highest-spend days:")
    print(daily_df.nlargest(5, "total_cost_usd")[["date", "total_cost_usd", "anomaly_count"]].to_string(index=False))