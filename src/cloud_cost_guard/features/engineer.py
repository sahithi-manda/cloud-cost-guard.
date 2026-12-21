from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EPSILON_STD = 0.01
EPSILON_RATIO = 1e-4

ANOMALY_FEATURE_COLUMNS: tuple[str, ...] = (
    "usage_qty",
    "cpu_utilization_pct",
    "has_cpu_metric",
    "network_out_gb",
    "cost_usd",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "cost_lag_1h",
    "cost_lag_24h",
    "cost_roll_mean_24h",
    "cost_roll_std_24h",
    "cost_zscore_24h",
    "usage_ratio_24h",
    "network_ratio_24h",
    "cost_per_cpu",
)

FORECAST_FEATURE_COLUMNS: tuple[str, ...] = (
    "day_index",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "spend_lag_1d",
    "spend_roll_mean_3d",
    "spend_roll_mean_7d",
)


def add_cyclical_time_features(
    df: pd.DataFrame,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """Add cyclical hour encoding and weekend indicator from a UTC timestamp column."""
    out = df.copy()
    ts = pd.to_datetime(out[time_col], utc=True)

    hours = ts.dt.hour.astype(float)
    out["hour_sin"] = np.round(np.sin(2.0 * np.pi * hours / 24.0), 6)
    out["hour_cos"] = np.round(np.cos(2.0 * np.pi * hours / 24.0), 6)
    out["day_of_week"] = ts.dt.day_of_week.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    return out


def build_hourly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer leakage-free lag, rolling baseline, and FinOps ratio features per resource."""
    if df.empty:
        raise ValueError("Cannot engineer features on an empty DataFrame")

    out = add_cyclical_time_features(df, time_col="timestamp")
    out = out.sort_values(["resource_id", "timestamp"]).reset_index(drop=True)

    grouped = out.groupby("resource_id", sort=False)

    out["cost_lag_1h"] = grouped["cost_usd"].shift(1).fillna(out["cost_usd"])
    out["cost_lag_24h"] = grouped["cost_usd"].shift(24).fillna(out["cost_lag_1h"])

    cost_roll_mean = grouped["cost_usd"].transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=1).mean()
    )
    cost_roll_std = grouped["cost_usd"].transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=2).std()
    )
    usage_roll_mean = grouped["usage_qty"].transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=1).mean()
    )
    net_roll_mean = grouped["network_out_gb"].transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=1).mean()
    )

    out["cost_roll_mean_24h"] = cost_roll_mean.fillna(out["cost_usd"]).round(4)
    out["cost_roll_std_24h"] = cost_roll_std.fillna(0.0).round(4)

    out["cost_zscore_24h"] = (
        (out["cost_usd"] - out["cost_roll_mean_24h"])
        / np.maximum(out["cost_roll_std_24h"], EPSILON_STD)
    ).round(4)

    out["usage_ratio_24h"] = (
        out["usage_qty"]
        / np.maximum(usage_roll_mean.fillna(out["usage_qty"]), EPSILON_RATIO)
    ).round(4)

    out["network_ratio_24h"] = (
        out["network_out_gb"]
        / np.maximum(net_roll_mean.fillna(out["network_out_gb"]), EPSILON_RATIO)
    ).round(4)

    out["cost_per_cpu"] = np.round(
        np.where(
            out["has_cpu_metric"] == 1,
            out["cost_usd"] / np.maximum(out["cpu_utilization_pct"], 1.0),
            0.0,
        ),
        4,
    )

    return out.sort_values(["timestamp", "resource_id"]).reset_index(drop=True)


def build_daily_forecast_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-free daily lag, rolling, and calendar features for spend forecasting."""
    if len(daily_df) < 2:
        raise ValueError("Need at least 2 days to build daily forecast features")

    out = daily_df.copy()
    out["date"] = pd.to_datetime(out["date"], utc=True)
    out = out.sort_values("date").reset_index(drop=True)

    out["day_index"] = np.arange(len(out), dtype=int)
    dow = out["date"].dt.day_of_week.astype(float)
    out["dow_sin"] = np.round(np.sin(2.0 * np.pi * dow / 7.0), 6)
    out["dow_cos"] = np.round(np.cos(2.0 * np.pi * dow / 7.0), 6)
    out["is_weekend"] = (out["date"].dt.day_of_week >= 5).astype(int)

    shifted_spend = out["total_cost_usd"].shift(1)
    out["spend_lag_1d"] = shifted_spend
    out["spend_roll_mean_3d"] = shifted_spend.rolling(window=3, min_periods=1).mean().round(4)
    out["spend_roll_mean_7d"] = shifted_spend.rolling(window=7, min_periods=1).mean().round(4)

    return out.dropna(subset=["spend_lag_1d"]).reset_index(drop=True)


def run_feature_pipeline(
    processed_dir: Path | str = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load preprocessed CSVs, build hourly & daily features, and persist outputs."""
    base_dir = Path(processed_dir)
    clean_df = pd.read_csv(base_dir / "usage_clean.csv", dtype={"account_id": str})
    clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"], utc=True)

    daily_df = pd.read_csv(base_dir / "daily_spend.csv")
    daily_df["date"] = pd.to_datetime(daily_df["date"], utc=True)

    hourly_features = build_hourly_features(clean_df)
    daily_features = build_daily_forecast_features(daily_df)

    hourly_features.to_csv(base_dir / "features_hourly.csv", index=False)
    daily_features.to_csv(base_dir / "features_daily.csv", index=False)
    return hourly_features, daily_features


if __name__ == "__main__":
    hourly_feat, daily_feat = run_feature_pipeline()
    print(f"Hourly features shape: {hourly_feat.shape}")
    print(f"Daily features shape:  {daily_feat.shape}")
    print(f"Anomaly feature count: {len(ANOMALY_FEATURE_COLUMNS)}")
    print("\nFirst 5 rows of daily forecast features:")
    preview_cols = ["date", "total_cost_usd", "spend_lag_1d", "spend_roll_mean_3d", "is_weekend"]
    print(daily_feat[preview_cols].head(5).to_string(index=False))