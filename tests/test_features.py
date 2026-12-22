import numpy as np
import pandas as pd
import pytest

from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import clean_usage_data
from cloud_cost_guard.features.engineer import (
    ANOMALY_FEATURE_COLUMNS,
    FORECAST_FEATURE_COLUMNS,
    add_cyclical_time_features,
    build_daily_forecast_features,
    build_daily_service_features,
    build_hourly_features,
)


def test_cyclical_time_encoding_wraps_midnight_smoothly() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-01T23:00:00Z", "2026-01-02T00:00:00Z", "2026-01-02T01:00:00Z"],
                utc=True,
            )
        }
    )
    encoded = add_cyclical_time_features(df)
    radii = encoded["hour_sin"] ** 2 + encoded["hour_cos"] ** 2
    assert np.allclose(radii, 1.0, atol=1e-5)

    p23 = encoded.loc[0, ["hour_sin", "hour_cos"]].to_numpy(dtype=float)
    p00 = encoded.loc[1, ["hour_sin", "hour_cos"]].to_numpy(dtype=float)
    p01 = encoded.loc[2, ["hour_sin", "hour_cos"]].to_numpy(dtype=float)
    assert np.linalg.norm(p23 - p00) == pytest.approx(np.linalg.norm(p00 - p01), abs=1e-5)


def test_build_hourly_features_has_no_nulls_and_valid_contract() -> None:
    clean_df = clean_usage_data(generate_usage_dataset(days=5))
    feat_df = build_hourly_features(clean_df)

    assert len(feat_df) == len(clean_df)
    assert feat_df.isna().sum().sum() == 0
    assert feat_df["timestamp"].is_monotonic_increasing

    feature_matrix = feat_df[list(ANOMALY_FEATURE_COLUMNS)]
    assert all(np.issubdtype(dt, np.number) for dt in feature_matrix.dtypes)
    assert "is_anomaly" not in ANOMALY_FEATURE_COLUMNS


def test_rolling_baseline_prevents_current_hour_spike_leakage_and_cross_resource_bleed() -> None:
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=30, freq="h")
    res_a = pd.DataFrame(
        {
            "timestamp": timestamps,
            "resource_id": "res-a",
            "usage_qty": 10.0,
            "network_out_gb": 1.0,
            "cpu_utilization_pct": 50.0,
            "has_cpu_metric": 1,
            "cost_usd": [1.0] * 29 + [500.0],
        }
    )
    res_b = pd.DataFrame(
        {
            "timestamp": timestamps,
            "resource_id": "res-b",
            "usage_qty": 10.0,
            "network_out_gb": 1.0,
            "cpu_utilization_pct": 50.0,
            "has_cpu_metric": 1,
            "cost_usd": [2.0] * 30,
        }
    )
    feat_df = build_hourly_features(pd.concat([res_a, res_b], ignore_index=True))

    a_spike = feat_df[feat_df["resource_id"] == "res-a"].iloc[-1]
    assert a_spike["cost_roll_mean_24h"] == pytest.approx(1.0)
    assert a_spike["cost_zscore_24h"] > 100.0

    b_rows = feat_df[feat_df["resource_id"] == "res-b"]
    assert (b_rows["cost_roll_mean_24h"] == 2.0).all()


def test_cost_per_cpu_highlights_idle_and_zeroes_non_compute() -> None:
    clean_df = clean_usage_data(generate_usage_dataset(days=30))
    feat_df = build_hourly_features(clean_df)

    s3_rows = feat_df[feat_df["service"] == "S3"]
    assert (s3_rows["cost_per_cpu"] == 0.0).all()

    idle_mean = feat_df.loc[feat_df["anomaly_type"] == "idle_resource", "cost_per_cpu"].mean()
    normal_ec2_mean = feat_df.loc[
        (feat_df["service"] == "EC2") & (~feat_df["is_anomaly"]), "cost_per_cpu"
    ].mean()
    assert idle_mean > normal_ec2_mean * 3.0


def test_build_daily_forecast_features_uses_strictly_past_lags() -> None:
    daily_df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC"),
            "total_cost_usd": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    result = build_daily_forecast_features(daily_df)

    assert len(result) == 4
    assert result[list(FORECAST_FEATURE_COLUMNS)].isna().sum().sum() == 0

    # Day index 1 (spend=20) should only see spend=10 from Day 0
    assert result.loc[0, "spend_lag_1d"] == 10.0
    assert result.loc[0, "spend_roll_mean_3d"] == 10.0

    # Day index 4 (spend=50) should average Days 1, 2, 3 -> (20+30+40)/3 = 30.0
    assert result.loc[3, "spend_lag_1d"] == 40.0
    assert result.loc[3, "spend_roll_mean_3d"] == pytest.approx(30.0)


def test_build_daily_service_features_tracks_cumulative_growth_and_quota() -> None:
    clean_df = clean_usage_data(generate_usage_dataset(days=3))
    svc_df = build_daily_service_features(clean_df)

    ec2 = svc_df[svc_df["service"] == "EC2"].reset_index(drop=True)
    assert len(ec2) == 3
    assert ec2["cumulative_usage"].is_monotonic_increasing
    assert ec2.loc[0, "remaining_quota"] == pytest.approx(750.0 - ec2.loc[0, "cumulative_usage"], abs=1e-2)
    assert {"usage_growth_rate", "usage_roll_mean_7d", "usage_roll_std_7d", "utilization_pct"}.issubset(
        svc_df.columns
    )