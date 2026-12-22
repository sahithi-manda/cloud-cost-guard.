from pathlib import Path

import pandas as pd
import pytest

from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import (
    aggregate_daily_spend,
    chronological_split,
    clean_usage_data,
    load_raw_usage_csv,
    run_preprocessing_pipeline,
)
def test_aggregate_daily_spend_conserves_cost_and_excludes_non_compute_cpu() -> None:
    df = clean_usage_data(generate_usage_dataset(days=3))
    daily = aggregate_daily_spend(df)

    assert len(daily) == 3
    assert daily["total_cost_usd"].sum() == pytest.approx(df["cost_usd"].sum(), abs=1e-2)

    day_one = df[df["timestamp"].dt.floor("D") == daily["date"].iloc[0]]
    expected_cpu = day_one.loc[day_one["has_cpu_metric"] == 1, "cpu_utilization_pct"].mean()
    assert daily["avg_compute_cpu_pct"].iloc[0] == pytest.approx(expected_cpu, abs=0.02)


def test_chronological_split_prevents_time_leakage_and_partial_hours() -> None:
    df = clean_usage_data(generate_usage_dataset(days=5))
    train_df, test_df = chronological_split(df, train_ratio=0.8)

    assert len(train_df) + len(test_df) == len(df)
    assert train_df["timestamp"].max() < test_df["timestamp"].min()
    # Every hour in train must retain all 6 resources (no mid-hour cut)
    assert (train_df.groupby("timestamp")["resource_id"].nunique() == 6).all()


def test_chronological_split_validates_ratio() -> None:
    df = clean_usage_data(generate_usage_dataset(days=3))
    with pytest.raises(ValueError, match="train_ratio"):
        chronological_split(df, train_ratio=1.0)


def test_run_preprocessing_pipeline_saves_processed_csvs(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw.csv"
    generate_usage_dataset(days=4).to_csv(raw_csv, index=False)

    processed_dir = tmp_path / "processed"
    clean_df, daily_df = run_preprocessing_pipeline(raw_csv, processed_dir)

    assert (processed_dir / "usage_clean.csv").exists()
    assert (processed_dir / "daily_spend.csv").exists()
    assert len(clean_df) == 4 * 24 * 6
    assert len(daily_df) == 4
def test_load_raw_usage_csv_preserves_leading_zero_account_id(tmp_path: Path) -> None:
    df = generate_usage_dataset(days=2, account_id="001234567890")
    csv_path = tmp_path / "usage.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_raw_usage_csv(csv_path)
    assert loaded["account_id"].iloc[0] == "001234567890"
    assert isinstance(loaded["timestamp"].dtype, pd.DatetimeTZDtype)


def test_load_raw_usage_csv_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_usage_csv(tmp_path / "does_not_exist.csv")


def test_clean_usage_data_deduplicates_keeping_latest() -> None:
    df = generate_usage_dataset(days=2).iloc[:2].copy()
    revised = df.iloc[[0]].copy()
    revised["cost_usd"] = 99.99

    combined = pd.concat([df, revised], ignore_index=True)
    cleaned = clean_usage_data(combined)

    assert len(cleaned) == 2
    matched = cleaned[
        (cleaned["timestamp"] == revised["timestamp"].iloc[0])
        & (cleaned["resource_id"] == revised["resource_id"].iloc[0])
    ]
    assert matched["cost_usd"].iloc[0] == 99.99


def test_clean_usage_data_handles_structural_vs_sporadic_cpu_nulls() -> None:
    df = generate_usage_dataset(days=2)
    ec2_mask = df["resource_id"] == "i-0prod-api-01"
    ec2_indices = df.index[ec2_mask]
    # Simulate a missing telemetry sensor reading at hour 1 (NOT hour 0)
    expected_prev_cpu = float(df.loc[ec2_indices[0], "cpu_utilization_pct"])
    df.loc[ec2_indices[1], "cpu_utilization_pct"] = None

    cleaned = clean_usage_data(df)

    assert cleaned["cpu_utilization_pct"].isna().sum() == 0
    ec2_clean = cleaned[cleaned["resource_id"] == "i-0prod-api-01"].reset_index(drop=True)
    assert ec2_clean.loc[1, "cpu_utilization_pct"] == expected_prev_cpu
    assert (ec2_clean["has_cpu_metric"] == 1).all()

    s3_clean = cleaned[cleaned["service"] == "S3"]
    assert (s3_clean["has_cpu_metric"] == 0).all()
    assert (s3_clean["cpu_utilization_pct"] == 0.0).all()


def test_clean_usage_data_handles_delayed_billing_null_costs() -> None:
    df = generate_usage_dataset(days=2)
    s3_indices = df.index[df["resource_id"] == "bucket-datalake-prod"]
    expected_prev_cost = float(df.loc[s3_indices[0], "cost_usd"])
    df.loc[s3_indices[1], "cost_usd"] = None

    cleaned = clean_usage_data(df)
    assert cleaned["cost_usd"].isna().sum() == 0
    s3_clean = cleaned[cleaned["resource_id"] == "bucket-datalake-prod"].reset_index(drop=True)
    assert bool(s3_clean.loc[1, "is_billing_delayed"]) is True
    assert bool(s3_clean.loc[0, "is_billing_delayed"]) is False
    assert s3_clean.loc[1, "cost_usd"] == expected_prev_cost