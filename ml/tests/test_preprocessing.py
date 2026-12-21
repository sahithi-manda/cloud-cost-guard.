"""Sprint 3 tests for data loading, cleaning, missing values, and pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.config.constants import SERVICE_EC2
from ml.data_generation.dataset_generator import (
    generate_synthetic_datasets,
    save_synthetic_datasets,
)
from ml.data_generation.schema import SYNTHETIC_LABEL_COLUMNS
from ml.preprocessing.data_cleaner import clean_usage_billing
from ml.preprocessing.data_loader import load_usage_billing
from ml.preprocessing.data_transformer import (
    aggregate_daily_account_cost,
    merge_entitlements,
)
from ml.preprocessing.missing_values import handle_missing_values
from ml.preprocessing.preprocessing_pipeline import (
    run_preprocessing,
    save_preprocessed_outputs,
)


def _write_temp_synthetic(tmp_path: Path, num_days: int = 60) -> Path:
    usage_df, ent_df, report = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=num_days,
        seed=42,
    )
    save_synthetic_datasets(usage_df, ent_df, report, tmp_path, seed=42, currency="USD")
    return tmp_path


def test_load_usage_billing_can_strip_synthetic_labels(tmp_path: Path) -> None:
    """Verify include_labels=False removes all synthetic-only label columns."""
    data_dir = _write_temp_synthetic(tmp_path)
    df = load_usage_billing(data_dir / "usage_billing_daily.csv", include_labels=False)
    for col in SYNTHETIC_LABEL_COLUMNS:
        assert col not in df.columns


def test_clean_usage_billing_prefers_finalized_over_delayed_duplicate() -> None:
    """Verify deduplication keeps non-delayed cost when primary keys collide."""
    usage_df, _, _ = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=50,
        seed=42,
        trailing_delay_days=0,
        random_delay_probability=0.0,
    )
    base_row = usage_df.iloc[0].copy()
    delayed_dup = base_row.copy()
    delayed_dup["is_billing_delayed"] = True
    delayed_dup["cost_usd"] = np.nan

    combined = pd.concat([usage_df, pd.DataFrame([delayed_dup])], ignore_index=True)
    cleaned, stats = clean_usage_billing(combined)

    assert stats["duplicates_removed"] == 1
    assert stats["final_rows"] == len(usage_df)
    match = cleaned[
        (cleaned["date"] == pd.Timestamp(base_row["date"]))
        & (cleaned["account_id"] == base_row["account_id"])
        & (cleaned["service"] == base_row["service"])
        & (cleaned["resource_id"] == base_row["resource_id"])
    ]
    assert len(match) == 1
    assert bool(match["is_billing_delayed"].iloc[0]) is False
    assert pd.notna(match["cost_usd"].iloc[0])


def test_missing_values_preserves_delayed_cost_and_non_ec2_nulls() -> None:
    """Regression test: exact non-EC2 null count and zero fake-zero cost fills."""
    usage_df, _, _ = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=180,
        seed=42,
    )
    usage_clean, _ = clean_usage_billing(usage_df)

    # Inject one missing EC2 CPU row on Day 2 (should forward-fill from Day 1 only)
    ec2_rows = usage_clean[
        (usage_clean["account_id"] == "acct-startup-free")
        & (usage_clean["service"] == SERVICE_EC2)
    ].sort_values("date")
    day1_cpu = float(ec2_rows.iloc[0]["avg_cpu_utilization"])
    day2_idx = ec2_rows.index[1]
    usage_clean.loc[day2_idx, "avg_cpu_utilization"] = np.nan

    processed, stats = handle_missing_values(usage_clean)

    # Exact structural null count: 3 accounts * 3 non-EC2 services * 180 days = 1620
    assert stats["non_ec2_cpu_kept_null"] == 1620
    assert stats["ec2_cpu_filled_past_only"] == 1
    # Delayed cost rows must remain NaN (never filled with 0.0!)
    delayed_rows = processed[processed["is_billing_delayed"]]
    assert delayed_rows["cost_usd"].isna().all()
    assert (~delayed_rows["cost_is_finalized"]).all()

    repaired_row = processed[
        (processed["account_id"] == "acct-startup-free")
        & (processed["service"] == SERVICE_EC2)
        & (processed["date"] == ec2_rows.iloc[1]["date"])
    ]
    assert float(repaired_row["avg_cpu_utilization"].iloc[0]) == pytest.approx(day1_cpu)


def test_merge_and_daily_cost_keep_fully_delayed_days_as_nan() -> None:
    """Verify entitlement merge preserves row count and delayed days stay NaN."""
    usage_df, ent_df, _ = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=60,
        seed=42,
        trailing_delay_days=2,
        random_delay_probability=0.0,
    )
    usage_clean, _ = clean_usage_billing(usage_df)
    processed, _ = handle_missing_values(usage_clean)
    merged = merge_entitlements(processed, ent_df)
    assert len(merged) == len(processed)

    daily = aggregate_daily_account_cost(merged)
    last_date = daily["date"].max()
    assert daily.loc[daily["date"] == last_date, "total_cost_usd"].isna().all()
    assert (~daily.loc[daily["date"] == last_date, "is_fully_finalized"]).all()


def test_full_preprocessing_pipeline_saves_outputs(tmp_path: Path) -> None:
    """Verify end-to-end Sprint 3 pipeline produces both CSVs and JSON report."""
    raw_dir = _write_temp_synthetic(tmp_path / "synthetic", num_days=60)
    out_dir = tmp_path / "processed"

    usage_df, daily_cost_df, report = run_preprocessing(raw_dir, include_labels=True)
    paths = save_preprocessed_outputs(usage_df, daily_cost_df, report, out_dir)

    assert len(usage_df) == 720  # 3 accounts * 4 resources * 60 days
    assert len(daily_cost_df) == 180  # 3 accounts * 60 days
    assert report["missing_values"]["non_ec2_cpu_kept_null"] == 540  # 3 * 3 * 60
    for path in paths.values():
        assert path.exists()