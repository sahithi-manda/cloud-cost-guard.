"""Sprint 4 tests for feature engineering and strict zero-leakage guarantees."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ml.config.constants import SERVICE_EC2, SERVICE_S3
from ml.data_generation.dataset_generator import (
    generate_synthetic_datasets,
    save_synthetic_datasets,
)
from ml.feature_engineering.feature_pipeline import (
    build_daily_account_cost_features,
    build_usage_billing_features,
    run_feature_pipeline,
    save_feature_outputs,
)
from ml.preprocessing.preprocessing_pipeline import (
    run_preprocessing,
    save_preprocessed_outputs,
)


def _prepare_preprocessed(tmp_path: Path, num_days: int = 60) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    syn_dir = tmp_path / "synthetic"
    proc_dir = tmp_path / "processed"
    u_raw, e_raw, report = generate_synthetic_datasets("2026-01-01", num_days, seed=42)
    save_synthetic_datasets(u_raw, e_raw, report, syn_dir, seed=42, currency="USD")
    u_proc, d_proc, p_report = run_preprocessing(syn_dir, include_labels=True)
    save_preprocessed_outputs(u_proc, d_proc, p_report, proc_dir)
    return u_proc, d_proc, proc_dir


def test_no_future_leakage_in_lag_and_rolling_features(tmp_path: Path) -> None:
    """Mutating future day usage/cost MUST NOT alter earlier lag or rolling features."""
    u_proc, _, _ = _prepare_preprocessed(tmp_path, num_days=60)
    cutoff_date = pd.Timestamp("2026-02-10")

    base_feat = build_usage_billing_features(u_proc)

    mutated = u_proc.copy()
    future_mask = mutated["date"] > cutoff_date
    mutated.loc[future_mask, "usage_amount"] = 999999.0
    mutated.loc[future_mask, "cost_usd"] = 999999.0
    mutated_feat = build_usage_billing_features(mutated)

    leak_sensitive_cols = [
        c for c in base_feat.columns if "lag_" in c or "roll_" in c
    ]
    base_past = base_feat[base_feat["date"] <= cutoff_date][leak_sensitive_cols].reset_index(drop=True)
    mut_past = mutated_feat[mutated_feat["date"] <= cutoff_date][leak_sensitive_cols].reset_index(drop=True)
    assert_frame_equal(base_past, mut_past)


def test_rolling_mean_excludes_current_day(tmp_path: Path) -> None:
    """Mutating day t itself MUST NOT alter day t's rolling mean or lag."""
    u_proc, _, _ = _prepare_preprocessed(tmp_path, num_days=60)
    target_date = pd.Timestamp("2026-02-10")

    base = build_usage_billing_features(u_proc)
    mutated = u_proc.copy()
    mutated.loc[mutated["date"] == target_date, "usage_amount"] = 777777.0
    alt = build_usage_billing_features(mutated)

    check_cols = ["usage_amount_lag_1", "usage_amount_roll_mean_7", "usage_amount_roll_std_7"]
    b_row = base[base["date"] == target_date][check_cols].reset_index(drop=True)
    a_row = alt[alt["date"] == target_date][check_cols].reset_index(drop=True)
    assert_frame_equal(b_row, a_row)


def test_s3_mtd_uses_gauge_gb_month_not_raw_sum(tmp_path: Path) -> None:
    """Verify S3 mtd_usage_metric is accrued GB-Month (sum / days_in_month)."""
    u_proc, _, _ = _prepare_preprocessed(tmp_path, num_days=40)
    feat = build_usage_billing_features(u_proc)

    s3_jan = feat[
        (feat["account_id"] == "acct-startup-free")
        & (feat["service"] == SERVICE_S3)
        & (feat["billing_period"] == "2026-01")
    ].sort_values("date")
    expected_final = s3_jan["usage_amount"].sum() / 31.0
    assert float(s3_jan["mtd_usage_metric"].iloc[-1]) == pytest.approx(expected_final, abs=1e-3)


def test_non_applicable_free_tier_has_null_quota_features(tmp_path: Path) -> None:
    """Verify accounts without EC2 free tier have NaN quota utilization/remaining."""
    u_proc, _, _ = _prepare_preprocessed(tmp_path, num_days=40)
    feat = build_usage_billing_features(u_proc)

    mature_ec2 = feat[
        (feat["account_id"] == "acct-mature-paid")
        & (feat["service"] == SERVICE_EC2)
    ]
    assert mature_ec2["free_tier_utilization_pct"].isna().all()
    assert mature_ec2["remaining_free_quota"].isna().all()


def test_full_feature_pipeline_saves_all_outputs(tmp_path: Path) -> None:
    """Verify Sprint 4 pipeline writes both feature CSVs and metadata JSON."""
    _, d_proc, proc_dir = _prepare_preprocessed(tmp_path, num_days=60)
    usage_feat, cost_feat, metadata = run_feature_pipeline(proc_dir)
    paths = save_feature_outputs(usage_feat, cost_feat, metadata, proc_dir)

    assert len(usage_feat) == 720
    assert len(cost_feat) == len(d_proc)
    assert "dow_sin" in usage_feat.columns
    assert "free_tier_utilization_pct" in usage_feat.columns
    assert "mtd_total_cost_usd" in cost_feat.columns
    assert all(p.exists() for p in paths.values())
    assert build_daily_account_cost_features(d_proc)["days_remaining_in_period"].min() >= 0