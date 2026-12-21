"""Sprint 1 tests for synthetic AWS usage/billing and entitlement generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ml.config.constants import SERVICE_EC2, SERVICE_S3
from ml.data_generation.anomaly_generator import inject_delayed_billing
from ml.data_generation.cost_generator import calculate_daily_costs
from ml.data_generation.dataset_generator import (
    generate_synthetic_datasets,
    save_synthetic_datasets,
)
from ml.data_generation.free_tier_generator import generate_free_tier_entitlements
from ml.data_generation.schema import (
    ENTITLEMENTS_FILENAME,
    METADATA_FILENAME,
    SYNTHETIC_LABEL_COLUMNS,
    USAGE_BILLING_FILENAME,
)
from ml.data_generation.service_profiles import get_account_profiles
from ml.data_generation.usage_generator import build_date_range, generate_baseline_usage
from ml.data_generation.validator import validate_datasets, validate_usage_billing


def test_generated_datasets_pass_validation() -> None:
    """Verify default 180-day generation produces valid data and all 6 scenarios."""
    usage_df, ent_df, report = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=180,
        seed=42,
    )
    assert report.is_valid
    assert usage_df.shape == (2160, 17)
    assert ent_df.shape == (72, 9)
    assert report.summary["delayed_billing_rows"] > 0

    scenarios = set(usage_df[usage_df["is_anomaly"]]["scenario_name"].unique())
    assert scenarios == {
        "multi_vm_leak",
        "runaway_lambda",
        "egress_spike",
        "idle_ec2",
        "s3_growth_drift",
        "unexpected_cost_surge",
    }


def test_generation_is_reproducible_with_same_seed() -> None:
    """Verify identical seeds produce byte-identical DataFrames."""
    u1, e1, _ = generate_synthetic_datasets(start_date="2026-01-01", num_days=90, seed=42)
    u2, e2, _ = generate_synthetic_datasets(start_date="2026-01-01", num_days=90, seed=42)
    assert_frame_equal(u1, u2)
    assert_frame_equal(e1, e2)


def test_different_seeds_produce_different_noise() -> None:
    """Verify different random seeds change simulated variable usage."""
    u1, _, _ = generate_synthetic_datasets(start_date="2026-01-01", num_days=60, seed=42)
    u2, _, _ = generate_synthetic_datasets(start_date="2026-01-01", num_days=60, seed=99)
    assert not u1["usage_amount"].equals(u2["usage_amount"])


def test_additive_quota_crossing_math() -> None:
    """Verify EC2 boundary day charges ONLY the hours above the 750-hr quota."""
    accounts = get_account_profiles()
    dates = build_date_range("2026-01-01", 2)
    ent_df = generate_free_tier_entitlements(accounts, dates)
    usage_df = generate_baseline_usage(accounts, dates, np.random.default_rng(1))

    ec2_mask = (usage_df["account_id"] == "acct-startup-free") & (
        usage_df["service"] == SERVICE_EC2
    )
    usage_df.loc[ec2_mask & (usage_df["date"] == "2026-01-01"), "usage_amount"] = 500.0
    usage_df.loc[ec2_mask & (usage_df["date"] == "2026-01-02"), "usage_amount"] = 300.0

    billed_df = calculate_daily_costs(usage_df, ent_df, accounts)
    day1_cost = float(
        billed_df.loc[ec2_mask & (billed_df["date"] == "2026-01-01"), "cost_usd"].iloc[0]
    )
    day2_cost = float(
        billed_df.loc[ec2_mask & (billed_df["date"] == "2026-01-02"), "cost_usd"].iloc[0]
    )

    assert day1_cost == 0.0
    # 500 + 300 = 800 -> 50 billable hrs * $0.0104/hr = $0.52
    assert day2_cost == pytest.approx(50.0 * 0.0104, abs=1e-6)


def test_gauge_s3_prorated_monthly_cost() -> None:
    """Verify 10 GB stored all June bills 5 GB-Month excess (NOT 30x that)."""
    accounts = get_account_profiles()
    dates = build_date_range("2026-06-01", 30)  # June has 30 days
    ent_df = generate_free_tier_entitlements(accounts, dates)
    usage_df = generate_baseline_usage(accounts, dates, np.random.default_rng(2))

    s3_mask = (usage_df["account_id"] == "acct-startup-free") & (
        usage_df["service"] == SERVICE_S3
    )
    usage_df.loc[s3_mask, "usage_amount"] = 10.0

    billed_df = calculate_daily_costs(usage_df, ent_df, accounts)
    total_june_s3_cost = float(billed_df.loc[s3_mask, "cost_usd"].sum())
    expected_cost = (10.0 - 5.0) * 0.023  # $0.115 for the entire month
    assert total_june_s3_cost == pytest.approx(expected_cost, abs=1e-4)


def test_account_without_free_tier_is_billed_from_day_one() -> None:
    """Verify mature account EC2 (no free tier) incurs cost from Day 1."""
    usage_df, _, _ = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=60,
        seed=42,
        trailing_delay_days=0,
        random_delay_probability=0.0,
    )
    ec2_mature = usage_df[
        (usage_df["account_id"] == "acct-mature-paid")
        & (usage_df["service"] == SERVICE_EC2)
    ]
    assert (ec2_mature["cost_usd"] > 0.0).all()


def test_validator_catches_unit_cost_and_label_errors() -> None:
    """Verify validator detects corrupted unit, negative cost, and label mismatch."""
    usage_df, _, _ = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=60,
        seed=42,
        trailing_delay_days=0,
        random_delay_probability=0.0,
    )
    corrupted = usage_df.copy()
    s3_idx = corrupted.index[corrupted["service"] == SERVICE_S3][0]
    corrupted.loc[s3_idx, "usage_unit"] = "hours"
    corrupted.loc[s3_idx, "cost_usd"] = -5.0
    corrupted.loc[s3_idx, "is_anomaly"] = False
    corrupted.loc[s3_idx, "anomaly_type"] = "usage_spike"

    errors = validate_usage_billing(corrupted)
    joined = " | ".join(errors)
    assert "usage_unit" in joined
    assert "negative" in joined
    assert "Inconsistent anomaly labels" in joined


def test_validator_catches_missing_entitlement_reference() -> None:
    """Verify referential integrity check fails when an entitlement row is dropped."""
    usage_df, ent_df, _ = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=60,
        seed=42,
    )
    broken_ent = ent_df.iloc[1:].reset_index(drop=True)
    report = validate_datasets(usage_df, broken_ent)
    assert not report.is_valid
    assert any("Missing entitlement records" in err for err in report.errors)


def test_save_synthetic_datasets_writes_all_files(tmp_path: Path) -> None:
    """Verify CSV files and metadata JSON (with disclaimer) are written cleanly."""
    usage_df, ent_df, report = generate_synthetic_datasets(
        start_date="2026-01-01",
        num_days=60,
        seed=42,
    )
    paths = save_synthetic_datasets(
        usage_df=usage_df,
        entitlements_df=ent_df,
        report=report,
        output_dir=tmp_path,
        seed=42,
        currency="USD",
    )

    assert paths["usage_billing"] == tmp_path / USAGE_BILLING_FILENAME
    assert paths["free_tier_entitlements"] == tmp_path / ENTITLEMENTS_FILENAME
    assert paths["metadata"] == tmp_path / METADATA_FILENAME
    for path in paths.values():
        assert path.exists()

    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert "Synthetic data" in meta["disclaimer"]
    assert meta["schema"]["synthetic_only_label_columns"] == list(SYNTHETIC_LABEL_COLUMNS)
    assert "EC2" in meta["synthetic_pricing_assumptions"]


@pytest.mark.parametrize(
    ("num_days", "trailing_delay_days", "prob"),
    [
        (0, 2, 0.01),
        (60, -1, 0.01),
        (60, 2, 1.5),
    ],
)
def test_invalid_generation_parameters_raise_value_error(
    num_days: int,
    trailing_delay_days: int,
    prob: float,
) -> None:
    """Verify invalid parameters fail fast with ValueError."""
    if num_days <= 0:
        with pytest.raises(ValueError):
            build_date_range("2026-01-01", num_days)
    else:
        dummy_df = pd.DataFrame(
            {"date": ["2026-01-01"], "cost_usd": [1.0], "is_billing_delayed": [False], "is_anomaly": [False]}
        )
        with pytest.raises(ValueError):
            inject_delayed_billing(
                dummy_df,
                np.random.default_rng(42),
                trailing_delay_days=trailing_delay_days,
                random_delay_probability=prob,
            )