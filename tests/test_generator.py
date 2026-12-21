import pandas as pd
import pytest

from cloud_cost_guard.data.generator import generate_baseline_usage
from cloud_cost_guard.data.schema import COMPUTE_SERVICES


def test_baseline_shape_and_columns() -> None:
    df = generate_baseline_usage(days=7)
    # 7 days * 24 hours * 6 default resource profiles = 1008 rows
    assert df.shape == (1008, 13)
    assert df["is_anomaly"].sum() == 0
    assert df["timestamp"].is_monotonic_increasing


def test_baseline_is_reproducible_with_same_seed() -> None:
    df1 = generate_baseline_usage(days=5, seed=123)
    df2 = generate_baseline_usage(days=5, seed=123)
    pd.testing.assert_frame_equal(df1, df2)


def test_different_seeds_produce_different_values() -> None:
    df1 = generate_baseline_usage(days=5, seed=123)
    df2 = generate_baseline_usage(days=5, seed=999)
    assert not df1["cost_usd"].equals(df2["cost_usd"])


def test_compute_vs_non_compute_cpu_nulls() -> None:
    df = generate_baseline_usage(days=3)
    compute_names = {s.value for s in COMPUTE_SERVICES}
    is_compute = df["service"].isin(compute_names)

    assert df.loc[is_compute, "cpu_utilization_pct"].notna().all()
    assert df.loc[~is_compute, "cpu_utilization_pct"].isna().all()


def test_invalid_days_raises_value_error() -> None:
    with pytest.raises(ValueError, match="days must be positive"):
        generate_baseline_usage(days=0)
from cloud_cost_guard.data.generator import (
    generate_baseline_usage,
    generate_usage_dataset,
)
from cloud_cost_guard.data.schema import AnomalyType, COMPUTE_SERVICES, UsageRecord


def test_full_dataset_contains_all_anomaly_types() -> None:
    df = generate_usage_dataset(days=30)
    present_types = set(df["anomaly_type"].unique())
    expected_types = {a.value for a in AnomalyType}
    assert present_types == expected_types
    assert 0.01 < df["is_anomaly"].mean() < 0.15


def test_anomaly_telemetry_signatures_match_domain_rules() -> None:
    df = generate_usage_dataset(days=30)

    crypto = df[df["anomaly_type"] == AnomalyType.CRYPTO_MINING_SPIKE.value]
    assert (crypto["cpu_utilization_pct"] >= 94.0).all()

    idle = df[df["anomaly_type"] == AnomalyType.IDLE_RESOURCE.value]
    assert (idle["cpu_utilization_pct"] <= 3.0).all()
    assert (idle["cost_usd"] > 0.0).all()


def test_generated_dataset_passes_usage_record_validation() -> None:
    df = generate_usage_dataset(days=7)
    for row in df.to_dict(orient="records"):
        if pd.isna(row["cpu_utilization_pct"]):
            row["cpu_utilization_pct"] = None
        UsageRecord(**row)