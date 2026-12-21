from pathlib import Path

import pandas as pd
import pytest

from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.validator import save_dataset_csv, validate_dataset


def test_validate_dataset_returns_summary() -> None:
    df = generate_usage_dataset(days=30)
    summary = validate_dataset(df)
    assert summary.row_count == 4320
    assert summary.resource_count == 6
    assert summary.anomaly_count == 110
    assert summary.total_cost_usd > 0.0


def test_validate_rejects_missing_columns() -> None:
    df = generate_usage_dataset(days=7).drop(columns=["cost_usd"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(df)


def test_validate_rejects_duplicate_timestamp_resource() -> None:
    df = generate_usage_dataset(days=7)
    dup = pd.concat([df, df.iloc[[-1]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_dataset(dup)


def test_validate_rejects_inconsistent_anomaly_labels() -> None:
    df = generate_usage_dataset(days=7)
    normal_idx = df.index[~df["is_anomaly"]][0]
    df.loc[normal_idx, "is_anomaly"] = True
    with pytest.raises(ValueError, match="Inconsistent anomaly labels"):
        validate_dataset(df)


def test_save_dataset_csv_writes_file(tmp_path: Path) -> None:
    df = generate_usage_dataset(days=7)
    output_file = tmp_path / "raw" / "usage.csv"
    summary = save_dataset_csv(df, output_file)

    assert output_file.exists()
    loaded = pd.read_csv(output_file)
    assert len(loaded) == summary.row_count