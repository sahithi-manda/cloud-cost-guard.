"""Sprint 11 tests for model persistence, SHA-256 checks, and end-to-end pipelines."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.data_generation.dataset_generator import (
    generate_synthetic_datasets,
    save_synthetic_datasets,
)
from ml.data_generation.schema import SYNTHETIC_LABEL_COLUMNS
from ml.pipelines.prediction_pipeline import run_inference_pipeline
from ml.pipelines.training_pipeline import run_training_pipeline
from ml.utils.model_utils import load_latest_bundle, save_model_bundle


def test_save_and_load_bundle_verifies_sha256(tmp_path: Path) -> None:
    paths = save_model_bundle(
        bundle={"selected_cost_models": {"a": "naive_last_value"}},
        models_dir=tmp_path,
        version="v1",
        metadata={"random_seed": 42},
    )
    bundle, meta = load_latest_bundle(tmp_path)
    assert bundle["selected_cost_models"]["a"] == "naive_last_value"
    assert meta["version"] == "v1"

    # Tamper with artifact bytes -> integrity check MUST fail!
    paths["artifact"].write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_latest_bundle(tmp_path)


def test_training_and_unlabeled_inference_pipeline_end_to_end(tmp_path: Path) -> None:
    syn_dir = tmp_path / "synthetic"
    models_dir = tmp_path / "trained_models"
    u_raw, e_raw, report = generate_synthetic_datasets("2026-01-01", 60, seed=42)
    save_synthetic_datasets(u_raw, e_raw, report, syn_dir, seed=42, currency="USD")

    train_out = run_training_pipeline(
        input_dir=syn_dir,
        models_dir=models_dir,
        version="test_v1",
        test_size=14,
        forecast_horizon=14,
        random_seed=42,
    )
    assert Path(train_out["saved_paths"]["artifact"]).exists()
    assert Path(train_out["saved_paths"]["manifest"]).exists()

    # Pass strictly UNLABELED usage data into inference
    unlabeled = u_raw.drop(columns=list(SYNTHETIC_LABEL_COLUMNS))
    pred = run_inference_pipeline(
        usage_df=unlabeled,
        entitlements_df=e_raw,
        models_dir=models_dir,
        horizon_days=14,
    )
    assert pred["model_version"] == "test_v1"
    assert len(pred["cost_forecasts"]) == 3 * 14
    assert len(pred["usage_forecasts"]) == 12 * 14
    assert len(pred["free_tier_predictions"]) == 12
    assert len(pred["risk_scores"]) == 12
    assert len(pred["recommendations"]) > 0