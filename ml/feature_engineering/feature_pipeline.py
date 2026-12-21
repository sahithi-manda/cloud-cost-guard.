"""End-to-end feature engineering pipeline for Cloud Cost Guard (Sprint 4).

Usage (from repository root):
    python -m ml.feature_engineering.feature_pipeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.data_generation.schema import SYNTHETIC_LABEL_COLUMNS
from ml.feature_engineering.cost_features import (
    add_account_daily_cost_features,
    add_resource_cost_features,
)
from ml.feature_engineering.lag_features import add_lag_features
from ml.feature_engineering.rolling_features import add_rolling_features
from ml.feature_engineering.temporal_features import add_temporal_features
from ml.feature_engineering.usage_features import add_usage_and_quota_features
from ml.preprocessing.preprocessing_pipeline import (
    PROCESSED_DAILY_COST_FILENAME,
    PROCESSED_USAGE_FILENAME,
)
from ml.utils.logger import get_logger

FEATURES_USAGE_FILENAME = "features_usage_billing.csv"
FEATURES_DAILY_COST_FILENAME = "features_daily_account_cost.csv"
FEATURE_METADATA_FILENAME = "feature_metadata.json"

RESOURCE_GROUP_COLS = ["account_id", "service", "resource_id"]
ACCOUNT_GROUP_COLS = ["account_id"]


def build_usage_billing_features(usage_df: pd.DataFrame) -> pd.DataFrame:
    """Build leak-free temporal, lag, rolling, quota, and cost features."""
    df = add_temporal_features(usage_df)
    df = add_lag_features(
        df,
        group_cols=RESOURCE_GROUP_COLS,
        target_cols=["usage_amount", "cost_usd"],
        lags=(1, 7, 14),
    )
    df = add_rolling_features(
        df,
        group_cols=RESOURCE_GROUP_COLS,
        target_cols=["usage_amount", "cost_usd"],
        windows=(7, 14, 28),
    )
    df = add_usage_and_quota_features(df)
    df = add_resource_cost_features(df)
    return df.sort_values(
        ["date", "account_id", "service", "resource_id"], ignore_index=True
    )


def build_daily_account_cost_features(daily_cost_df: pd.DataFrame) -> pd.DataFrame:
    """Build leak-free forecasting features at account daily cost level."""
    df = add_temporal_features(daily_cost_df)
    df = add_lag_features(
        df,
        group_cols=ACCOUNT_GROUP_COLS,
        target_cols=["total_cost_usd"],
        lags=(1, 7, 14),
    )
    df = add_rolling_features(
        df,
        group_cols=ACCOUNT_GROUP_COLS,
        target_cols=["total_cost_usd"],
        windows=(7, 14, 28),
    )
    df = add_account_daily_cost_features(df)
    return df.sort_values(["account_id", "date"], ignore_index=True)


def run_feature_pipeline(
    processed_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load preprocessed CSVs and generate both feature-engineered tables."""
    usage_path = processed_dir / PROCESSED_USAGE_FILENAME
    cost_path = processed_dir / PROCESSED_DAILY_COST_FILENAME

    if not usage_path.exists() or not cost_path.exists():
        raise FileNotFoundError(
            f"Missing processed CSVs in {processed_dir}. "
            "Run: python -m ml.preprocessing.preprocessing_pipeline"
        )

    usage_df = pd.read_csv(usage_path, parse_dates=["date"])
    daily_cost_df = pd.read_csv(cost_path, parse_dates=["date"])

    usage_features_df = build_usage_billing_features(usage_df)
    daily_cost_features_df = build_daily_account_cost_features(daily_cost_df)

    metadata: dict[str, Any] = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "excluded_synthetic_label_columns": list(SYNTHETIC_LABEL_COLUMNS),
        "usage_features": {
            "rows": int(len(usage_features_df)),
            "cols": int(len(usage_features_df.columns)),
            "columns": list(usage_features_df.columns),
        },
        "daily_account_cost_features": {
            "rows": int(len(daily_cost_features_df)),
            "cols": int(len(daily_cost_features_df.columns)),
            "columns": list(daily_cost_features_df.columns),
        },
    }
    return usage_features_df, daily_cost_features_df, metadata


def save_feature_outputs(
    usage_features_df: pd.DataFrame,
    daily_cost_features_df: pd.DataFrame,
    metadata: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Save engineered feature CSVs and feature metadata JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    usage_path = output_dir / FEATURES_USAGE_FILENAME
    cost_path = output_dir / FEATURES_DAILY_COST_FILENAME
    meta_path = output_dir / FEATURE_METADATA_FILENAME

    usage_features_df.to_csv(usage_path, index=False, encoding="utf-8")
    daily_cost_features_df.to_csv(cost_path, index=False, encoding="utf-8")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "usage_features": usage_path,
        "daily_cost_features": cost_path,
        "metadata": meta_path,
    }


def main() -> None:
    """CLI entrypoint for Sprint 4 feature engineering."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.feature_engineering.feature_pipeline",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    usage_feat, cost_feat, metadata = run_feature_pipeline(settings.data_processed_dir)
    paths = save_feature_outputs(
        usage_feat,
        cost_feat,
        metadata,
        settings.data_processed_dir,
    )
    logger.info(
        "Usage features: %d rows x %d cols",
        metadata["usage_features"]["rows"],
        metadata["usage_features"]["cols"],
    )
    logger.info(
        "Daily account cost features: %d rows x %d cols",
        metadata["daily_account_cost_features"]["rows"],
        metadata["daily_account_cost_features"]["cols"],
    )
    for name, path in paths.items():
        logger.info("Saved %s -> %s", name, path)


if __name__ == "__main__":
    main()