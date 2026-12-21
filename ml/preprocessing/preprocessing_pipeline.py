"""End-to-end reproducible preprocessing pipeline for Cloud Cost Guard (Sprint 3).

Usage (from repository root):
    python -m ml.preprocessing.preprocessing_pipeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.preprocessing.data_cleaner import clean_entitlements, clean_usage_billing
from ml.preprocessing.data_loader import load_synthetic_pair
from ml.preprocessing.data_transformer import (
    aggregate_daily_account_cost,
    merge_entitlements,
)
from ml.preprocessing.missing_values import handle_missing_values
from ml.utils.logger import get_logger

PROCESSED_USAGE_FILENAME = "processed_usage_billing.csv"
PROCESSED_DAILY_COST_FILENAME = "processed_daily_account_cost.csv"
PREPROCESSING_REPORT_FILENAME = "preprocessing_report.json"


def run_preprocessing(
    input_dir: Path,
    include_labels: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load, clean, annotate missingness, merge entitlements, and aggregate cost."""
    usage_raw, ent_raw = load_synthetic_pair(input_dir, include_labels=include_labels)

    usage_clean, usage_clean_stats = clean_usage_billing(usage_raw)
    ent_clean, ent_clean_stats = clean_entitlements(ent_raw)
    usage_ready, missing_stats = handle_missing_values(usage_clean)
    usage_merged = merge_entitlements(usage_ready, ent_clean)
    daily_account_cost = aggregate_daily_account_cost(usage_merged)

    report: dict[str, Any] = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "include_labels": include_labels,
        "usage_cleaning": usage_clean_stats,
        "entitlement_cleaning": ent_clean_stats,
        "missing_values": missing_stats,
        "outputs": {
            "processed_usage_rows": int(len(usage_merged)),
            "processed_usage_cols": int(len(usage_merged.columns)),
            "daily_account_cost_rows": int(len(daily_account_cost)),
            "fully_finalized_account_days": int(
                daily_account_cost["is_fully_finalized"].sum()
            ),
            "incomplete_account_days": int(
                (~daily_account_cost["is_fully_finalized"]).sum()
            ),
        },
    }
    return usage_merged, daily_account_cost, report


def save_preprocessed_outputs(
    usage_df: pd.DataFrame,
    daily_cost_df: pd.DataFrame,
    report: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Save processed CSV datasets and preprocessing report JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    usage_path = output_dir / PROCESSED_USAGE_FILENAME
    cost_path = output_dir / PROCESSED_DAILY_COST_FILENAME
    report_path = output_dir / PREPROCESSING_REPORT_FILENAME

    usage_df.to_csv(usage_path, index=False, encoding="utf-8")
    daily_cost_df.to_csv(cost_path, index=False, encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return {
        "processed_usage": usage_path,
        "daily_account_cost": cost_path,
        "report": report_path,
    }


def main() -> None:
    """CLI entrypoint for Sprint 3 preprocessing."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.preprocessing.preprocessing_pipeline",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    usage_df, daily_cost_df, report = run_preprocessing(
        input_dir=settings.data_synthetic_dir,
        include_labels=True,
    )
    paths = save_preprocessed_outputs(
        usage_df=usage_df,
        daily_cost_df=daily_cost_df,
        report=report,
        output_dir=settings.data_processed_dir,
    )

    logger.info("Preprocessing complete: %s", report["missing_values"])
    logger.info("Outputs summary: %s", report["outputs"])
    for name, path in paths.items():
        logger.info("Saved %s -> %s", name, path)


if __name__ == "__main__":
    main()