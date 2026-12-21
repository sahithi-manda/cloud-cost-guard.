"""End-to-end CLI generator for Cloud Cost Guard synthetic AWS datasets.

Usage (from repository root):
    python -m ml.data_generation.dataset_generator
    python -m ml.data_generation.dataset_generator --start-date 2026-01-01 --days 180 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.data_generation.anomaly_generator import (
    inject_cost_spikes,
    inject_delayed_billing,
    inject_usage_anomalies,
)
from ml.data_generation.cost_generator import calculate_daily_costs
from ml.data_generation.free_tier_generator import generate_free_tier_entitlements
from ml.data_generation.schema import (
    ENTITLEMENTS_COLUMNS,
    ENTITLEMENTS_FILENAME,
    METADATA_FILENAME,
    SYNTHETIC_LABEL_COLUMNS,
    USAGE_BILLING_FEATURE_COLUMNS,
    USAGE_BILLING_FILENAME,
)
from ml.data_generation.service_profiles import (
    SYNTHETIC_PRICING_ASSUMPTIONS,
    get_account_profiles,
)
from ml.data_generation.usage_generator import build_date_range, generate_baseline_usage
from ml.data_generation.validator import ValidationReport, validate_datasets
from ml.utils.logger import get_logger


def generate_synthetic_datasets(
    start_date: str = "2026-01-01",
    num_days: int = 180,
    seed: int = 42,
    currency: str = "USD",
    trailing_delay_days: int = 2,
    random_delay_probability: float = 0.01,
) -> tuple[Any, Any, ValidationReport]:
    """Generate and validate synthetic AWS usage/billing and entitlement tables.

    Returns:
        Tuple of ``(usage_billing_df, entitlements_df, validation_report)``.

    Raises:
        ValueError: If generated datasets fail validation.
    """
    rng = np.random.default_rng(seed)
    accounts = get_account_profiles()
    dates = build_date_range(start_date=start_date, num_days=num_days)

    entitlements_df = generate_free_tier_entitlements(accounts=accounts, dates=dates)
    baseline_usage_df = generate_baseline_usage(
        accounts=accounts,
        dates=dates,
        rng=rng,
        currency=currency,
    )
    usage_with_anomalies_df = inject_usage_anomalies(baseline_usage_df, rng=rng)
    billing_df = calculate_daily_costs(
        usage_df=usage_with_anomalies_df,
        entitlements_df=entitlements_df,
        accounts=accounts,
    )
    billing_df = inject_cost_spikes(billing_df, rng=rng)
    billing_df = inject_delayed_billing(
        billing_df,
        rng=rng,
        trailing_delay_days=trailing_delay_days,
        random_delay_probability=random_delay_probability,
    )

    report = validate_datasets(billing_df, entitlements_df)
    if not report.is_valid:
        joined = "\n - ".join(report.errors)
        raise ValueError(f"Synthetic dataset validation failed:\n - {joined}")

    return billing_df, entitlements_df, report


def save_synthetic_datasets(
    usage_df: Any,
    entitlements_df: Any,
    report: ValidationReport,
    output_dir: Path,
    seed: int,
    currency: str,
) -> dict[str, Path]:
    """Write CSV datasets and metadata JSON to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)

    usage_path = output_dir / USAGE_BILLING_FILENAME
    entitlements_path = output_dir / ENTITLEMENTS_FILENAME
    metadata_path = output_dir / METADATA_FILENAME

    usage_df.to_csv(usage_path, index=False, encoding="utf-8")
    entitlements_df.to_csv(entitlements_path, index=False, encoding="utf-8")

    metadata = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "random_seed": seed,
        "currency": currency,
        "files": {
            "usage_billing": USAGE_BILLING_FILENAME,
            "free_tier_entitlements": ENTITLEMENTS_FILENAME,
        },
        "schema": {
            "usage_billing_feature_columns": list(USAGE_BILLING_FEATURE_COLUMNS),
            "synthetic_only_label_columns": list(SYNTHETIC_LABEL_COLUMNS),
            "entitlements_columns": list(ENTITLEMENTS_COLUMNS),
        },
        "synthetic_pricing_assumptions": dict(SYNTHETIC_PRICING_ASSUMPTIONS),
        "validation": {
            "is_valid": report.is_valid,
            "errors": report.errors,
            "summary": report.summary,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "usage_billing": usage_path,
        "free_tier_entitlements": entitlements_path,
        "metadata": metadata_path,
    }


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for synthetic dataset generation."""
    settings = load_settings()
    parser = argparse.ArgumentParser(
        description="Generate validated synthetic AWS usage and billing datasets."
    )
    parser.add_argument(
        "--start-date",
        default="2026-01-01",
        help="Start date in YYYY-MM-DD format (default: 2026-01-01).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=180,
        help="Number of consecutive days to generate (default: 180).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=settings.random_seed,
        help=f"Random seed for reproducibility (default: {settings.random_seed}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.data_synthetic_dir,
        help="Output folder for generated CSV and metadata files.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for Sprint 1 synthetic dataset generation."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.data_generation.dataset_generator",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    args = _parse_args()
    logger.info(
        "Generating synthetic datasets (start=%s, days=%d, seed=%d)...",
        args.start_date,
        args.days,
        args.seed,
    )

    usage_df, entitlements_df, report = generate_synthetic_datasets(
        start_date=args.start_date,
        num_days=args.days,
        seed=args.seed,
        currency=settings.default_currency,
    )
    paths = save_synthetic_datasets(
        usage_df=usage_df,
        entitlements_df=entitlements_df,
        report=report,
        output_dir=args.output_dir,
        seed=args.seed,
        currency=settings.default_currency,
    )

    logger.info("Validation passed: %s", report.summary)
    for label, path in paths.items():
        logger.info("Saved %s -> %s", label, path)


if __name__ == "__main__":
    main()