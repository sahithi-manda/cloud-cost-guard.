"""Data loading utilities for Cloud Cost Guard preprocessing (Sprint 3)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.data_generation.schema import (
    ENTITLEMENTS_COLUMNS,
    ENTITLEMENTS_FILENAME,
    SYNTHETIC_LABEL_COLUMNS,
    USAGE_BILLING_FEATURE_COLUMNS,
    USAGE_BILLING_FILENAME,
)


def _ensure_required_columns(df: pd.DataFrame, required: tuple[str, ...], table_name: str) -> None:
    """Raise ValueError if any required column is missing."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def load_usage_billing(
    csv_path: Path,
    include_labels: bool = True,
) -> pd.DataFrame:
    """Load daily AWS usage/billing CSV with validated schema and parsed dates.

    Args:
        csv_path: Path to ``usage_billing_daily.csv``.
        include_labels: Keep synthetic-only ground-truth columns (``is_anomaly``,
            ``anomaly_type``, ``scenario_name``) for offline evaluation when True.
            Set to False for model inference or unlabeled real AWS data.

    Returns:
        Chronologically sorted DataFrame.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
        ValueError: If required columns are missing or DataFrame is empty.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Usage/billing file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Usage/billing file is empty: {path}")

    _ensure_required_columns(df, USAGE_BILLING_FEATURE_COLUMNS, "usage_billing")

    if not include_labels:
        drop_cols = [col for col in SYNTHETIC_LABEL_COLUMNS if col in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.sort_values(
        by=["date", "account_id", "service", "resource_id"],
        ignore_index=True,
    )
    return df


def load_entitlements(csv_path: Path) -> pd.DataFrame:
    """Load monthly account-specific free-tier entitlements CSV.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
        ValueError: If required columns are missing or DataFrame is empty.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Entitlements file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Entitlements file is empty: {path}")

    _ensure_required_columns(df, ENTITLEMENTS_COLUMNS, "free_tier_entitlements")

    df["period_start"] = pd.to_datetime(df["period_start"], errors="raise")
    df["period_end"] = pd.to_datetime(df["period_end"], errors="raise")
    df = df.sort_values(
        by=["account_id", "billing_period", "service"],
        ignore_index=True,
    )
    return df


def load_synthetic_pair(
    data_dir: Path,
    include_labels: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience loader for both CSVs inside ``data_dir``."""
    base = Path(data_dir)
    usage_df = load_usage_billing(base / USAGE_BILLING_FILENAME, include_labels=include_labels)
    ent_df = load_entitlements(base / ENTITLEMENTS_FILENAME)
    return usage_df, ent_df