"""Data cleaning and type normalization for Cloud Cost Guard (Sprint 3)."""

from __future__ import annotations

import pandas as pd

from ml.config.constants import SERVICE_METADATA, SUPPORTED_SERVICES
from ml.data_generation.schema import (
    ENTITLEMENTS_PRIMARY_KEY,
    USAGE_BILLING_PRIMARY_KEY,
)


def _to_bool_series(series: pd.Series) -> pd.Series:
    """Safely convert boolean or string boolean columns to strict bool dtype."""
    if pd.api.types.is_bool_dtype(series):
        return series
    mapped = series.astype(str).str.strip().str.lower().map(
        {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    )
    if mapped.isna().any():
        bad = series[mapped.isna()].unique()[:5].tolist()
        raise ValueError(f"Cannot convert values to bool: {bad}")
    return mapped.astype(bool)


def clean_usage_billing(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean, normalize, deduplicate, and validate a usage/billing DataFrame.

    When duplicate ``(date, account_id, service, resource_id)`` keys occur,
    finalized rows (``is_billing_delayed=False``) are kept over delayed rows.

    Returns:
        Tuple of ``(cleaned_df, cleaning_stats)``.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # 1. Strip whitespace in string identifier columns
    str_cols = ("account_id", "region", "service", "resource_id", "usage_type", "usage_unit", "metric_type", "currency")
    for col in str_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()
    cleaned["currency"] = cleaned["currency"].str.upper()

    # 2. Enforce strict timestamp, numeric, and boolean dtypes
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="raise")
    cleaned["billing_period"] = cleaned["date"].dt.strftime("%Y-%m")
    cleaned["usage_amount"] = pd.to_numeric(cleaned["usage_amount"], errors="raise")
    cleaned["cost_usd"] = pd.to_numeric(cleaned["cost_usd"], errors="raise")
    cleaned["avg_cpu_utilization"] = pd.to_numeric(
        cleaned["avg_cpu_utilization"], errors="raise"
    )
    cleaned["is_billing_delayed"] = _to_bool_series(cleaned["is_billing_delayed"])
    if "is_anomaly" in cleaned.columns:
        cleaned["is_anomaly"] = _to_bool_series(cleaned["is_anomaly"])

    # 3. Validate domain invariants (fail fast instead of silently corrupting)
    bad_services = sorted(set(cleaned["service"].unique()) - set(SUPPORTED_SERVICES))
    if bad_services:
        raise ValueError(f"Unsupported services found during cleaning: {bad_services}")

    for service, meta in SERVICE_METADATA.items():
        svc_rows = cleaned[cleaned["service"] == service]
        if svc_rows.empty:
            continue
        if not (svc_rows["usage_unit"] == meta["usage_unit"]).all():
            raise ValueError(
                f"Unit mismatch for service '{service}': expected '{meta['usage_unit']}'."
            )

    if (cleaned["usage_amount"] < 0).any():
        raise ValueError("usage_amount cannot contain negative values.")
    if (cleaned["cost_usd"].dropna() < 0).any():
        raise ValueError("cost_usd cannot contain negative values.")

    # 4. Deduplicate: sort so finalized (False) comes AFTER delayed (True), then keep="last"
    cleaned = cleaned.sort_values(
        by=["date", "account_id", "service", "resource_id", "is_billing_delayed"],
        ascending=[True, True, True, True, False],
    )
    cleaned = cleaned.drop_duplicates(
        subset=list(USAGE_BILLING_PRIMARY_KEY),
        keep="last",
    )
    duplicates_removed = initial_rows - len(cleaned)

    cleaned = cleaned.sort_values(
        by=["date", "account_id", "service", "resource_id"],
        ignore_index=True,
    )

    stats = {
        "initial_rows": int(initial_rows),
        "duplicates_removed": int(duplicates_removed),
        "final_rows": int(len(cleaned)),
    }
    return cleaned, stats


def clean_entitlements(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean, normalize, and deduplicate a free-tier entitlements DataFrame."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    for col in ("account_id", "billing_period", "service", "usage_unit", "free_tier_type"):
        cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned["free_tier_applicable"] = _to_bool_series(cleaned["free_tier_applicable"])
    cleaned["monthly_free_limit"] = pd.to_numeric(
        cleaned["monthly_free_limit"], errors="raise"
    )
    cleaned["period_start"] = pd.to_datetime(cleaned["period_start"], errors="raise")
    cleaned["period_end"] = pd.to_datetime(cleaned["period_end"], errors="raise")

    cleaned = cleaned.drop_duplicates(
        subset=list(ENTITLEMENTS_PRIMARY_KEY),
        keep="last",
    )
    cleaned = cleaned.sort_values(
        by=["account_id", "billing_period", "service"],
        ignore_index=True,
    )

    stats = {
        "initial_rows": int(initial_rows),
        "duplicates_removed": int(initial_rows - len(cleaned)),
        "final_rows": int(len(cleaned)),
    }
    return cleaned, stats