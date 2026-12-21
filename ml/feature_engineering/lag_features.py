"""Leak-free grouped lag features for time-series modeling (Sprint 4)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    target_cols: Sequence[str],
    lags: Sequence[int] = (1, 7, 14),
    date_col: str = "date",
) -> pd.DataFrame:
    """Create past lag columns (``{col}_lag_{k}``) sorted chronologically per group.

    Args:
        df: Input DataFrame.
        group_cols: Columns defining an independent time series
            (e.g., ``["account_id", "service", "resource_id"]``).
        target_cols: Numeric columns to lag (e.g., ``["usage_amount", "cost_usd"]``).
        lags: Positive integer lag offsets in days.
        date_col: Timestamp column used for chronological sorting.

    Raises:
        ValueError: If any lag is <= 0.
    """
    if any(lag <= 0 for lag in lags):
        raise ValueError(f"All lags must be positive integers, got {lags}.")

    sort_cols = list(group_cols) + [date_col]
    out = df.copy().sort_values(sort_cols, ignore_index=True)

    grouped = out.groupby(list(group_cols), sort=False)
    for col in target_cols:
        for lag in lags:
            out[f"{col}_lag_{lag}"] = grouped[col].shift(lag)

    return out