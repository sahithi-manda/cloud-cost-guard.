"""Strictly past-only rolling statistics to prevent data leakage (Sprint 4)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def add_rolling_features(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    target_cols: Sequence[str],
    windows: Sequence[int] = (7, 14, 28),
    date_col: str = "date",
) -> pd.DataFrame:
    """Add lagged rolling mean and std features (``shift(1)`` before ``rolling``).

    For day ``t`` and window ``w``, statistics are computed strictly from days
    ``[t - w, ..., t - 1]`` — never including day ``t`` or any future day.

    Args:
        df: Input DataFrame.
        group_cols: Independent series key columns.
        target_cols: Numeric columns to summarize.
        windows: Positive rolling window sizes in days.
        date_col: Timestamp column used for chronological sorting.

    Raises:
        ValueError: If any window size is <= 1.
    """
    if any(w <= 1 for w in windows):
        raise ValueError(f"All rolling windows must be > 1, got {windows}.")

    sort_cols = list(group_cols) + [date_col]
    out = df.copy().sort_values(sort_cols, ignore_index=True)

    for col in target_cols:
        # Shift by 1 within each group FIRST so day `t` never sees itself!
        shifted = out.groupby(list(group_cols), sort=False)[col].shift(1)
        for window in windows:
            min_periods = max(2, min(3, window))
            out[f"{col}_roll_mean_{window}"] = shifted.groupby(
                [out[g] for g in group_cols], sort=False
            ).transform(lambda s, w=window, mp=min_periods: s.rolling(w, min_periods=mp).mean())
            out[f"{col}_roll_std_{window}"] = shifted.groupby(
                [out[g] for g in group_cols], sort=False
            ).transform(lambda s, w=window, mp=min_periods: s.rolling(w, min_periods=mp).std())

    return out