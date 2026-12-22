"""Statistical anomaly detectors: Z-score, IQR, and past-only Rolling Z-score (Sprint 7)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def detect_zscore_anomalies(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    value_col: str,
    threshold: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """Flag points where ``|x - mean| / std > threshold`` within each group.

    Returns:
        Tuple of ``(is_anomaly_flag, abs_zscore)`` aligned to ``df.index``.
    """
    if threshold <= 0:
        raise ValueError("threshold must be > 0.")

    mean = df.groupby(list(group_cols), sort=False)[value_col].transform("mean")
    std = df.groupby(list(group_cols), sort=False)[value_col].transform("std")

    scores = pd.Series(0.0, index=df.index, dtype=float)
    valid = df[value_col].notna() & std.notna() & (std > 1e-9)
    scores.loc[valid] = ((df.loc[valid, value_col] - mean.loc[valid]).abs() / std.loc[valid])
    flags = valid & (scores > threshold)
    return flags.astype(bool), scores.round(4)


def detect_iqr_anomalies(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    value_col: str,
    factor: float = 1.5,
) -> tuple[pd.Series, pd.Series]:
    """Flag points outside ``[Q1 - factor*IQR, Q3 + factor*IQR]`` within each group.

    More robust to extreme outliers than Z-score because quartiles aren't skewed
    by a single massive spike.
    """
    if factor <= 0:
        raise ValueError("factor must be > 0.")

    q1 = df.groupby(list(group_cols), sort=False)[value_col].transform(
        lambda s: s.quantile(0.25)
    )
    q3 = df.groupby(list(group_cols), sort=False)[value_col].transform(
        lambda s: s.quantile(0.75)
    )
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr

    scores = pd.Series(0.0, index=df.index, dtype=float)
    valid = df[value_col].notna() & iqr.notna() & (iqr > 1e-9)
    dist = np.maximum(lower - df[value_col], df[value_col] - upper).clip(lower=0.0)
    scores.loc[valid] = dist.loc[valid] / iqr.loc[valid]
    flags = valid & ((df[value_col] < lower) | (df[value_col] > upper))
    return flags.astype(bool), scores.round(4)


def detect_rolling_zscore_anomalies(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    value_col: str,
    window: int = 14,
    threshold: float = 3.0,
    date_col: str = "date",
) -> tuple[pd.Series, pd.Series]:
    """Flag points deviating from strictly PAST rolling window (zero leakage!).

    Uses ``shift(1)`` before ``rolling(window)`` so day ``t`` is judged strictly
    against ``[t - window, ..., t - 1]``.
    """
    if window < 3:
        raise ValueError("window must be >= 3.")
    if threshold <= 0:
        raise ValueError("threshold must be > 0.")

    ordered = df.sort_values(list(group_cols) + [date_col])
    shifted = ordered.groupby(list(group_cols), sort=False)[value_col].shift(1)
    grp_keys = [ordered[g] for g in group_cols]

    roll_mean = shifted.groupby(grp_keys, sort=False).transform(
        lambda s: s.rolling(window, min_periods=5).mean()
    )
    roll_std = shifted.groupby(grp_keys, sort=False).transform(
        lambda s: s.rolling(window, min_periods=5).std()
    )

    scores = pd.Series(0.0, index=ordered.index, dtype=float)
    valid = ordered[value_col].notna() & roll_mean.notna() & roll_std.notna() & (roll_std > 1e-9)
    scores.loc[valid] = (
        (ordered.loc[valid, value_col] - roll_mean.loc[valid]).abs() / roll_std.loc[valid]
    )
    flags = valid & (scores > threshold)

    # Align back to caller's original index order
    return flags.reindex(df.index).fillna(False).astype(bool), scores.reindex(df.index).fillna(0.0).round(4)