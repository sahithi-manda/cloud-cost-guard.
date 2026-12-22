"""Forecasting evaluation metrics and chronological splitting utilities (Sprint 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForecastResult:
    """Standardized forecast output returned by every forecasting model."""

    model_name: str
    point_forecast: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray


def chronological_split(
    series_df: pd.DataFrame,
    test_size: int = 30,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time series chronologically into ``(train_df, test_df)``."""
    if test_size <= 0:
        raise ValueError(f"test_size must be > 0, got {test_size}.")
    ordered = series_df.sort_values(date_col, ignore_index=True)
    if len(ordered) <= test_size:
        raise ValueError(
            f"Series length ({len(ordered)}) must exceed test_size ({test_size})."
        )
    split_idx = len(ordered) - test_size
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error (same unit as target, e.g., USD/day)."""
    yt, yp = _validate_arrays(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error (penalizes large spike errors more heavily)."""
    yt, yp = _validate_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Symmetric MAPE (%) — bounded in [0, 200], safer than MAPE near zero."""
    yt, yp = _validate_arrays(y_true, y_pred)
    denom = np.abs(yt) + np.abs(yp)
    valid = denom > 0
    if not np.any(valid):
        return None
    return float(np.mean(200.0 * np.abs(yt[valid] - yp[valid]) / denom[valid]))


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float | None, int]:
    """MAPE (%) excluding zero-actual rows to avoid division-by-zero blow-ups."""
    yt, yp = _validate_arrays(y_true, y_pred)
    nonzero = np.abs(yt) > 1e-9
    excluded = int(np.sum(~nonzero))
    if not np.any(nonzero):
        return None, excluded
    pct_err = np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero]) * 100.0
    return float(np.mean(pct_err)), excluded


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute MAE, RMSE, sMAPE, and safe zero-excluded MAPE on observed values."""
    yt, yp = _validate_arrays(y_true, y_pred)
    valid_mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(valid_mask):
        raise ValueError("No finite actual/predicted pairs available for evaluation.")

    yt_v = yt[valid_mask]
    yp_v = yp[valid_mask]
    mape_val, excluded_zeros = safe_mape(yt_v, yp_v)
    smape_val = smape(yt_v, yp_v)

    return {
        "n_evaluated": int(len(yt_v)),
        "mae": round(mae(yt_v, yp_v), 4),
        "rmse": round(rmse(yt_v, yp_v), 4),
        "smape_pct": None if smape_val is None else round(smape_val, 2),
        "mape_nonzero_pct": None if mape_val is None else round(mape_val, 2),
        "mape_zero_actuals_excluded": excluded_zeros,
    }


def _validate_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    return yt, yp