"""Simple baseline time-series forecasters (Sprint 5)."""

from __future__ import annotations

import numpy as np

from ml.evaluation.forecasting_metrics import ForecastResult

Z_95: float = 1.96


def _clean_series(values: np.ndarray) -> np.ndarray:
    """Convert to 1D finite float array (drops NaNs from delayed billing days)."""
    arr = np.asarray(values, dtype=float).ravel()
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        raise ValueError("Cannot fit baseline forecaster on an empty/all-NaN series.")
    return finite


def _build_interval(
    point: np.ndarray,
    residual_std: float,
    grow_with_horizon: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clipped non-negative approximate 95% prediction intervals."""
    horizon = len(point)
    scale = np.sqrt(np.arange(1, horizon + 1, dtype=float)) if grow_with_horizon else np.ones(horizon)
    margin = Z_95 * residual_std * scale
    lower = np.maximum(0.0, point - margin)
    upper = np.maximum(lower, point + margin)
    return lower, upper


def forecast_naive(train_values: np.ndarray, horizon: int) -> ForecastResult:
    """Repeat the last observed training value across the forecast horizon."""
    if horizon <= 0:
        raise ValueError("horizon must be > 0.")
    y = _clean_series(train_values)
    point = np.full(horizon, fill_value=max(0.0, float(y[-1])), dtype=float)
    diffs = np.diff(y) if len(y) > 1 else np.array([0.0])
    residual_std = float(np.std(diffs))
    lower, upper = _build_interval(point, residual_std, grow_with_horizon=True)
    return ForecastResult("naive_last_value", point, lower, upper)


def forecast_seasonal_naive(
    train_values: np.ndarray,
    horizon: int,
    season_length: int = 7,
) -> ForecastResult:
    """Repeat the last full seasonal cycle (default: 7-day weekly pattern)."""
    if horizon <= 0:
        raise ValueError("horizon must be > 0.")
    if season_length <= 0:
        raise ValueError("season_length must be > 0.")
    y = _clean_series(train_values)
    cycle = y[-season_length:] if len(y) >= season_length else y
    repeats = int(np.ceil(horizon / len(cycle)))
    point = np.maximum(0.0, np.tile(cycle, repeats)[:horizon])

    if len(y) > season_length:
        seasonal_diffs = y[season_length:] - y[:-season_length]
        residual_std = float(np.std(seasonal_diffs))
    else:
        residual_std = float(np.std(y)) if len(y) > 1 else 0.0

    lower, upper = _build_interval(point, residual_std, grow_with_horizon=False)
    return ForecastResult(f"seasonal_naive_{season_length}d", point, lower, upper)


def forecast_moving_average(
    train_values: np.ndarray,
    horizon: int,
    window: int = 7,
) -> ForecastResult:
    """Forecast the mean of the last ``window`` observed training values."""
    if horizon <= 0:
        raise ValueError("horizon must be > 0.")
    if window <= 0:
        raise ValueError("window must be > 0.")
    y = _clean_series(train_values)
    tail = y[-window:] if len(y) >= window else y
    mean_val = max(0.0, float(np.mean(tail)))
    point = np.full(horizon, fill_value=mean_val, dtype=float)
    residual_std = float(np.std(tail)) if len(tail) > 1 else 0.0
    lower, upper = _build_interval(point, residual_std, grow_with_horizon=False)
    return ForecastResult(f"moving_average_{window}d", point, lower, upper)