"""Classical statistical time-series forecasting models (Sprint 5)."""

from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ml.evaluation.forecasting_metrics import ForecastResult
from ml.forecasting.baseline_models import Z_95, _build_interval, _clean_series


def _constant_result(name: str, value: float, horizon: int) -> ForecastResult:
    """Fallback result for perfectly constant series."""
    safe_val = max(0.0, float(value))
    point = np.full(horizon, safe_val, dtype=float)
    return ForecastResult(name, point, point.copy(), point.copy())


def forecast_simple_exp_smoothing(
    train_values: np.ndarray,
    horizon: int,
) -> ForecastResult:
    """Simple Exponential Smoothing (good for level series with no strong trend)."""
    if horizon <= 0:
        raise ValueError("horizon must be > 0.")
    y = _clean_series(train_values)
    if np.std(y) < 1e-9:
        return _constant_result("simple_exp_smoothing", float(y[-1]), horizon)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        fitted = SimpleExpSmoothing(y, initialization_method="estimated").fit(optimized=True)

    point = np.maximum(0.0, np.asarray(fitted.forecast(horizon), dtype=float))
    resid_std = float(np.std(np.asarray(fitted.resid, dtype=float)))
    lower, upper = _build_interval(point, resid_std, grow_with_horizon=True)
    return ForecastResult("simple_exp_smoothing", point, lower, upper)


def forecast_holt_winters(
    train_values: np.ndarray,
    horizon: int,
    season_length: int = 7,
) -> ForecastResult:
    """Holt-Winters additive trend + weekly seasonality exponential smoothing."""
    if horizon <= 0:
        raise ValueError("horizon must be > 0.")
    y = _clean_series(train_values)
    if np.std(y) < 1e-9:
        return _constant_result(f"holt_winters_add_{season_length}d", float(y[-1]), horizon)

    use_seasonal = len(y) >= 2 * season_length
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        model = ExponentialSmoothing(
            y,
            trend="add",
            seasonal="add" if use_seasonal else None,
            seasonal_periods=season_length if use_seasonal else None,
            initialization_method="estimated",
        )
        fitted = model.fit(optimized=True)

    point = np.maximum(0.0, np.asarray(fitted.forecast(horizon), dtype=float))
    resid_std = float(np.std(np.asarray(fitted.resid, dtype=float)))
    lower, upper = _build_interval(point, resid_std, grow_with_horizon=False)
    return ForecastResult(f"holt_winters_add_{season_length}d", point, lower, upper)


def forecast_sarima(
    train_values: np.ndarray,
    horizon: int,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 7),
) -> ForecastResult:
    """SARIMAX(p,d,q)(P,D,Q,s) with native statistical 95% confidence intervals."""
    if horizon <= 0:
        raise ValueError("horizon must be > 0.")
    y = _clean_series(train_values)
    if np.std(y) < 1e-9:
        return _constant_result("sarima_111_1007", float(y[-1]), horizon)

    # Disable seasonal term if history is too short
    effective_seasonal = seasonal_order if len(y) >= 3 * seasonal_order[3] else (0, 0, 0, 0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        model = SARIMAX(
            y,
            order=order,
            seasonal_order=effective_seasonal,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False, maxiter=200)

    fc = fitted.get_forecast(steps=horizon)
    point = np.maximum(0.0, np.asarray(fc.predicted_mean, dtype=float))
    conf_int = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
    lower = np.maximum(0.0, np.minimum(point, conf_int[:, 0]))
    upper = np.maximum(point, conf_int[:, 1])

    # Guard against numerical blow-ups on degenerate/short series
    if not (np.all(np.isfinite(point)) and np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        fallback_std = float(np.std(y))
        point = np.full(horizon, max(0.0, float(np.mean(y[-7:]))), dtype=float)
        lower = np.maximum(0.0, point - Z_95 * fallback_std)
        upper = np.maximum(point, point + Z_95 * fallback_std)

    return ForecastResult("sarima_111_1007", point, lower, upper)