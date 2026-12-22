"""Regularized lag-feature regression forecaster (Sprint 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation.forecasting_metrics import ForecastResult
from ml.forecasting.baseline_models import _build_interval

FEATURE_COLS: list[str] = [
    "lag_1",
    "lag_7",
    "roll_mean_7",
    "roll_std_7",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "day_of_month",
]


def _make_feature_row(history: list[float], target_date: pd.Timestamp) -> dict[str, float]:
    """Build strictly past-only features for ``target_date`` using ``history``."""
    lag_1 = history[-1]
    lag_7 = history[-7] if len(history) >= 7 else history[0]
    window = history[-7:] if len(history) >= 7 else history
    dow = target_date.dayofweek
    angle = 2.0 * np.pi * dow / 7.0

    return {
        "lag_1": float(lag_1),
        "lag_7": float(lag_7),
        "roll_mean_7": float(np.mean(window)),
        "roll_std_7": float(np.std(window)) if len(window) > 1 else 0.0,
        "dow_sin": float(np.sin(angle)),
        "dow_cos": float(np.cos(angle)),
        "is_weekend": float(1.0 if dow >= 5 else 0.0),
        "day_of_month": float(target_date.day),
    }


def forecast_ridge_recursive(
    train_df: pd.DataFrame,
    target_col: str,
    horizon: int,
    date_col: str = "date",
    alpha: float = 1.0,
) -> ForecastResult:
    """Fit Ridge regression on training history and forecast recursively.

    Preprocessing (imputer + scaler) is fit strictly inside ``Pipeline`` on
    training rows only — zero validation/test leakage.
    """
    if horizon <= 0:
        raise ValueError("horizon must be > 0.")

    ordered = train_df[[date_col, target_col]].copy()
    ordered[date_col] = pd.to_datetime(ordered[date_col])
    ordered = ordered.sort_values(date_col).dropna(subset=[target_col]).reset_index(drop=True)

    if len(ordered) < 10:
        raise ValueError(f"Need at least 10 finite training rows for Ridge, got {len(ordered)}.")

    values = ordered[target_col].astype(float).tolist()
    dates = ordered[date_col].tolist()

    rows: list[dict[str, float]] = []
    targets: list[float] = []
    for idx in range(7, len(values)):
        rows.append(_make_feature_row(values[:idx], dates[idx]))
        targets.append(values[idx])

    X_train = pd.DataFrame(rows, columns=FEATURE_COLS)
    y_train = np.asarray(targets, dtype=float)

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )
    pipeline.fit(X_train, y_train)

    train_preds = pipeline.predict(X_train)
    resid_std = float(np.std(y_train - train_preds))

    history = list(values)
    last_date = dates[-1]
    preds: list[float] = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        feat_row = pd.DataFrame([_make_feature_row(history, next_date)], columns=FEATURE_COLS)
        pred = max(0.0, float(pipeline.predict(feat_row)[0]))
        preds.append(pred)
        history.append(pred)

    point = np.asarray(preds, dtype=float)
    lower, upper = _build_interval(point, resid_std, grow_with_horizon=True)
    return ForecastResult("ridge_lag_regression", point, lower, upper)