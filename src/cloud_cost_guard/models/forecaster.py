from __future__ import annotations
from statsmodels.tsa.arima.model import ARIMA
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from cloud_cost_guard.features.engineer import (
    FORECAST_FEATURE_COLUMNS,
    build_daily_forecast_features,
)


@dataclass(frozen=True)
class ForecastMetrics:
    """Error metrics for evaluating daily spend forecasts."""

    mae: float
    rmse: float
    mape_pct: float


def evaluate_forecast(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> ForecastMetrics:
    """Compute MAE, RMSE, and MAPE (%) between actual and forecasted daily spend."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if len(actual) == 0 or len(actual) != len(pred):
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length")

    mae = float(mean_absolute_error(actual, pred))
    rmse = float(root_mean_squared_error(actual, pred))
    mape = float(np.mean(np.abs((actual - pred) / np.maximum(np.abs(actual), 1e-8))) * 100.0)
    return ForecastMetrics(
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        mape_pct=round(mape, 2),
    )


def _future_dates(last_date: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(last_date)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    return pd.date_range(start=start + pd.Timedelta(days=1), periods=horizon, freq="D")


def despike_training_series(
    daily_df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "total_cost_usd",
    z_thresh: float = 3.5,
) -> pd.DataFrame:
    """Cap extreme anomalies inside training data using groupwise (weekday/weekend) MAD."""
    if daily_df.empty:
        raise ValueError("Cannot despike an empty DataFrame")

    out = daily_df.copy()
    dates = pd.to_datetime(out[date_col], utc=True)
    is_weekend = dates.dt.day_of_week >= 5

    for weekend_flag in (False, True):
        mask = is_weekend == weekend_flag
        if not mask.any():
            continue
        vals = out.loc[mask, target_col].to_numpy(dtype=float)
        median = float(np.median(vals))
        mad = float(np.median(np.abs(vals - median)))
        if mad <= 1e-6:
            continue
        modified_z = 0.6745 * np.abs(vals - median) / mad
        cleaned_vals = np.where(modified_z > z_thresh, median, vals)
        out.loc[mask, target_col] = np.round(cleaned_vals, 4)

    return out


class SeasonalNaiveForecaster:
    """Baseline forecaster repeating the most recent seasonal cycle."""

    def __init__(self, seasonal_periods: int = 7) -> None:
        if seasonal_periods < 1:
            raise ValueError("seasonal_periods must be >= 1")
        self.seasonal_periods = seasonal_periods
        self._tail: np.ndarray | None = None
        self._last_date: pd.Timestamp | None = None

    def fit(
        self,
        daily_df: pd.DataFrame,
        date_col: str = "date",
        target_col: str = "total_cost_usd",
    ) -> SeasonalNaiveForecaster:
        if daily_df.empty:
            raise ValueError("Cannot fit on an empty DataFrame")
        ordered = daily_df.sort_values(date_col).reset_index(drop=True)
        values = ordered[target_col].to_numpy(dtype=float)

        window = min(len(values), self.seasonal_periods)
        self._tail = values[-window:]
        self._last_date = pd.to_datetime(ordered[date_col].iloc[-1], utc=True)
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        if self._tail is None or self._last_date is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        preds = np.array(
            [self._tail[i % len(self._tail)] for i in range(horizon)],
            dtype=float,
        )
        return pd.DataFrame(
            {
                "date": _future_dates(self._last_date, horizon),
                "predicted_cost_usd": np.round(np.clip(preds, 0.0, None), 4),
            }
        )


class MovingAverageForecaster:
    """Baseline forecaster predicting future spend as the trailing window mean."""

    def __init__(self, window: int = 7) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._moving_avg: float | None = None
        self._last_date: pd.Timestamp | None = None

    def fit(
        self,
        daily_df: pd.DataFrame,
        date_col: str = "date",
        target_col: str = "total_cost_usd",
    ) -> MovingAverageForecaster:
        if daily_df.empty:
            raise ValueError("Cannot fit on an empty DataFrame")
        ordered = daily_df.sort_values(date_col).reset_index(drop=True)
        values = ordered[target_col].to_numpy(dtype=float)

        self._moving_avg = float(np.mean(values[-min(len(values), self.window) :]))
        self._last_date = pd.to_datetime(ordered[date_col].iloc[-1], utc=True)
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        if self._moving_avg is None or self._last_date is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        preds = np.full(horizon, max(0.0, self._moving_avg), dtype=float)
        return pd.DataFrame(
            {
                "date": _future_dates(self._last_date, horizon),
                "predicted_cost_usd": np.round(preds, 4),
            }
        )


class HoltWintersForecaster:
    """Additive Holt-Winters exponential smoothing forecaster for daily cloud spend."""

    def __init__(self, seasonal_periods: int = 7) -> None:
        self.seasonal_periods = seasonal_periods
        self._fitted_model = None
        self._last_date: pd.Timestamp | None = None

    def fit(
        self,
        daily_df: pd.DataFrame,
        date_col: str = "date",
        target_col: str = "total_cost_usd",
    ) -> HoltWintersForecaster:
        if len(daily_df) < 3:
            raise ValueError("Need at least 3 days of history to fit Holt-Winters")

        ordered = daily_df.sort_values(date_col).reset_index(drop=True)
        series = ordered[target_col].to_numpy(dtype=float)
        self._last_date = pd.to_datetime(ordered[date_col].iloc[-1], utc=True)

        use_seasonal = len(series) >= 2 * self.seasonal_periods
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add" if use_seasonal else None,
            seasonal_periods=self.seasonal_periods if use_seasonal else None,
            initialization_method="estimated",
        )
        self._fitted_model = model.fit(optimized=True)
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        if self._fitted_model is None or self._last_date is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        raw_preds = self._fitted_model.forecast(steps=horizon)
        return pd.DataFrame(
            {
                "date": _future_dates(self._last_date, horizon),
                "predicted_cost_usd": np.round(np.clip(raw_preds, 0.0, None), 4),
            }
        )


class RidgeRecursiveForecaster:
    """Scikit-learn Ridge regression forecaster using recursive multi-step lag updates."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self._pipeline: Pipeline | None = None
        self._history: list[float] = []
        self._last_date: pd.Timestamp | None = None
        self._n_train_days: int = 0

    def fit(
        self,
        daily_df: pd.DataFrame,
        date_col: str = "date",
        target_col: str = "total_cost_usd",
    ) -> RidgeRecursiveForecaster:
        if len(daily_df) < 3:
            raise ValueError("Need at least 3 days of history to fit Ridge forecaster")

        ordered = daily_df.sort_values(date_col).reset_index(drop=True)
        if date_col != "date" or target_col != "total_cost_usd":
            ordered = ordered.rename(columns={date_col: "date", target_col: "total_cost_usd"})

        feat_df = build_daily_forecast_features(ordered)
        X_train = feat_df[list(FORECAST_FEATURE_COLUMNS)]
        y_train = feat_df["total_cost_usd"].to_numpy(dtype=float)

        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.alpha)),
            ]
        )
        self._pipeline.fit(X_train, y_train)

        self._history = ordered["total_cost_usd"].to_numpy(dtype=float).tolist()
        self._last_date = pd.to_datetime(ordered["date"].iloc[-1], utc=True)
        self._n_train_days = len(ordered)
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        if self._pipeline is None or self._last_date is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        future_dates = _future_dates(self._last_date, horizon)
        history = list(self._history)
        preds: list[float] = []

        for step, next_date in enumerate(future_dates):
            dow = float(next_date.day_of_week)
            row = {
                "day_index": self._n_train_days + step,
                "dow_sin": round(float(np.sin(2.0 * np.pi * dow / 7.0)), 6),
                "dow_cos": round(float(np.cos(2.0 * np.pi * dow / 7.0)), 6),
                "is_weekend": int(next_date.day_of_week >= 5),
                "spend_lag_1d": history[-1],
                "spend_roll_mean_3d": float(np.mean(history[-3:])),
                "spend_roll_mean_7d": float(np.mean(history[-7:])),
            }
            X_step = pd.DataFrame([row], columns=list(FORECAST_FEATURE_COLUMNS))
            y_hat = max(0.0, float(self._pipeline.predict(X_step)[0]))
            preds.append(round(y_hat, 4))
            history.append(y_hat)

        return pd.DataFrame({"date": future_dates, "predicted_cost_usd": preds})
class ARIMAForecaster:
    """Seasonal ARIMA forecaster producing point predictions and confidence intervals."""

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 1, 1),
        seasonal_periods: int = 7,
        alpha: float = 0.05,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be strictly between 0 and 1")
        self.order = order
        self.seasonal_periods = seasonal_periods
        self.alpha = alpha
        self._fitted_model = None
        self._last_date: pd.Timestamp | None = None

    def fit(
        self,
        daily_df: pd.DataFrame,
        date_col: str = "date",
        target_col: str = "total_cost_usd",
    ) -> ARIMAForecaster:
        if len(daily_df) < 5:
            raise ValueError("Need at least 5 days of history to fit ARIMA")

        ordered = daily_df.sort_values(date_col).reset_index(drop=True)
        series = ordered[target_col].to_numpy(dtype=float)
        self._last_date = pd.to_datetime(ordered[date_col].iloc[-1], utc=True)

        use_seasonal = len(series) >= 2 * self.seasonal_periods
        seasonal_order = (1, 0, 0, self.seasonal_periods) if use_seasonal else (0, 0, 0, 0)

        model = ARIMA(
            series,
            order=self.order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._fitted_model = model.fit()
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        if self._fitted_model is None or self._last_date is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        summary = self._fitted_model.get_forecast(steps=horizon).summary_frame(alpha=self.alpha)
        preds = np.round(np.clip(summary["mean"].to_numpy(dtype=float), 0.0, None), 4)
        lower = np.round(np.clip(summary["mean_ci_lower"].to_numpy(dtype=float), 0.0, None), 4)
        upper = np.round(np.clip(summary["mean_ci_upper"].to_numpy(dtype=float), 0.0, None), 4)

        return pd.DataFrame(
            {
                "date": _future_dates(self._last_date, horizon),
                "predicted_cost_usd": preds,
                "lower_bound": lower,
                "upper_bound": upper,
            }
        )


def compute_forecast_feature_attributions(
    daily_df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "total_cost_usd",
    alpha: float = 1.0,
) -> list[dict[str, Any]]:
    """Compute standardized Ridge coefficients ranking lag and calendar forecast drivers."""
    if len(daily_df) < 3:
        return []
    ridge_model = RidgeRecursiveForecaster(alpha=alpha).fit(
        daily_df, date_col=date_col, target_col=target_col
    )
    assert ridge_model._pipeline is not None
    coefs = ridge_model._pipeline.named_steps["ridge"].coef_
    ranked = sorted(
        zip(FORECAST_FEATURE_COLUMNS, coefs),
        key=lambda pair: abs(float(pair[1])),
        reverse=True,
    )
    return [
        {
            "feature": name,
            "standardized_coefficient": round(float(val), 4),
            "direction": "increases_forecast" if val >= 0 else "decreases_forecast",
        }
        for name, val in ranked
    ]


def build_forecast_explanation(
    history_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    model_name: str,
    top_attributions: list[dict[str, Any]] | None = None,
    target_col: str = "total_cost_usd",
) -> str:
    """Summarize projected spend vs recent baseline along with top statistical drivers."""
    horizon = len(preds_df)
    proj_total = float(preds_df["predicted_cost_usd"].sum()) if horizon else 0.0
    recent = history_df[target_col].tail(max(horizon, 1)).to_numpy(dtype=float)
    recent_total = float(np.sum(recent))

    if recent_total > 1e-6:
        delta_pct = ((proj_total - recent_total) / recent_total) * 100.0
        comparison = f"({delta_pct:+.1f}% vs. previous {len(recent)}d total of ${recent_total:.2f})"
    else:
        comparison = f"(previous {len(recent)}d total was ${recent_total:.2f})"

    drivers = ", ".join(item["feature"] for item in (top_attributions or [])[:3])
    driver_note = f" Top statistical drivers: {drivers}." if drivers else ""
    return (
        f"{model_name} projects ${proj_total:.2f} over the next {horizon} day(s) "
        f"{comparison}.{driver_note} Reflects statistical association, not causal proof."
    )

if __name__ == "__main__":
    from cloud_cost_guard.data.preprocess import chronological_split

    daily_df = pd.read_csv("data/processed/daily_spend.csv")
    daily_df["date"] = pd.to_datetime(daily_df["date"], utc=True)

    train_df, test_df = chronological_split(daily_df, train_ratio=0.8, time_col="date")
    clean_train_df = despike_training_series(train_df)
    horizon = len(test_df)
    y_test = test_df["total_cost_usd"]
    
    models = {
        "Seasonal Naive (raw)": SeasonalNaiveForecaster(7).fit(train_df),
        "Holt-Winters (raw)": HoltWintersForecaster(7).fit(train_df),
        "Holt-Winters (despiked)": HoltWintersForecaster(7).fit(clean_train_df),
        "Ridge Recursive (despiked)": RidgeRecursiveForecaster(alpha=1.0).fit(clean_train_df),
        "ARIMA (despiked)": ARIMAForecaster(seasonal_periods=7).fit(clean_train_df),
    }

    print(f"Train days: {len(train_df)} | Holdout test days: {horizon}")
    for name, model in models.items():
        preds = model.predict(horizon)["predicted_cost_usd"]
        print(f"{name:28s} -> {evaluate_forecast(y_test, preds)}")

    print("\nARIMA 95% Forecast Interval:")
    print(models["ARIMA (despiked)"].predict(horizon).to_string(index=False))