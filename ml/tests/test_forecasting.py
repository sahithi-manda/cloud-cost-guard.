"""Sprint 5 tests for forecasting metrics, splits, baselines, statistical & ML models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.evaluation.forecasting_metrics import (
    chronological_split,
    evaluate_forecast,
    safe_mape,
)
from ml.forecasting.baseline_models import (
    forecast_moving_average,
    forecast_naive,
    forecast_seasonal_naive,
)
from ml.forecasting.cost_forecasting import CANDIDATE_MODELS, run_cost_forecasting_benchmark
from ml.forecasting.regression_models import forecast_ridge_recursive
from ml.forecasting.statistical_models import (
    forecast_holt_winters,
    forecast_sarima,
    forecast_simple_exp_smoothing,
)


def _make_sample_series(num_days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=num_days, freq="D")
    weekly = np.sin(2.0 * np.pi * np.arange(num_days) / 7.0) * 1.5
    trend = np.linspace(10.0, 14.0, num_days)
    noise = rng.normal(0.0, 0.3, num_days)
    return pd.DataFrame(
        {
            "date": dates,
            "account_id": "acct-test",
            "total_cost_usd": np.maximum(0.0, trend + weekly + noise),
        }
    )


def test_chronological_split_preserves_order() -> None:
    df = _make_sample_series(60).sample(frac=1.0, random_state=7)  # shuffled input
    train, test = chronological_split(df, test_size=14)
    assert len(train) == 46
    assert len(test) == 14
    assert train["date"].max() < test["date"].min()


def test_safe_mape_excludes_zeros_instead_of_exploding() -> None:
    y_true = np.array([0.0, 10.0, 20.0])
    y_pred = np.array([1.0, 11.0, 18.0])
    mape_val, excluded = safe_mape(y_true, y_pred)
    assert excluded == 1
    assert mape_val == pytest.approx(10.0)  # mean(10%, 10%)

    metrics = evaluate_forecast(np.array([0.0, np.nan, 10.0]), np.array([0.0, 5.0, 12.0]))
    assert metrics["n_evaluated"] == 2
    assert metrics["mae"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "fn",
    [
        forecast_naive,
        forecast_seasonal_naive,
        forecast_moving_average,
        forecast_simple_exp_smoothing,
        forecast_holt_winters,
        forecast_sarima,
    ],
)
def test_univariate_forecasters_return_valid_bounds(fn) -> None:
    series = _make_sample_series(90)["total_cost_usd"].to_numpy()
    res = fn(series, horizon=14)
    assert len(res.point_forecast) == 14
    assert np.all(np.isfinite(res.point_forecast))
    assert np.all(res.lower_bound >= 0.0)
    assert np.all(res.lower_bound <= res.point_forecast + 1e-9)
    assert np.all(res.point_forecast <= res.upper_bound + 1e-9)


def test_ridge_recursive_returns_valid_forecast() -> None:
    df = _make_sample_series(90)
    res = forecast_ridge_recursive(df, target_col="total_cost_usd", horizon=14)
    assert len(res.point_forecast) == 14
    assert np.all(np.isfinite(res.point_forecast))
    assert np.all(res.lower_bound >= 0.0)


def test_benchmark_evaluates_all_models_and_selects_lowest_mae() -> None:
    df = _make_sample_series(90)
    report, forecast_df, _ = run_cost_forecasting_benchmark(
        df, test_size=14, forecast_horizon=14
    )
    info = report["accounts"]["acct-test"]
    assert len(info["all_models_ranked"]) == len(CANDIDATE_MODELS)
    assert info["selected_model"] == info["all_models_ranked"][0]["model_name"]
    assert len(forecast_df) == 14
    assert (forecast_df["forecast_cost_usd"] >= 0.0).all()