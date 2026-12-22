import numpy as np
import pandas as pd
import pytest

from cloud_cost_guard.models.forecaster import (
    ARIMAForecaster,
    HoltWintersForecaster,
    MovingAverageForecaster,
    RidgeRecursiveForecaster,
    SeasonalNaiveForecaster,
    build_forecast_explanation,
    compute_forecast_feature_attributions,
    despike_training_series,
    evaluate_forecast,
)


def test_arima_forecaster_predicts_weekly_trend_with_confidence_bounds() -> None:
    df = _make_synthetic_daily_series(days=28)
    train_df = df.iloc[:21]
    test_df = df.iloc[21:]

    preds_df = ARIMAForecaster(seasonal_periods=7).fit(train_df).predict(horizon=7)

    assert list(preds_df.columns) == ["date", "predicted_cost_usd", "lower_bound", "upper_bound"]
    assert len(preds_df) == 7
    assert (preds_df["lower_bound"] >= 0.0).all()
    assert (preds_df["lower_bound"] <= preds_df["predicted_cost_usd"]).all()
    assert (preds_df["predicted_cost_usd"] <= preds_df["upper_bound"]).all()

    metrics = evaluate_forecast(test_df["total_cost_usd"], preds_df["predicted_cost_usd"])
    assert metrics.mae < 1.0


def test_arima_forecaster_short_fallback_and_validation() -> None:
    short_df = _make_synthetic_daily_series(days=10)
    preds = ARIMAForecaster(seasonal_periods=7).fit(short_df).predict(horizon=3)
    assert len(preds) == 3

    with pytest.raises(ValueError, match="at least 5 days"):
        ARIMAForecaster().fit(_make_synthetic_daily_series(days=4))

    with pytest.raises(ValueError, match="alpha"):
        ARIMAForecaster(alpha=1.5)

    with pytest.raises(RuntimeError, match="fitted before"):
        ARIMAForecaster().predict(horizon=3)


def test_despike_training_series_caps_weekday_spike_only() -> None:
    df = _make_synthetic_daily_series(days=14)
    original_normal = df.loc[0, "total_cost_usd"]
    df.loc[2, "total_cost_usd"] = 300.0  # Inject extreme weekday spike

    cleaned = despike_training_series(df, z_thresh=3.5)
    assert cleaned.loc[2, "total_cost_usd"] < 100.0
    assert cleaned.loc[0, "total_cost_usd"] == original_normal


def test_ridge_recursive_forecaster_learns_weekly_trend() -> None:
    df = _make_synthetic_daily_series(days=28)
    train_df = df.iloc[:21]
    test_df = df.iloc[21:]

    preds_df = RidgeRecursiveForecaster(alpha=1.0).fit(train_df).predict(horizon=7)

    assert list(preds_df.columns) == ["date", "predicted_cost_usd"]
    assert len(preds_df) == 7
    assert (preds_df["predicted_cost_usd"] >= 0.0).all()

    naive_mean = np.full(len(test_df), train_df["total_cost_usd"].mean())
    baseline_metrics = evaluate_forecast(test_df["total_cost_usd"], naive_mean)

    metrics = evaluate_forecast(test_df["total_cost_usd"], preds_df["predicted_cost_usd"])
    assert metrics.mae < baseline_metrics.mae * 0.5
    assert metrics.mape_pct < 6.0


def test_ridge_recursive_forecaster_validation_errors() -> None:
    with pytest.raises(RuntimeError, match="fitted before"):
        RidgeRecursiveForecaster().predict(horizon=3)

    tiny_df = _make_synthetic_daily_series(days=2)
    with pytest.raises(ValueError, match="at least 3 days"):
        RidgeRecursiveForecaster().fit(tiny_df)


def _make_synthetic_daily_series(days: int = 28) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="D", tz="UTC")
    weekly_pattern = np.array([70.0, 72.0, 71.0, 73.0, 69.0, 50.0, 49.0])
    spend = [weekly_pattern[i % 7] + 0.5 * i for i in range(days)]
    return pd.DataFrame({"date": dates, "total_cost_usd": spend})


def test_seasonal_naive_repeats_weekly_cycle() -> None:
    dates = pd.date_range("2026-01-01", periods=14, freq="D", tz="UTC")
    values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0] * 2
    df = pd.DataFrame({"date": dates, "total_cost_usd": values})

    preds = SeasonalNaiveForecaster(seasonal_periods=7).fit(df).predict(horizon=9)
    assert len(preds) == 9
    assert preds["predicted_cost_usd"].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 10.0, 20.0]


def test_holt_winters_forecasts_clean_weekly_trend_accurately() -> None:
    df = _make_synthetic_daily_series(days=28)
    train_df = df.iloc[:21]
    test_df = df.iloc[21:]

    preds_df = HoltWintersForecaster(seasonal_periods=7).fit(train_df).predict(horizon=7)

    assert list(preds_df.columns) == ["date", "predicted_cost_usd"]
    assert len(preds_df) == 7
    assert (preds_df["predicted_cost_usd"] >= 0.0).all()
    assert preds_df["date"].iloc[0] == train_df["date"].iloc[-1] + pd.Timedelta(days=1)

    metrics = evaluate_forecast(test_df["total_cost_usd"], preds_df["predicted_cost_usd"])
    assert metrics.mae < 1.0


def test_holt_winters_short_series_fallback_and_validation() -> None:
    short_df = _make_synthetic_daily_series(days=10)
    preds = HoltWintersForecaster(seasonal_periods=7).fit(short_df).predict(horizon=3)
    assert len(preds) == 3
    assert (preds["predicted_cost_usd"] >= 0.0).all()

    tiny_df = _make_synthetic_daily_series(days=2)
    with pytest.raises(ValueError, match="at least 3 days"):
        HoltWintersForecaster().fit(tiny_df)


def test_moving_average_forecaster_predicts_trailing_mean() -> None:
    dates = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")
    df = pd.DataFrame({"date": dates, "total_cost_usd": [10.0, 20.0, 30.0, 40.0, 50.0]})
    preds = MovingAverageForecaster(window=3).fit(df).predict(horizon=2)
    assert preds["predicted_cost_usd"].tolist() == [40.0, 40.0]


def test_compute_forecast_feature_attributions_and_explanation() -> None:
    df = _make_synthetic_daily_series(days=28)
    preds_df = ARIMAForecaster(seasonal_periods=7).fit(df.iloc[:21]).predict(horizon=7)
    attributions = compute_forecast_feature_attributions(df.iloc[:21])
    assert len(attributions) == 7
    assert abs(attributions[0]["standardized_coefficient"]) >= abs(
        attributions[-1]["standardized_coefficient"]
    )
    explanation = build_forecast_explanation(df.iloc[:21], preds_df, "arima", attributions)
    assert "Top statistical drivers:" in explanation
    assert "not causal proof" in explanation