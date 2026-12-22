"""Unit-safe service-level usage forecasting (Sprint 6).

Usage (from repository root):
    python -m ml.forecasting.usage_forecasting
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.evaluation.forecasting_metrics import (
    ForecastResult,
    chronological_split,
    evaluate_forecast,
)
from ml.forecasting.baseline_models import (
    forecast_moving_average,
    forecast_naive,
    forecast_seasonal_naive,
)
from ml.forecasting.statistical_models import forecast_holt_winters
from ml.preprocessing.data_transformer import aggregate_daily_service_usage
from ml.preprocessing.preprocessing_pipeline import PROCESSED_USAGE_FILENAME
from ml.utils.logger import get_logger

USAGE_FORECAST_METRICS_FILENAME = "usage_forecast_metrics.json"
USAGE_FORECAST_OUTPUT_FILENAME = "usage_forecasts_30d.csv"

USAGE_CANDIDATE_MODELS: tuple[str, ...] = (
    "naive_last_value",
    "seasonal_naive_7d",
    "moving_average_7d",
    "holt_winters_add_7d",
)


def _run_usage_model(model_name: str, values: np.ndarray, horizon: int) -> ForecastResult:
    """Run a univariate forecaster for a single service's usage series."""
    if model_name == "naive_last_value":
        return forecast_naive(values, horizon)
    if model_name == "seasonal_naive_7d":
        return forecast_seasonal_naive(values, horizon, season_length=7)
    if model_name == "moving_average_7d":
        return forecast_moving_average(values, horizon, window=7)
    if model_name == "holt_winters_add_7d":
        return forecast_holt_winters(values, horizon, season_length=7)
    raise ValueError(f"Unknown usage model: {model_name}")


def run_usage_forecasting(
    processed_usage_df: pd.DataFrame,
    test_size: int = 30,
    forecast_horizon: int = 30,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Forecast daily consumption per ``(account_id, service)`` in native units."""
    svc_daily = aggregate_daily_service_usage(processed_usage_df)

    report: dict[str, Any] = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "test_size_days": test_size,
        "forecast_horizon_days": forecast_horizon,
        "series": {},
    }
    forecast_rows: list[dict[str, Any]] = []

    group_cols = ["account_id", "service", "usage_unit", "metric_type"]
    for (account_id, service, usage_unit, metric_type), grp in svc_daily.groupby(
        group_cols, sort=True
    ):
        grp = grp.sort_values("date", ignore_index=True)
        train_df, test_df = chronological_split(grp, test_size=test_size)

        y_train = train_df["usage_amount"].to_numpy(dtype=float)
        y_test = test_df["usage_amount"].to_numpy(dtype=float)

        scores: list[dict[str, Any]] = []
        for model_name in USAGE_CANDIDATE_MODELS:
            fc = _run_usage_model(model_name, y_train, horizon=len(test_df))
            metrics = evaluate_forecast(y_test, fc.point_forecast)
            scores.append({"model_name": model_name, **metrics})

        ranked = sorted(scores, key=lambda m: (m["mae"], m["rmse"]))
        winner = str(ranked[0]["model_name"])

        full_values = grp["usage_amount"].to_numpy(dtype=float)
        forward_fc = _run_usage_model(winner, full_values, horizon=forecast_horizon)

        last_date = pd.Timestamp(grp["date"].max()).to_pydatetime()
        for step in range(1, forecast_horizon + 1):
            next_date = last_date + timedelta(days=step)
            idx = step - 1
            forecast_rows.append(
                {
                    "date": next_date.strftime("%Y-%m-%d"),
                    "billing_period": next_date.strftime("%Y-%m"),
                    "account_id": str(account_id),
                    "service": str(service),
                    "usage_unit": str(usage_unit),
                    "metric_type": str(metric_type),
                    "selected_model": winner,
                    "forecast_usage": round(float(forward_fc.point_forecast[idx]), 4),
                    "lower_95_usage": round(float(forward_fc.lower_bound[idx]), 4),
                    "upper_95_usage": round(float(forward_fc.upper_bound[idx]), 4),
                }
            )

        key = f"{account_id}:{service}"
        report["series"][key] = {
            "account_id": str(account_id),
            "service": str(service),
            "usage_unit": str(usage_unit),
            "metric_type": str(metric_type),
            "selected_model": winner,
            "best_metrics": ranked[0],
            "all_models_ranked": ranked,
        }

    return report, pd.DataFrame(forecast_rows)


def main() -> None:
    """CLI entrypoint for Sprint 6 service usage forecasting."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.forecasting.usage_forecasting",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    usage_path = settings.data_processed_dir / PROCESSED_USAGE_FILENAME
    if not usage_path.exists():
        raise FileNotFoundError(
            f"Missing {usage_path}. Run: python -m ml.preprocessing.preprocessing_pipeline"
        )

    usage_df = pd.read_csv(usage_path, parse_dates=["date"])
    report, forecast_df = run_usage_forecasting(
        usage_df,
        test_size=30,
        forecast_horizon=settings.forecast_horizon_days,
    )

    metrics_path = settings.reports_metrics_dir / USAGE_FORECAST_METRICS_FILENAME
    output_path = settings.reports_metrics_dir / USAGE_FORECAST_OUTPUT_FILENAME
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    forecast_df.to_csv(output_path, index=False, encoding="utf-8")

    for key, info in report["series"].items():
        logger.info(
            "%s (%s) -> winner=%s | MAE=%.2f %s",
            key,
            info["metric_type"],
            info["selected_model"],
            info["best_metrics"]["mae"],
            info["usage_unit"],
        )
    logger.info("Saved usage metrics -> %s", metrics_path)
    logger.info("Saved usage forecasts -> %s", output_path)


if __name__ == "__main__":
    main()