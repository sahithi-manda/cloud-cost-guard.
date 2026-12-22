"""Account-level cloud cost forecasting benchmark and 30-day forecast (Sprint 5).

Usage (from repository root):
    python -m ml.forecasting.cost_forecasting
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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
from ml.forecasting.regression_models import forecast_ridge_recursive
from ml.forecasting.statistical_models import (
    forecast_holt_winters,
    forecast_sarima,
    forecast_simple_exp_smoothing,
)
from ml.preprocessing.preprocessing_pipeline import PROCESSED_DAILY_COST_FILENAME
from ml.utils.logger import get_logger

FORECAST_METRICS_FILENAME = "cost_forecast_metrics.json"
FORECAST_OUTPUT_FILENAME = "cost_forecasts_30d.csv"
FORECAST_PLOT_FILENAME = "07_cost_forecast_comparison.png"


def _run_model(
    model_name: str,
    train_df: pd.DataFrame,
    horizon: int,
    target_col: str = "total_cost_usd",
) -> ForecastResult:
    """Dispatch a model by name onto chronological training history."""
    y_train = train_df[target_col].to_numpy(dtype=float)
    if model_name == "naive_last_value":
        return forecast_naive(y_train, horizon)
    if model_name == "seasonal_naive_7d":
        return forecast_seasonal_naive(y_train, horizon, season_length=7)
    if model_name == "moving_average_7d":
        return forecast_moving_average(y_train, horizon, window=7)
    if model_name == "simple_exp_smoothing":
        return forecast_simple_exp_smoothing(y_train, horizon)
    if model_name == "holt_winters_add_7d":
        return forecast_holt_winters(y_train, horizon, season_length=7)
    if model_name == "sarima_111_1007":
        return forecast_sarima(y_train, horizon)
    if model_name == "ridge_lag_regression":
        return forecast_ridge_recursive(train_df, target_col=target_col, horizon=horizon)
    raise ValueError(f"Unknown model name: {model_name}")


CANDIDATE_MODELS: tuple[str, ...] = (
    "naive_last_value",
    "seasonal_naive_7d",
    "moving_average_7d",
    "simple_exp_smoothing",
    "holt_winters_add_7d",
    "sarima_111_1007",
    "ridge_lag_regression",
)


def run_cost_forecasting_benchmark(
    daily_cost_df: pd.DataFrame,
    test_size: int = 30,
    forecast_horizon: int = 30,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, dict[str, Any]]]:
    """Benchmark all candidate models chronologically per account and forecast ahead."""
    results_report: dict[str, Any] = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "test_size_days": test_size,
        "forecast_horizon_days": forecast_horizon,
        "selection_criterion": "Lowest holdout MAE (USD/day) on observed non-delayed days",
        "accounts": {},
    }
    forward_rows: list[dict[str, Any]] = []
    plot_payload: dict[str, dict[str, Any]] = {}

    for account_id, acct_df in daily_cost_df.groupby("account_id", sort=True):
        acct_df = acct_df.sort_values("date", ignore_index=True)
        train_df, test_df = chronological_split(acct_df, test_size=test_size)

        horizon_eval = len(test_df)
        y_test = test_df["total_cost_usd"].to_numpy(dtype=float)

        model_scores: list[dict[str, Any]] = []
        holdout_forecasts: dict[str, ForecastResult] = {}

        for model_name in CANDIDATE_MODELS:
            fc = _run_model(model_name, train_df, horizon=horizon_eval)
            metrics = evaluate_forecast(y_test, fc.point_forecast)
            model_scores.append({"model_name": model_name, **metrics})
            holdout_forecasts[model_name] = fc

        # Select winning model strictly by lowest holdout MAE
        ranked = sorted(model_scores, key=lambda m: (m["mae"], m["rmse"]))
        winner_name = str(ranked[0]["model_name"])
        winner_holdout = holdout_forecasts[winner_name]

        # Refit winner on full available account history for forward 30-day forecast
        forward_fc = _run_model(winner_name, acct_df, horizon=forecast_horizon)
        last_date = pd.to_datetime(acct_df["date"]).max()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=forecast_horizon,
            freq="D",
        )
        for d, point, low, high in zip(
            future_dates,
            forward_fc.point_forecast,
            forward_fc.lower_bound,
            forward_fc.upper_bound,
        ):
            forward_rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "account_id": str(account_id),
                    "selected_model": winner_name,
                    "forecast_cost_usd": round(float(point), 4),
                    "lower_95_usd": round(float(low), 4),
                    "upper_95_usd": round(float(high), 4),
                }
            )

        results_report["accounts"][str(account_id)] = {
            "selected_model": winner_name,
            "best_metrics": ranked[0],
            "all_models_ranked": ranked,
            "forecast_30d_total_usd": round(float(np.sum(forward_fc.point_forecast)), 4),
        }
        plot_payload[str(account_id)] = {
            "train_df": train_df.tail(45),
            "test_df": test_df,
            "winner_name": winner_name,
            "holdout_fc": winner_holdout,
            "future_dates": future_dates,
            "forward_fc": forward_fc,
        }

    forecast_df = pd.DataFrame(forward_rows)
    return results_report, forecast_df, plot_payload


def save_forecast_plot(plot_payload: dict[str, dict[str, Any]], output_path: Path) -> Path:
    """Save 3-panel forecast comparison chart (one subplot per account)."""
    sns.set_theme(style="whitegrid")
    n_accounts = len(plot_payload)
    fig, axes = plt.subplots(n_accounts, 1, figsize=(12, 4.0 * n_accounts), sharex=False)
    if n_accounts == 1:
        axes = [axes]

    for ax, (account_id, item) in zip(axes, plot_payload.items()):
        train_df = item["train_df"]
        test_df = item["test_df"]
        holdout_fc = item["holdout_fc"]
        future_dates = item["future_dates"]
        forward_fc = item["forward_fc"]

        ax.plot(train_df["date"], train_df["total_cost_usd"], color="#4C78A8", label="Train (last 45d)")
        ax.plot(test_df["date"], test_df["total_cost_usd"], color="#222222", linewidth=1.8, label="Actual Holdout")
        ax.plot(test_df["date"], holdout_fc.point_forecast, color="#F58518", linestyle="--", label=f"Holdout Pred ({item['winner_name']})")
        ax.plot(future_dates, forward_fc.point_forecast, color="#54A24B", linewidth=1.8, label="30d Forward Forecast")
        ax.fill_between(future_dates, forward_fc.lower_bound, forward_fc.upper_bound, color="#54A24B", alpha=0.18, label="95% Interval")
        ax.set_title(f"{account_id} — Selected Model: {item['winner_name']}")
        ax.set_ylabel("Daily Cost (USD, synthetic)")
        ax.legend(loc="upper left", ncol=3, fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    """CLI entrypoint for Sprint 5 cloud cost forecasting."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.forecasting.cost_forecasting",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    daily_path = settings.data_processed_dir / PROCESSED_DAILY_COST_FILENAME
    if not daily_path.exists():
        raise FileNotFoundError(
            f"Missing {daily_path}. Run: python -m ml.preprocessing.preprocessing_pipeline"
        )

    daily_df = pd.read_csv(daily_path, parse_dates=["date"])
    report, forecast_df, plot_payload = run_cost_forecasting_benchmark(
        daily_cost_df=daily_df,
        test_size=30,
        forecast_horizon=settings.forecast_horizon_days,
    )

    metrics_path = settings.reports_metrics_dir / FORECAST_METRICS_FILENAME
    forecast_path = settings.reports_metrics_dir / FORECAST_OUTPUT_FILENAME
    plot_path = settings.reports_figures_dir / FORECAST_PLOT_FILENAME

    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    forecast_df.to_csv(forecast_path, index=False, encoding="utf-8")
    save_forecast_plot(plot_payload, plot_path)

    for acct_id, info in report["accounts"].items():
        logger.info(
            "%s -> winner=%s | MAE=$%.4f | RMSE=$%.4f | 30d_forecast=$%.2f",
            acct_id,
            info["selected_model"],
            info["best_metrics"]["mae"],
            info["best_metrics"]["rmse"],
            info["forecast_30d_total_usd"],
        )
    logger.info("Saved metrics -> %s", metrics_path)
    logger.info("Saved 30d forecasts -> %s", forecast_path)
    logger.info("Saved plot -> %s", plot_path)


if __name__ == "__main__":
    main()