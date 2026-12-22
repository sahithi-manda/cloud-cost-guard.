"""Free-tier quota exhaustion prediction with uncertainty bounds (Sprint 6).

Usage (from repository root):
    python -m ml.forecasting.limit_exhaustion
"""

from __future__ import annotations

import calendar
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ml.config.constants import (
    METRIC_TYPE_ADDITIVE,
    METRIC_TYPE_GAUGE,
    SYNTHETIC_DATA_DISCLAIMER,
)
from ml.config.settings import ensure_directories, load_settings
from ml.data_generation.schema import ENTITLEMENTS_FILENAME
from ml.forecasting.usage_forecasting import USAGE_FORECAST_OUTPUT_FILENAME
from ml.preprocessing.data_transformer import aggregate_daily_service_usage
from ml.preprocessing.preprocessing_pipeline import PROCESSED_USAGE_FILENAME
from ml.utils.logger import get_logger

LIMIT_PREDICTIONS_CSV = "free_tier_predictions.csv"
LIMIT_PREDICTIONS_JSON = "free_tier_predictions.json"


def _days_in_period(billing_period: str) -> int:
    year_s, month_s = billing_period.split("-")
    return calendar.monthrange(int(year_s), int(month_s))[1]


def _first_crossing_date(
    dates: list[str],
    cumulative_values: list[float],
    limit: float,
) -> str | None:
    """Return the first ISO date where ``cumulative_values > limit``."""
    for d, val in zip(dates, cumulative_values):
        if val > limit:
            return d
    return None


def predict_exhaustion_for_series(
    account_id: str,
    service: str,
    usage_unit: str,
    metric_type: str,
    billing_period: str,
    free_tier_applicable: bool,
    monthly_free_limit: float | None,
    observed_values_in_period: list[float],
    forecast_dates: list[str],
    forecast_point: list[float],
    forecast_lower: list[float],
    forecast_upper: list[float],
) -> dict[str, Any]:
    """Predict exhaustion status, utilization, and date range for one period.

    Handles:
    - Non-applicable accounts (returns ``status="not_applicable"`` cleanly).
    - Already-exhausted quotas.
    - Additive metrics (cumulative sum day by day).
    - Gauge metrics (S3 ``GB-Month`` = sum(daily GB) / days_in_month).
    - Uncertainty via ``lower_95`` (latest date) and ``upper_95`` (earliest date).
    """
    base: dict[str, Any] = {
        "account_id": account_id,
        "service": service,
        "billing_period": billing_period,
        "usage_unit": usage_unit,
        "metric_type": metric_type,
        "free_tier_applicable": bool(free_tier_applicable),
        "monthly_free_limit": None if monthly_free_limit is None else round(float(monthly_free_limit), 4),
    }

    if not free_tier_applicable or monthly_free_limit is None or monthly_free_limit <= 0:
        return {
            **base,
            "current_mtd_usage": None,
            "remaining_quota": None,
            "current_utilization_pct": None,
            "projected_period_total": None,
            "projected_utilization_pct": None,
            "status": "not_applicable",
            "estimated_exhaustion_date": None,
            "earliest_exhaustion_date": None,
            "latest_exhaustion_date": None,
        }

    limit = float(monthly_free_limit)
    days_in_month = _days_in_period(billing_period)
    obs_sum = float(sum(observed_values_in_period))

    if metric_type == METRIC_TYPE_ADDITIVE:
        current_mtd = obs_sum
        cum_point = [current_mtd + sum(forecast_point[: i + 1]) for i in range(len(forecast_dates))]
        cum_lower = [current_mtd + sum(forecast_lower[: i + 1]) for i in range(len(forecast_dates))]
        cum_upper = [current_mtd + sum(forecast_upper[: i + 1]) for i in range(len(forecast_dates))]
    elif metric_type == METRIC_TYPE_GAUGE:
        # Accrued GB-Month so far + forecasted daily GB averaged over full month
        current_mtd = obs_sum / days_in_month
        cum_point = [
            (obs_sum + sum(forecast_point[: i + 1])) / days_in_month
            for i in range(len(forecast_dates))
        ]
        cum_lower = [
            (obs_sum + sum(forecast_lower[: i + 1])) / days_in_month
            for i in range(len(forecast_dates))
        ]
        cum_upper = [
            (obs_sum + sum(forecast_upper[: i + 1])) / days_in_month
            for i in range(len(forecast_dates))
        ]
    else:
        raise ValueError(f"Unsupported metric_type '{metric_type}'.")

    projected_total = cum_point[-1] if cum_point else current_mtd
    remaining = max(0.0, limit - current_mtd)
    curr_util_pct = (current_mtd / limit) * 100.0
    proj_util_pct = (projected_total / limit) * 100.0

    est_date = _first_crossing_date(forecast_dates, cum_point, limit)
    earliest_date = _first_crossing_date(forecast_dates, cum_upper, limit)
    latest_date = _first_crossing_date(forecast_dates, cum_lower, limit)

    if current_mtd > limit:
        status = "already_exhausted"
    elif est_date is not None:
        status = "will_exhaust_likely"
    elif earliest_date is not None:
        status = "at_risk_upper_bound"
    else:
        status = "within_limit"

    return {
        **base,
        "current_mtd_usage": round(current_mtd, 4),
        "remaining_quota": round(remaining, 4),
        "current_utilization_pct": round(curr_util_pct, 2),
        "projected_period_total": round(projected_total, 4),
        "projected_utilization_pct": round(proj_util_pct, 2),
        "status": status,
        "estimated_exhaustion_date": est_date,
        "earliest_exhaustion_date": earliest_date,
        "latest_exhaustion_date": latest_date,
    }


def build_free_tier_predictions(
    processed_usage_df: pd.DataFrame,
    usage_forecasts_df: pd.DataFrame,
    entitlements_df: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate free-tier exhaustion for the next full forecasted billing period.

    Uses the latest observed period if >= 3 days remain; otherwise evaluates the
    first upcoming full billing period covered by ``usage_forecasts_df``.
    """
    svc_daily = aggregate_daily_service_usage(processed_usage_df)
    usage_forecasts_df = usage_forecasts_df.copy()
    usage_forecasts_df["date_str"] = pd.to_datetime(usage_forecasts_df["date"]).dt.strftime("%Y-%m-%d")

    ent_latest = (
        entitlements_df.sort_values("billing_period")
        .groupby(["account_id", "service"], as_index=False)
        .tail(1)
    )
    ent_map: dict[tuple[str, str], tuple[bool, float | None]] = {}
    for row in ent_latest.itertuples(index=False):
        lim = None if pd.isna(row.monthly_free_limit) else float(row.monthly_free_limit)
        ent_map[(str(row.account_id), str(row.service))] = (bool(row.free_tier_applicable), lim)

    results: list[dict[str, Any]] = []
    for (account_id, service), fc_grp in usage_forecasts_df.groupby(
        ["account_id", "service"], sort=True
    ):
        fc_grp = fc_grp.sort_values("date_str")
        usage_unit = str(fc_grp["usage_unit"].iloc[0])
        metric_type = str(fc_grp["metric_type"].iloc[0])
        applicable, limit = ent_map.get((str(account_id), str(service)), (False, None))

        # Pick the billing period with the most forecasted days inside the horizon
        period_counts = fc_grp["billing_period"].value_counts()
        target_period = str(period_counts.index[0])

        fc_period = fc_grp[fc_grp["billing_period"] == target_period].sort_values("date_str")
        obs_period = svc_daily[
            (svc_daily["account_id"] == account_id)
            & (svc_daily["service"] == service)
            & (svc_daily["billing_period"] == target_period)
        ].sort_values("date")

        pred = predict_exhaustion_for_series(
            account_id=str(account_id),
            service=str(service),
            usage_unit=usage_unit,
            metric_type=metric_type,
            billing_period=target_period,
            free_tier_applicable=applicable,
            monthly_free_limit=limit,
            observed_values_in_period=obs_period["usage_amount"].astype(float).tolist(),
            forecast_dates=fc_period["date_str"].tolist(),
            forecast_point=fc_period["forecast_usage"].astype(float).tolist(),
            forecast_lower=fc_period["lower_95_usage"].astype(float).tolist(),
            forecast_upper=fc_period["upper_95_usage"].astype(float).tolist(),
        )
        results.append(pred)

    return pd.DataFrame(results)


def main() -> None:
    """CLI entrypoint for Sprint 6 free-tier exhaustion predictions."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.forecasting.limit_exhaustion",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    usage_path = settings.data_processed_dir / PROCESSED_USAGE_FILENAME
    fc_path = settings.reports_metrics_dir / USAGE_FORECAST_OUTPUT_FILENAME
    ent_path = settings.data_synthetic_dir / ENTITLEMENTS_FILENAME

    for p in (usage_path, fc_path, ent_path):
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")

    usage_df = pd.read_csv(usage_path, parse_dates=["date"])
    fc_df = pd.read_csv(fc_path)
    ent_df = pd.read_csv(ent_path)

    pred_df = build_free_tier_predictions(usage_df, fc_df, ent_df)

    csv_path = settings.reports_metrics_dir / LIMIT_PREDICTIONS_CSV
    json_path = settings.reports_metrics_dir / LIMIT_PREDICTIONS_JSON

    pred_df.to_csv(csv_path, index=False, encoding="utf-8")
    payload = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "predictions": pred_df.where(pred_df.notna(), None).to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for row in pred_df.itertuples(index=False):
        logger.info(
            "%s | %s (%s) -> status=%s | proj_util=%s%% | est_date=%s",
            row.account_id,
            row.service,
            row.billing_period,
            row.status,
            row.projected_utilization_pct,
            row.estimated_exhaustion_date,
        )
    logger.info("Saved predictions CSV -> %s", csv_path)
    logger.info("Saved predictions JSON -> %s", json_path)


if __name__ == "__main__":
    main()