"""Sprint 6 tests for usage forecasting and free-tier exhaustion prediction."""

from __future__ import annotations

import pandas as pd
import pytest

from ml.config.constants import METRIC_TYPE_ADDITIVE, METRIC_TYPE_GAUGE
from ml.data_generation.dataset_generator import generate_synthetic_datasets
from ml.forecasting.limit_exhaustion import (
    build_free_tier_predictions,
    predict_exhaustion_for_series,
)
from ml.forecasting.usage_forecasting import run_usage_forecasting
from ml.preprocessing.data_cleaner import clean_usage_billing
from ml.preprocessing.missing_values import handle_missing_values


def test_non_applicable_free_tier_returns_clean_status() -> None:
    pred = predict_exhaustion_for_series(
        account_id="acct-mature-paid",
        service="EC2",
        usage_unit="instance-hours",
        metric_type=METRIC_TYPE_ADDITIVE,
        billing_period="2026-07",
        free_tier_applicable=False,
        monthly_free_limit=None,
        observed_values_in_period=[24.0],
        forecast_dates=["2026-07-02"],
        forecast_point=[24.0],
        forecast_lower=[20.0],
        forecast_upper=[28.0],
    )
    assert pred["status"] == "not_applicable"
    assert pred["estimated_exhaustion_date"] is None
    assert pred["projected_utilization_pct"] is None


def test_additive_exhaustion_dates_order_and_crossing() -> None:
    # Already used 700 / 750 hrs; burning 24/day -> crosses on Day 3 (700+72=772)
    pred = predict_exhaustion_for_series(
        account_id="acct-startup-free",
        service="EC2",
        usage_unit="instance-hours",
        metric_type=METRIC_TYPE_ADDITIVE,
        billing_period="2026-07",
        free_tier_applicable=True,
        monthly_free_limit=750.0,
        observed_values_in_period=[700.0],
        forecast_dates=["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-04"],
        forecast_point=[24.0, 24.0, 24.0, 24.0],
        forecast_lower=[15.0, 15.0, 15.0, 15.0],
        forecast_upper=[30.0, 30.0, 30.0, 30.0],
    )
    assert pred["status"] == "will_exhaust_likely"
    assert pred["earliest_exhaustion_date"] == "2026-07-02"  # 700 + 60 = 760 > 750
    assert pred["estimated_exhaustion_date"] == "2026-07-03"  # 700 + 72 = 772 > 750
    assert pred["latest_exhaustion_date"] == "2026-07-04"     # 700 + 60 = 760 > 750


def test_upper_bound_only_crossing_marks_at_risk() -> None:
    pred = predict_exhaustion_for_series(
        account_id="acct-startup-free",
        service="Lambda",
        usage_unit="requests",
        metric_type=METRIC_TYPE_ADDITIVE,
        billing_period="2026-07",
        free_tier_applicable=True,
        monthly_free_limit=1_000_000.0,
        observed_values_in_period=[900_000.0],
        forecast_dates=["2026-07-01", "2026-07-02"],
        forecast_point=[30_000.0, 30_000.0],   # 960k < 1M
        forecast_lower=[10_000.0, 10_000.0],   # 920k < 1M
        forecast_upper=[60_000.0, 60_000.0],   # 1.02M > 1M
    )
    assert pred["status"] == "at_risk_upper_bound"
    assert pred["estimated_exhaustion_date"] is None
    assert pred["earliest_exhaustion_date"] == "2026-07-02"


def test_s3_gauge_projection_uses_gb_month_average() -> None:
    # 10 days observed at 4 GB + 20 days forecast at 4 GB in June (30 days) = 4.0 GB-Month (< 5.0!)
    pred = predict_exhaustion_for_series(
        account_id="acct-startup-free",
        service="S3",
        usage_unit="GB",
        metric_type=METRIC_TYPE_GAUGE,
        billing_period="2026-06",
        free_tier_applicable=True,
        monthly_free_limit=5.0,
        observed_values_in_period=[4.0] * 10,
        forecast_dates=[f"2026-06-{d:02d}" for d in range(11, 31)],
        forecast_point=[4.0] * 20,
        forecast_lower=[3.5] * 20,
        forecast_upper=[4.5] * 20,
    )
    assert pred["projected_period_total"] == pytest.approx(4.0, abs=1e-4)
    assert pred["status"] == "within_limit"


def test_usage_forecasting_and_limit_predictions_end_to_end() -> None:
    u_raw, ent_df, _ = generate_synthetic_datasets("2026-01-01", 90, seed=42)
    u_clean, _ = clean_usage_billing(u_raw)
    u_ready, _ = handle_missing_values(u_clean)

    report, fc_df = run_usage_forecasting(u_ready, test_size=20, forecast_horizon=30)
    assert len(report["series"]) == 12  # 3 accounts * 4 services
    assert len(fc_df) == 12 * 30
    assert (fc_df["forecast_usage"] >= 0.0).all()

    preds = build_free_tier_predictions(u_ready, fc_df, ent_df)
    assert len(preds) == 12
    assert set(preds["status"]).issubset(
        {
            "not_applicable",
            "already_exhausted",
            "will_exhaust_likely",
            "at_risk_upper_bound",
            "within_limit",
        }
    )