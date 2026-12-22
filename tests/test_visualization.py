from pathlib import Path

import pandas as pd
import pytest

from cloud_cost_guard.evaluation.forecast_visualization import (
    generate_forecast_svg,
    save_forecast_report_html,
)
from cloud_cost_guard.models.free_tier import FreeTierForecast


def test_generate_forecast_svg_renders_chart_and_bounds() -> None:
    svg = generate_forecast_svg(
        hist_dates=["2026-01-01", "2026-01-02", "2026-01-03"],
        hist_values=[50.0, 55.0, 52.0],
        fc_dates=["2026-01-04", "2026-01-05"],
        fc_values=[54.0, 56.0],
        lower_bound=[50.0, 51.0],
        upper_bound=[58.0, 61.0],
    )
    assert "<svg" in svg
    assert "<polygon" in svg
    assert "<polyline" in svg


def test_generate_forecast_svg_rejects_empty_series() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        generate_forecast_svg([], [], ["2026-01-04"], [54.0])


def test_save_forecast_report_html_writes_report(tmp_path: Path) -> None:
    daily_df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC"),
            "total_cost_usd": [50.0, 55.0, 52.0],
        }
    )
    fc_df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-04", periods=2, freq="D", tz="UTC"),
            "predicted_cost_usd": [54.0, 56.0],
            "lower_bound": [50.0, 51.0],
            "upper_bound": [58.0, 61.0],
        }
    )
    ft = [
        FreeTierForecast(
            service="EC2",
            unit="vCPU-hours",
            monthly_limit=750.0,
            used_qty=200.0,
            remaining_qty=550.0,
            utilization_pct=26.67,
            daily_burn_rate=20.0,
            status="ON_TRACK",
            expected_days_remaining=27.5,
            earliest_days_remaining=25.0,
            latest_days_remaining=30.0,
            exhaustion_date="2026-01-31",
            predicted_usage_7_days=340.0,
            predicted_usage_30_days=800.0,
            confidence="medium",
            data_period="2026-01-01 to 2026-01-03 (3 days)",
            alert_message="EC2 on track",
        )
    ]

    out = save_forecast_report_html(daily_df, fc_df, ft, tmp_path / "report.html")
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "Cloud Cost Guard" in content
    assert "EC2" in content
