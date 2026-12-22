from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from cloud_cost_guard.models.free_tier import FreeTierForecast


def generate_forecast_svg(
    hist_dates: Sequence[str],
    hist_values: Sequence[float],
    fc_dates: Sequence[str],
    fc_values: Sequence[float],
    lower_bound: Sequence[float] | None = None,
    upper_bound: Sequence[float] | None = None,
    width: int = 760,
    height: int = 280,
) -> str:
    """Render an SVG line chart of historical daily spend, forecast, and 95% bounds."""
    if not hist_values or not fc_values:
        raise ValueError("Both historical and forecast series must be non-empty")

    pad_left, pad_right, pad_top, pad_bottom = 58, 24, 24, 42
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    all_vals = list(hist_values) + list(fc_values)
    if lower_bound is not None:
        all_vals.extend(lower_bound)
    if upper_bound is not None:
        all_vals.extend(upper_bound)

    y_min = max(0.0, float(min(all_vals)) * 0.9)
    y_max = max(float(max(all_vals)) * 1.1, y_min + 1.0)
    total_pts = len(hist_values) + len(fc_values)

    def x_pos(idx: int) -> float:
        return pad_left + (idx / max(total_pts - 1, 1)) * plot_w

    def y_pos(val: float) -> float:
        return pad_top + (1.0 - (val - y_min) / (y_max - y_min)) * plot_h

    hist_pts = " ".join(f"{x_pos(i):.1f},{y_pos(float(v)):.1f}" for i, v in enumerate(hist_values))
    fc_start = len(hist_values) - 1
    fc_series = [float(hist_values[-1])] + [float(v) for v in fc_values]
    fc_pts = " ".join(
        f"{x_pos(fc_start + j):.1f},{y_pos(v):.1f}" for j, v in enumerate(fc_series)
    )

    ci_polygon = ""
    if lower_bound is not None and upper_bound is not None:
        upper_pts = [
            f"{x_pos(len(hist_values) + j):.1f},{y_pos(float(v)):.1f}"
            for j, v in enumerate(upper_bound)
        ]
        lower_pts = [
            f"{x_pos(len(hist_values) + j):.1f},{y_pos(float(v)):.1f}"
            for j, v in reversed(list(enumerate(lower_bound)))
        ]
        ci_polygon = (
            f'<polygon points="{" ".join(upper_pts + lower_pts)}" '
            f'fill="#3b82f6" fill-opacity="0.18" stroke="none" />'
        )

    grid_lines = []
    for step in range(5):
        val = y_min + (y_max - y_min) * (step / 4.0)
        y = y_pos(val)
        grid_lines.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1" />'
            f'<text x="{pad_left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">${val:.0f}</text>'
        )

    first_label = escape(str(hist_dates[0])[:10])
    split_label = escape(str(hist_dates[-1])[:10])
    end_label = escape(str(fc_dates[-1])[:10])

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="font-family:system-ui,sans-serif;background:#fff;">'
        + "".join(grid_lines)
        + ci_polygon
        + f'<polyline fill="none" stroke="#0f172a" stroke-width="2.2" points="{hist_pts}" />'
        + f'<polyline fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4" points="{fc_pts}" />'
        + f'<text x="{pad_left}" y="{height - 12}" font-size="11" fill="#64748b">{first_label}</text>'
        + f'<text x="{x_pos(len(hist_values) - 1):.1f}" y="{height - 12}" text-anchor="middle" font-size="11" fill="#2563eb">{split_label}</text>'
        + f'<text x="{width - pad_right}" y="{height - 12}" text-anchor="end" font-size="11" fill="#64748b">{end_label}</text>'
        + "</svg>"
    )


def save_forecast_report_html(
    daily_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    free_tier_forecasts: Sequence[FreeTierForecast],
    output_path: Path | str = "reports/figures/forecast_report.html",
) -> Path:
    """Save a standalone HTML report visualizing spend forecasts and Free-Tier bars."""
    ordered_hist = daily_df.sort_values("date").reset_index(drop=True)
    hist_dates = [pd.Timestamp(d).date().isoformat() for d in ordered_hist["date"]]
    hist_vals = ordered_hist["total_cost_usd"].to_numpy(dtype=float).tolist()

    fc_dates = [pd.Timestamp(d).date().isoformat() for d in forecast_df["date"]]
    fc_vals = forecast_df["predicted_cost_usd"].to_numpy(dtype=float).tolist()
    lower = (
        forecast_df["lower_bound"].to_numpy(dtype=float).tolist()
        if "lower_bound" in forecast_df.columns
        else None
    )
    upper = (
        forecast_df["upper_bound"].to_numpy(dtype=float).tolist()
        if "upper_bound" in forecast_df.columns
        else None
    )

    svg_chart = generate_forecast_svg(hist_dates, hist_vals, fc_dates, fc_vals, lower, upper)

    rows_html = []
    for item in free_tier_forecasts:
        bar_w = min(item.utilization_pct, 100.0)
        color = "#dc2626" if item.status == "EXCEEDED" else "#f59e0b" if item.status == "AT_RISK" else "#16a34a"
        rows_html.append(
            f"<tr><td>{escape(item.service)}</td>"
            f"<td>{item.used_qty:.2f} / {item.monthly_limit:.1f} {escape(item.unit)}</td>"
            f"<td><div style='background:#e2e8f0;width:140px;height:10px;border-radius:4px;'>"
            f"<div style='background:{color};width:{bar_w:.1f}%;height:10px;border-radius:4px;'></div></div>"
            f" {item.utilization_pct:.1f}%</td>"
            f"<td><strong>{escape(item.status)}</strong></td>"
            f"<td>{escape(item.exhaustion_date or 'N/A')} ({escape(item.confidence)})</td></tr>"
        )

    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Cloud Cost Guard Forecast Report</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;color:#0f172a;}"
        "table{width:100%;border-collapse:collapse;margin-top:1rem;}th,td{padding:8px;border-bottom:1px solid #e2e8f0;text-align:left;font-size:14px;}"
        "</style></head><body>"
        "<h1>Cloud Cost Guard — Spend Forecast & Free-Tier Report</h1>"
        "<p>Solid black: historical daily spend | Dashed blue: forecast with 95% interval.</p>"
        f"{svg_chart}"
        "<h2>Free-Tier Utilization & Exhaustion</h2>"
        "<table><thead><tr><th>Service</th><th>Used / Limit</th><th>Utilization</th><th>Status</th><th>Exhaustion (Confidence)</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
    )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


if __name__ == "__main__":
    from cloud_cost_guard.data.preprocess import clean_usage_data, load_raw_usage_csv
    from cloud_cost_guard.models.forecaster import ARIMAForecaster, despike_training_series
    from cloud_cost_guard.models.free_tier import forecast_all_free_tier_services

    daily = pd.read_csv("data/processed/daily_spend.csv")
    daily["date"] = pd.to_datetime(daily["date"], utc=True)
    arima = ARIMAForecaster(seasonal_periods=7).fit(despike_training_series(daily))
    fc_df = arima.predict(horizon=7)

    raw_clean = clean_usage_data(load_raw_usage_csv("data/raw/aws_usage_30d.csv"))
    ft = forecast_all_free_tier_services(raw_clean)
    saved = save_forecast_report_html(daily, fc_df, ft)
    print(f"Saved visual forecast report to {saved}")
