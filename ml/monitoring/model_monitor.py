"""Model monitoring and retraining trigger assessment (Sprint 13).

Usage (from repository root):
    python -m ml.monitoring.model_monitor
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.monitoring.data_drift import detect_usage_and_cost_drift
from ml.preprocessing.preprocessing_pipeline import PROCESSED_USAGE_FILENAME
from ml.utils.logger import get_logger

MONITORING_REPORT_JSON = "monitoring_report.json"


def evaluate_retraining_need(
    usage_df: pd.DataFrame,
    recent_days: int = 30,
    mae_baseline: float | None = None,
    mae_current: float | None = None,
    mae_degradation_pct_threshold: float = 25.0,
) -> dict[str, Any]:
    """Assess drift and optional forecast-error degradation to advise retraining."""
    df = usage_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    unique_dates = sorted(df["date"].unique())
    if len(unique_dates) <= recent_days + 10:
        raise ValueError("Not enough historical days for baseline vs. recent drift check.")

    split_date = unique_dates[-recent_days]
    ref_df = df[df["date"] < split_date]
    cur_df = df[df["date"] >= split_date]

    usage_drift = detect_usage_and_cost_drift(ref_df, cur_df, value_col="usage_amount")
    cost_drift = detect_usage_and_cost_drift(ref_df, cur_df, value_col="cost_usd")

    sig_usage = [d for d in usage_drift if d["drift_level"] == "significant"]
    sig_cost = [d for d in cost_drift if d["drift_level"] == "significant"]

    reasons: list[str] = []
    if sig_usage:
        reasons.append(f"Significant usage drift detected in {len(sig_usage)} service series (PSI >= 0.25).")
    if sig_cost:
        reasons.append(f"Significant cost drift detected in {len(sig_cost)} service series (PSI >= 0.25).")

    mae_degraded = False
    if mae_baseline is not None and mae_current is not None and mae_baseline > 1e-6:
        pct_change = (mae_current - mae_baseline) / mae_baseline * 100.0
        if pct_change >= mae_degradation_pct_threshold:
            mae_degraded = True
            reasons.append(
                f"Forecast MAE degraded by {pct_change:.1f}% (threshold: {mae_degradation_pct_threshold:.1f}%)."
            )

    return {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "window_split_date": str(pd.Timestamp(split_date).date()),
        "recent_window_days": recent_days,
        "significant_usage_drift_count": len(sig_usage),
        "significant_cost_drift_count": len(sig_cost),
        "mae_degradation_triggered": mae_degraded,
        "retrain_recommended": bool(reasons),
        "retrain_reasons": reasons if reasons else ["No significant drift or error degradation detected."],
        "usage_drift_checks": usage_drift,
        "cost_drift_checks": cost_drift,
    }


def main() -> None:
    """CLI entrypoint for Sprint 13 monitoring check."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.monitoring.model_monitor",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    usage_path = settings.data_processed_dir / PROCESSED_USAGE_FILENAME
    if not usage_path.exists():
        raise FileNotFoundError(f"Missing {usage_path}.")

    usage_df = pd.read_csv(usage_path, parse_dates=["date"])
    report = evaluate_retraining_need(usage_df, recent_days=30)

    out_path = settings.reports_metrics_dir / MONITORING_REPORT_JSON
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "Drift summary | sig_usage=%d | sig_cost=%d | retrain_recommended=%s",
        report["significant_usage_drift_count"],
        report["significant_cost_drift_count"],
        report["retrain_recommended"],
    )
    for reason in report["retrain_reasons"]:
        logger.info("  -> %s", reason)
    logger.info("Saved monitoring report -> %s", out_path)


if __name__ == "__main__":
    main()