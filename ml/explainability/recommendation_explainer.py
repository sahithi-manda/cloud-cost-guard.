"""Generate consolidated Explainable AI report across Sprints 5–9 (Sprint 10).

Usage (from repository root):
    python -m ml.explainability.recommendation_explainer
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ml.anomaly_detection.anomaly_pipeline import ANOMALY_DETECTIONS_FILENAME
from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.explainability.anomaly_explainer import explain_flagged_anomalies
from ml.explainability.forecast_explainer import explain_account_cost_forecasts
from ml.forecasting.cost_forecasting import FORECAST_METRICS_FILENAME
from ml.preprocessing.preprocessing_pipeline import PROCESSED_DAILY_COST_FILENAME
from ml.recommendations.recommendation_engine import RECOMMENDATIONS_JSON
from ml.risk_scoring.risk_calculator import RISK_SCORES_CSV
from ml.utils.logger import get_logger

EXPLANATIONS_JSON = "explanations.json"


def explain_recommendations(
    recommendations: list[dict[str, Any]],
    risk_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Attach dominant risk-component drivers to every recommendation."""
    risk_lookup = {
        (str(r.account_id), str(r.service)): r for r in risk_df.itertuples(index=False)
    }
    enriched: list[dict[str, Any]] = []
    for rec in recommendations:
        risk_row = risk_lookup.get((str(rec["account_id"]), str(rec["service"])))
        drivers: dict[str, float | None] = {}
        top_driver = "rule_condition"
        if risk_row is not None:
            drivers = {
                "quota_pressure": None if pd.isna(risk_row.quota_score) else float(risk_row.quota_score),
                "anomaly_signal": float(risk_row.anomaly_score_component),
                "financial_growth": float(risk_row.financial_score),
                "forecast_uncertainty": float(risk_row.uncertainty_score),
            }
            numeric_drivers = {k: v for k, v in drivers.items() if v is not None}
            if numeric_drivers:
                top_driver = max(numeric_drivers, key=lambda k: numeric_drivers[k])

        enriched.append(
            {
                "recommendation_id": rec["recommendation_id"],
                "account_id": rec["account_id"],
                "service": rec["service"],
                "severity": rec["severity"],
                "category": rec["category"],
                "primary_risk_driver": top_driver,
                "risk_component_scores": drivers,
                "why_recommended": (
                    f"{rec['explanation']} Primary quantitative risk driver: '{top_driver}'."
                ),
                "limitations": (
                    "Based on historical/synthetic patterns and configured rules; "
                    "does not prove root cause or execute automated changes."
                ),
            }
        )
    return enriched


def main() -> None:
    """CLI entrypoint generating consolidated XAI report."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.explainability.recommendation_explainer",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    daily_df = pd.read_csv(settings.data_processed_dir / PROCESSED_DAILY_COST_FILENAME, parse_dates=["date"])
    fc_report = json.loads((settings.reports_metrics_dir / FORECAST_METRICS_FILENAME).read_text(encoding="utf-8"))
    det_df = pd.read_csv(settings.reports_metrics_dir / ANOMALY_DETECTIONS_FILENAME, parse_dates=["date"])
    risk_df = pd.read_csv(settings.reports_metrics_dir / RISK_SCORES_CSV)
    rec_payload = json.loads((settings.reports_metrics_dir / RECOMMENDATIONS_JSON).read_text(encoding="utf-8"))

    forecast_exp = explain_account_cost_forecasts(daily_df, fc_report)
    anomaly_exp = explain_flagged_anomalies(det_df, max_items=15)
    rec_exp = explain_recommendations(rec_payload["recommendations"], risk_df)

    report = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "xai_note": "Exact standardized Ridge coefficients and statistical comparisons are used instead of approximate black-box explainers.",
        "forecast_explanations": forecast_exp,
        "anomaly_explanations": anomaly_exp,
        "recommendation_explanations": rec_exp,
    }
    out_path = settings.reports_metrics_dir / EXPLANATIONS_JSON
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Forecast explanations: %d accounts", len(forecast_exp))
    for item in forecast_exp:
        logger.info("  %s", item["human_explanation"])
    logger.info("Anomaly explanations: %d events", len(anomaly_exp))
    logger.info("Recommendation explanations: %d items", len(rec_exp))
    logger.info("Saved XAI report -> %s", out_path)


if __name__ == "__main__":
    main()