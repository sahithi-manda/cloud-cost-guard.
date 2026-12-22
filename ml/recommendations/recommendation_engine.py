"""Prioritized read-only recommendation engine orchestrator (Sprint 9).

Usage (from repository root):
    python -m ml.recommendations.recommendation_engine
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ml.anomaly_detection.anomaly_pipeline import ANOMALY_DETECTIONS_FILENAME
from ml.config.constants import SEVERITY_LEVELS, SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.forecasting.limit_exhaustion import LIMIT_PREDICTIONS_CSV
from ml.recommendations.recommendation_rules import (
    Recommendation,
    evaluate_anomaly_spike_rule,
    evaluate_free_tier_rule,
    evaluate_idle_ec2_rule,
)
from ml.risk_scoring.risk_calculator import RISK_SCORES_CSV
from ml.utils.logger import get_logger

RECOMMENDATIONS_JSON = "recommendations.json"
RECOMMENDATIONS_CSV = "recommendations.csv"

SEVERITY_RANK: dict[str, int] = {
    level: idx for idx, level in enumerate(reversed(SEVERITY_LEVELS))
}  # Critical=0, High=1, Medium=2, Low=3


def generate_recommendations(
    risk_df: pd.DataFrame,
    limit_preds_df: pd.DataFrame,
    detections_df: pd.DataFrame,
) -> list[Recommendation]:
    """Generate, deduplicate, and prioritize recommendations by severity & impact."""
    recs: list[Recommendation] = []
    next_id = 1

    limit_lookup = {
        (str(r.account_id), str(r.service)): r
        for r in limit_preds_df.itertuples(index=False)
    }

    # 1. Idle EC2 resource checks (account-level resource scan)
    for account_id in sorted(risk_df["account_id"].astype(str).unique()):
        idle_recs = evaluate_idle_ec2_rule(detections_df, account_id, next_id)
        recs.extend(idle_recs)
        next_id += len(idle_recs)

    # 2. Free-tier exhaustion & recent anomaly spike rules per (account, service)
    for risk_row in risk_df.itertuples(index=False):
        key = (str(risk_row.account_id), str(risk_row.service))
        limit_row = limit_lookup.get(key)

        if limit_row is not None:
            ft_rec = evaluate_free_tier_rule(risk_row, limit_row, next_id)
            if ft_rec is not None:
                recs.append(ft_rec)
                next_id += 1

        spike_rec = evaluate_anomaly_spike_rule(detections_df, risk_row, next_id)
        if spike_rec is not None:
            recs.append(spike_rec)
            next_id += 1

    # Prioritize: Critical -> High -> Medium -> Low, then highest dollar impact first
    recs.sort(
        key=lambda r: (
            SEVERITY_RANK.get(r.severity, 99),
            -(r.estimated_impact_usd if r.estimated_impact_usd is not None else -1.0),
            r.account_id,
            r.service,
        )
    )
    return recs


def recommendations_to_dataframe(recs: list[Recommendation]) -> pd.DataFrame:
    """Flatten recommendations list into a CSV-friendly DataFrame."""
    rows = []
    for r in recs:
        d = r.to_dict()
        d["evidence"] = json.dumps(d["evidence"])
        rows.append(d)
    return pd.DataFrame(rows)


def main() -> None:
    """CLI entrypoint for Sprint 9 recommendation generation."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.recommendations.recommendation_engine",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    risk_path = settings.reports_metrics_dir / RISK_SCORES_CSV
    lim_path = settings.reports_metrics_dir / LIMIT_PREDICTIONS_CSV
    det_path = settings.reports_metrics_dir / ANOMALY_DETECTIONS_FILENAME

    for p in (risk_path, lim_path, det_path):
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")

    risk_df = pd.read_csv(risk_path)
    lim_df = pd.read_csv(lim_path)
    det_df = pd.read_csv(det_path, parse_dates=["date"])

    recs = generate_recommendations(risk_df, lim_df, det_df)

    json_path = settings.reports_metrics_dir / RECOMMENDATIONS_JSON
    csv_path = settings.reports_metrics_dir / RECOMMENDATIONS_CSV

    payload: dict[str, Any] = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "safety_note": "All recommendations are advisory/read-only. Never automatically stop, modify, or delete AWS resources.",
        "total_recommendations": len(recs),
        "recommendations": [r.to_dict() for r in recs],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    recommendations_to_dataframe(recs).to_csv(csv_path, index=False, encoding="utf-8")

    logger.info("Generated %d prioritized recommendations:", len(recs))
    for r in recs:
        logger.info(
            "%s | %-8s | %-18s | %-12s | %-15s | impact=%s",
            r.recommendation_id,
            r.severity,
            r.account_id,
            r.service,
            r.category,
            f"${r.estimated_impact_usd:.2f}" if r.estimated_impact_usd is not None else "n/a",
        )
    logger.info("Saved -> %s & %s", json_path, csv_path)


if __name__ == "__main__":
    main()