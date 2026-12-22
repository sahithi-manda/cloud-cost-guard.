"""Transparent service-level risk scoring engine (Sprint 8).

Usage (from repository root):
    python -m ml.risk_scoring.risk_calculator
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.anomaly_detection.anomaly_pipeline import ANOMALY_DETECTIONS_FILENAME
from ml.forecasting.limit_exhaustion import LIMIT_PREDICTIONS_CSV
from ml.forecasting.usage_forecasting import USAGE_FORECAST_OUTPUT_FILENAME
from ml.risk_scoring.severity_classifier import classify_severity
from ml.utils.logger import get_logger

RISK_SCORES_CSV = "risk_scores.csv"
RISK_SCORES_JSON = "risk_scores.json"

WEIGHT_QUOTA = 0.35
WEIGHT_ANOMALY = 0.30
WEIGHT_FINANCIAL = 0.25
WEIGHT_UNCERTAINTY = 0.10


def _score_quota_component(status: str, projected_util_pct: float | None) -> float | None:
    """Return normalized ``[0, 1]`` quota pressure, or ``None`` if not applicable."""
    if status == "not_applicable" or projected_util_pct is None or np.isnan(projected_util_pct):
        return None
    if status == "already_exhausted" or projected_util_pct >= 100.0:
        return 1.0
    if status == "at_risk_upper_bound":
        base = float(np.clip((projected_util_pct - 50.0) / 50.0, 0.0, 1.0))
        return max(0.55, base)
    return float(np.clip((projected_util_pct - 50.0) / 50.0, 0.0, 1.0))


def _score_anomaly_component(recent_df: pd.DataFrame) -> tuple[float, int]:
    """Score recent (last 14d) anomaly density using high-precision Sprint 7 flags."""
    if recent_df.empty:
        return 0.0, 0

    high_prec_flag = (
        recent_df["flag_usage_zscore"].astype(bool)
        | recent_df["flag_idle_ec2_rule"].astype(bool)
        | recent_df["flag_cost_rolling_z"].astype(bool)
    )
    flagged_count = int(high_prec_flag.sum())
    density = flagged_count / len(recent_df)
    peak_score = float(recent_df["anomaly_score"].max()) if "anomaly_score" in recent_df.columns else 0.0
    # Combine density (saturates when ~3+ of 14 days flagged) with peak severity
    component = float(np.clip(0.6 * min(1.0, density / 0.25) + 0.4 * peak_score, 0.0, 1.0))
    return component, flagged_count


def _score_financial_component(
    service_hist_df: pd.DataFrame,
    budget_limit_usd: float | None = None,
) -> tuple[float, float]:
    """Score recent cost growth ratio or projected monthly spend vs budget."""
    costs = service_hist_df.sort_values("date")["cost_usd"].dropna()
    if costs.empty:
        return 0.0, 1.0

    recent_7 = float(costs.tail(7).mean())
    prior_30 = float(costs.iloc[-37:-7].mean()) if len(costs) >= 14 else float(costs.mean())
    growth_ratio = (recent_7 / prior_30) if prior_30 > 1e-6 else (1.0 if recent_7 <= 1e-6 else 2.0)

    if budget_limit_usd is not None and budget_limit_usd > 0:
        projected_30d = recent_7 * 30.0
        budget_ratio = projected_30d / budget_limit_usd
        score = float(np.clip((budget_ratio - 0.6) / 0.6, 0.0, 1.0))
        return score, round(growth_ratio, 3)

    # Without a budget, growth >= 2.0x maps to full risk; <= 1.0x maps to 0.0
    score = float(np.clip((growth_ratio - 1.0) / 1.0, 0.0, 1.0))
    return score, round(growth_ratio, 3)


def _score_uncertainty_component(fc_grp: pd.DataFrame) -> float:
    """Score relative 95% forecast interval width in ``[0, 1]``."""
    if fc_grp.empty:
        return 0.0
    point = fc_grp["forecast_usage"].to_numpy(dtype=float)
    low = fc_grp["lower_95_usage"].to_numpy(dtype=float)
    high = fc_grp["upper_95_usage"].to_numpy(dtype=float)
    denom = np.maximum(np.abs(point), 1.0)
    rel_width = float(np.mean((high - low) / denom))
    # Width of >= 100% of point forecast maps to max uncertainty component
    return float(np.clip(rel_width / 1.0, 0.0, 1.0))


def compute_risk_score(
    quota_comp: float | None,
    anomaly_comp: float,
    financial_comp: float,
    uncertainty_comp: float,
) -> tuple[float, dict[str, float]]:
    """Combine active components cleanly into a ``[0, 100]`` score and weights."""
    active_weights: dict[str, float] = {
        "anomaly": WEIGHT_ANOMALY,
        "financial": WEIGHT_FINANCIAL,
        "uncertainty": WEIGHT_UNCERTAINTY,
    }
    components: dict[str, float] = {
        "anomaly": anomaly_comp,
        "financial": financial_comp,
        "uncertainty": uncertainty_comp,
    }
    if quota_comp is not None:
        active_weights["quota"] = WEIGHT_QUOTA
        components["quota"] = quota_comp

    total_w = sum(active_weights.values())
    norm_weights = {k: v / total_w for k, v in active_weights.items()}
    weighted_sum = sum(components[k] * norm_weights[k] for k in norm_weights)
    score_100 = round(float(np.clip(weighted_sum * 100.0, 0.0, 100.0)), 2)
    return score_100, {k: round(v, 4) for k, v in norm_weights.items()}


def build_risk_scores(
    detections_df: pd.DataFrame,
    limit_preds_df: pd.DataFrame,
    usage_forecasts_df: pd.DataFrame,
    account_budgets_usd: dict[str, float] | None = None,
    recent_window_days: int = 14,
) -> pd.DataFrame:
    """Compute interpretable risk snapshots for every ``(account_id, service)``."""
    det = detections_df.copy()
    det["date"] = pd.to_datetime(det["date"])
    max_date = det["date"].max()
    recent_cutoff = max_date - pd.Timedelta(days=recent_window_days - 1)

    rows: list[dict[str, Any]] = []
    for row in limit_preds_df.itertuples(index=False):
        acct = str(row.account_id)
        svc = str(row.service)
        status = str(row.status)
        proj_util = None if pd.isna(row.projected_utilization_pct) else float(row.projected_utilization_pct)

        svc_hist = det[(det["account_id"] == acct) & (det["service"] == svc)]
        recent_hist = svc_hist[svc_hist["date"] >= recent_cutoff]
        fc_grp = usage_forecasts_df[
            (usage_forecasts_df["account_id"] == acct)
            & (usage_forecasts_df["service"] == svc)
        ]

        budget = account_budgets_usd.get(acct) if account_budgets_usd else None
        quota_c = _score_quota_component(status, proj_util)
        anom_c, flagged_cnt = _score_anomaly_component(recent_hist)
        fin_c, growth_ratio = _score_financial_component(svc_hist, budget_limit_usd=budget)
        unc_c = _score_uncertainty_component(fc_grp)

        score, _ = compute_risk_score(quota_c, anom_c, fin_c, unc_c)
        severity = classify_severity(score)

        rows.append(
            {
                "account_id": acct,
                "service": svc,
                "billing_period": str(row.billing_period),
                "free_tier_status": status,
                "projected_utilization_pct": proj_util,
                "estimated_exhaustion_date": None if pd.isna(row.estimated_exhaustion_date) else str(row.estimated_exhaustion_date),
                "recent_flagged_days_14d": flagged_cnt,
                "cost_growth_ratio_7d_vs_30d": growth_ratio,
                "quota_score": None if quota_c is None else round(quota_c, 4),
                "anomaly_score_component": round(anom_c, 4),
                "financial_score": round(fin_c, 4),
                "uncertainty_score": round(unc_c, 4),
                "risk_score": score,
                "severity": severity,
            }
        )

    return pd.DataFrame(rows).sort_values("risk_score", ascending=False, ignore_index=True)


def main() -> None:
    """CLI entrypoint for Sprint 8 risk scoring."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.risk_scoring.risk_calculator",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    det_path = settings.reports_metrics_dir / ANOMALY_DETECTIONS_FILENAME
    lim_path = settings.reports_metrics_dir / LIMIT_PREDICTIONS_CSV
    fc_path = settings.reports_metrics_dir / USAGE_FORECAST_OUTPUT_FILENAME

    for p in (det_path, lim_path, fc_path):
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")

    det_df = pd.read_csv(det_path, parse_dates=["date"])
    lim_df = pd.read_csv(lim_path)
    fc_df = pd.read_csv(fc_path)

    risk_df = build_risk_scores(det_df, lim_df, fc_df)

    csv_path = settings.reports_metrics_dir / RISK_SCORES_CSV
    json_path = settings.reports_metrics_dir / RISK_SCORES_JSON
    risk_df.to_csv(csv_path, index=False, encoding="utf-8")
    payload = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "thresholds": {"Low": "<25", "Medium": "25-49.99", "High": "50-74.99", "Critical": ">=75"},
        "scores": risk_df.where(risk_df.notna(), None).to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for r in risk_df.itertuples(index=False):
        logger.info(
            "%-18s | %-12s | score=%5.2f | severity=%-8s | status=%s | flagged_14d=%d",
            r.account_id,
            r.service,
            r.risk_score,
            r.severity,
            r.free_tier_status,
            r.recent_flagged_days_14d,
        )
    logger.info("Saved risk scores -> %s & %s", csv_path, json_path)


if __name__ == "__main__":
    main()