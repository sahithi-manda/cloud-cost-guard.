from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from cloud_cost_guard.data.schema import AnomalyType
from cloud_cost_guard.models.free_tier import (
    FreeTierForecast,
    forecast_all_free_tier_services,
)


class ResourceRisk(BaseModel):
    """Interpretable 0-100 risk score for a single cloud resource."""

    model_config = ConfigDict(frozen=True)

    resource_id: str
    service: str
    risk_score: float
    risk_tier: str
    anomaly_hours: int
    observed_waste_usd: float
    top_reason: str


class RiskScoreReport(BaseModel):
    """Account-level 0-100 Cloud Cost Guard risk report."""

    model_config = ConfigDict(frozen=True)

    overall_score: float
    risk_tier: str
    component_scores: dict[str, float]
    summary: str
    top_risky_resources: list[ResourceRisk]


def _score_to_tier(score: float) -> str:
    if score >= 75.0:
        return "critical"
    if score >= 50.0:
        return "high"
    if score >= 25.0:
        return "medium"
    return "low"


def _compute_free_tier_risk(forecasts: list[FreeTierForecast]) -> float:
    if not forecasts:
        return 0.0
    exceeded = sum(1 for f in forecasts if f.status == "EXCEEDED")
    at_risk = sum(1 for f in forecasts if f.status == "AT_RISK")
    max_util = min(max(f.utilization_pct for f in forecasts), 100.0)
    raw = exceeded * 12.0 + at_risk * 10.0 + (max_util / 100.0) * 15.0
    return round(min(35.0, raw), 2)


def _compute_anomaly_risk(annotated_df: pd.DataFrame) -> float:
    flagged = annotated_df[annotated_df["predicted_anomaly"].astype(bool)]
    if flagged.empty:
        return 0.0

    anomaly_rate_pct = (len(flagged) / len(annotated_df)) * 100.0
    rate_pts = min(15.0, anomaly_rate_pct * 3.0)

    types = set(flagged["predicted_type"].astype(str)) - {AnomalyType.NONE.value}
    has_crypto = AnomalyType.CRYPTO_MINING_SPIKE.value in types
    severity_pts = (12.0 if has_crypto else 0.0) + min(8.0, len(types) * 3.0)
    return round(min(35.0, rate_pts + severity_pts), 2)


def _compute_spend_velocity_risk(annotated_df: pd.DataFrame) -> float:
    if "cost_roll_mean_24h" not in annotated_df.columns:
        return 0.0
    actual_mean = float(annotated_df["cost_usd"].mean())
    baseline_mean = max(float(annotated_df["cost_roll_mean_24h"].mean()), 1e-4)
    ratio = actual_mean / baseline_mean
    raw = max(0.0, (ratio - 1.0) * 30.0)
    return round(min(30.0, raw), 2)


def _score_resources(annotated_df: pd.DataFrame) -> list[ResourceRisk]:
    items: list[ResourceRisk] = []
    for resource_id, group in annotated_df.groupby("resource_id"):
        flagged = group[group["predicted_anomaly"].astype(bool)]
        anomaly_hours = int(len(flagged))
        if anomaly_hours == 0:
            continue

        service = str(group["service"].iloc[0]) if "service" in group.columns else "unknown"
        types = flagged["predicted_type"].astype(str)
        has_crypto = (types == AnomalyType.CRYPTO_MINING_SPIKE.value).any()
        has_idle = (types == AnomalyType.IDLE_RESOURCE.value).any()

        costs = flagged["cost_usd"].to_numpy(dtype=float)
        if has_idle and "cost_roll_mean_24h" not in flagged.columns:
            waste = float(np.sum(costs))
        elif has_idle:
            idle_mask = types.to_numpy() == AnomalyType.IDLE_RESOURCE.value
            baselines = flagged["cost_roll_mean_24h"].to_numpy(dtype=float)
            waste_arr = np.where(idle_mask, costs, np.maximum(costs - baselines, 0.0))
            waste = float(np.sum(waste_arr))
        else:
            baselines = (
                flagged["cost_roll_mean_24h"].to_numpy(dtype=float)
                if "cost_roll_mean_24h" in flagged.columns
                else np.zeros_like(costs)
            )
            waste = float(np.sum(np.maximum(costs - baselines, 0.0)))

        rate_pts = min(40.0, (anomaly_hours / len(group)) * 200.0)
        waste_pts = min(30.0, waste * 1.5)
        sev_pts = 30.0 if has_crypto else 15.0
        score = round(min(100.0, rate_pts + waste_pts + sev_pts), 1)

        dominant_type = str(types.value_counts().index[0])
        items.append(
            ResourceRisk(
                resource_id=str(resource_id),
                service=service,
                risk_score=score,
                risk_tier=_score_to_tier(score),
                anomaly_hours=anomaly_hours,
                observed_waste_usd=round(waste, 2),
                top_reason=f"{dominant_type} flagged across {anomaly_hours} hour(s)",
            )
        )

    items.sort(key=lambda r: r.risk_score, reverse=True)
    return items


def compute_risk_score(
    annotated_df: pd.DataFrame,
    free_tier_forecasts: list[FreeTierForecast] | None = None,
) -> RiskScoreReport:
    """Compute an interpretable 0-100 risk score across quotas, anomalies, and spend burn."""
    if annotated_df.empty:
        raise ValueError("Cannot compute risk score on an empty DataFrame")

    required = {"resource_id", "cost_usd", "predicted_anomaly", "predicted_type"}
    missing = sorted(required - set(annotated_df.columns))
    if missing:
        raise ValueError(f"Missing required columns for risk scoring: {missing}")

    forecasts = (
        free_tier_forecasts
        if free_tier_forecasts is not None
        else forecast_all_free_tier_services(annotated_df)
    )
    ft_risk = _compute_free_tier_risk(forecasts)
    anom_risk = _compute_anomaly_risk(annotated_df)
    burn_risk = _compute_spend_velocity_risk(annotated_df)

    overall = round(min(100.0, ft_risk + anom_risk + burn_risk), 1)
    tier = _score_to_tier(overall)
    resources = _score_resources(annotated_df)

    summary = (
        f"Overall {tier.upper()} risk ({overall}/100): "
        f"free-tier={ft_risk}/35, anomaly={anom_risk}/35, spend-velocity={burn_risk}/30."
    )
    return RiskScoreReport(
        overall_score=overall,
        risk_tier=tier,
        component_scores={
            "free_tier_risk": ft_risk,
            "anomaly_risk": anom_risk,
            "spend_velocity_risk": burn_risk,
        },
        summary=summary,
        top_risky_resources=resources,
    )
