"""Deterministic, evidence-backed FinOps recommendation rules (Sprint 9)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from ml.config.constants import (
    SERVICE_DATA_TRANSFER,
    SERVICE_EC2,
    SERVICE_LAMBDA,
    SERVICE_S3,
)
from ml.recommendations.impact_estimator import (
    estimate_idle_ec2_monthly_savings,
    estimate_spike_excess_cost,
)


@dataclass(frozen=True)
class Recommendation:
    """Structured read-only cost optimization recommendation."""

    recommendation_id: str
    account_id: str
    service: str
    resource_id: str | None
    category: str
    severity: str
    problem: str
    evidence: dict[str, Any]
    suggested_action: str
    explanation: str
    estimated_impact_usd: float | None
    impact_basis: str
    automated_action_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _service_action_hint(service: str) -> str:
    """Return a concrete, read-only human investigation step per service."""
    hints = {
        SERVICE_EC2: "Review running instance types, schedules, and stop/right-size unused instances manually after owner confirmation.",
        SERVICE_S3: "Review bucket contents, enable lifecycle policies for stale logs/artifacts, and check storage class tiers.",
        SERVICE_LAMBDA: "Review invocation triggers, retry/DLQ configurations, timeout settings, and recent code deployments.",
        SERVICE_DATA_TRANSFER: "Review outbound internet traffic sources, consider caching/CDN (e.g., CloudFront), and check cross-region transfers.",
    }
    return hints.get(service, "Review recent service activity and billing breakdown manually.")


def evaluate_idle_ec2_rule(
    detections_df: pd.DataFrame,
    account_id: str,
    next_id: int,
) -> list[Recommendation]:
    """Flag EC2 resources running full hours with sustained low CPU (< 10%)."""
    recs: list[Recommendation] = []
    idle_df = detections_df[
        (detections_df["account_id"] == account_id)
        & (detections_df["service"] == SERVICE_EC2)
        & (detections_df["flag_idle_ec2_rule"].astype(bool))
    ]
    if idle_df.empty:
        return recs

    for resource_id, grp in idle_df.groupby("resource_id"):
        days_idle = int(len(grp))
        avg_cpu = round(float(grp["avg_cpu_utilization"].mean()), 2)
        avg_hrs = round(float(grp["usage_amount"].mean()), 2)
        impact = estimate_idle_ec2_monthly_savings(grp)
        severity = "High" if days_idle >= 7 and avg_cpu < 6.0 else "Medium"

        recs.append(
            Recommendation(
                recommendation_id=f"REC-{next_id:03d}",
                account_id=account_id,
                service=SERVICE_EC2,
                resource_id=str(resource_id),
                category="idle_resource",
                severity=severity,
                problem=f"Potentially idle EC2 instance '{resource_id}' detected ({days_idle} low-CPU days).",
                evidence={
                    "idle_days_observed": days_idle,
                    "avg_cpu_utilization_pct": avg_cpu,
                    "avg_daily_hours": avg_hrs,
                },
                suggested_action=(
                    f"Verify with the workload owner whether '{resource_id}' is still needed; "
                    "consider right-sizing or scheduling off-hours shutdowns. "
                    "(Manual review only — no automatic AWS action.)"
                ),
                explanation=(
                    f"The instance averaged {avg_hrs} hrs/day while CPU stayed at {avg_cpu}% "
                    f"over {days_idle} observed days, suggesting underutilized compute capacity."
                ),
                estimated_impact_usd=impact,
                impact_basis="Conservative 70% of extrapolated 30-day observed cost on idle days"
                if impact is not None
                else "Insufficient finalized cost data to estimate dollar impact",
            )
        )
        next_id += 1
    return recs


def evaluate_free_tier_rule(
    risk_row: Any,
    limit_row: Any,
    next_id: int,
) -> Recommendation | None:
    """Create a proactive recommendation for likely or upper-bound quota exhaustion."""
    status = str(limit_row.status)
    if status not in {"already_exhausted", "will_exhaust_likely", "at_risk_upper_bound"}:
        return None

    acct = str(limit_row.account_id)
    svc = str(limit_row.service)
    proj_util = None if pd.isna(limit_row.projected_utilization_pct) else float(limit_row.projected_utilization_pct)
    est_date = None if pd.isna(limit_row.estimated_exhaustion_date) else str(limit_row.estimated_exhaustion_date)
    early_date = None if pd.isna(limit_row.earliest_exhaustion_date) else str(limit_row.earliest_exhaustion_date)
    limit_val = None if pd.isna(limit_row.monthly_free_limit) else float(limit_row.monthly_free_limit)

    if status == "already_exhausted":
        problem = f"{svc} free-tier quota is already exhausted for {limit_row.billing_period}."
    elif status == "will_exhaust_likely":
        problem = (
            f"{svc} is projected to exhaust its monthly free-tier quota "
            f"around {est_date} ({proj_util:.1f}% projected utilization)."
        )
    else:
        problem = (
            f"{svc} may breach its free-tier quota under upper-bound forecast "
            f"uncertainty (earliest est.: {early_date}, point est.: {proj_util:.1f}%)."
        )

    return Recommendation(
        recommendation_id=f"REC-{next_id:03d}",
        account_id=acct,
        service=svc,
        resource_id=None,
        category="free_tier_limit",
        severity=str(risk_row.severity),
        problem=problem,
        evidence={
            "billing_period": str(limit_row.billing_period),
            "free_tier_status": status,
            "monthly_free_limit": limit_val,
            "usage_unit": str(limit_row.usage_unit),
            "projected_utilization_pct": proj_util,
            "estimated_exhaustion_date": est_date,
            "earliest_exhaustion_date": early_date,
            "risk_score": float(risk_row.risk_score),
        },
        suggested_action=f"{_service_action_hint(svc)} (Manual review only.)",
        explanation=(
            f"Forecasted {svc} consumption for {limit_row.billing_period} reaches or approaches "
            "this account's applicable free-tier allowance. Early review helps avoid unexpected overage billing."
        ),
        estimated_impact_usd=None,
        impact_basis="Depends on unit pricing after quota crossover and workload adjustments",
    )


def evaluate_anomaly_spike_rule(
    detections_df: pd.DataFrame,
    risk_row: Any,
    next_id: int,
) -> Recommendation | None:
    """Create a recommendation when recent high-precision usage/cost spikes occur."""
    acct = str(risk_row.account_id)
    svc = str(risk_row.service)
    if int(risk_row.recent_flagged_days_14d) == 0:
        return None

    svc_df = detections_df[
        (detections_df["account_id"] == acct) & (detections_df["service"] == svc)
    ].copy()
    svc_df["date"] = pd.to_datetime(svc_df["date"])
    cutoff = svc_df["date"].max() - pd.Timedelta(days=13)
    recent_df = svc_df[svc_df["date"] >= cutoff]

    spike_mask = recent_df["flag_usage_zscore"].astype(bool) | recent_df["flag_cost_rolling_z"].astype(bool)
    if not spike_mask.any():
        return None

    spike_dates = sorted(recent_df.loc[spike_mask, "date"].dt.strftime("%Y-%m-%d").unique().tolist())
    resource_id = str(recent_df.loc[spike_mask, "resource_id"].iloc[0])
    impact = estimate_spike_excess_cost(recent_df, spike_mask)

    return Recommendation(
        recommendation_id=f"REC-{next_id:03d}",
        account_id=acct,
        service=svc,
        resource_id=resource_id,
        category="anomaly_spike",
        severity=str(risk_row.severity),
        problem=f"Unusual recent {svc} usage/cost spike detected on {len(spike_dates)} day(s).",
        evidence={
            "spike_dates": spike_dates,
            "flagged_days_14d": int(spike_mask.sum()),
            "resource_id": resource_id,
            "risk_score": float(risk_row.risk_score),
        },
        suggested_action=f"{_service_action_hint(svc)} Check logs around {spike_dates[0]}. (Manual review only.)",
        explanation=(
            f"Observed values deviated sharply from historical {svc} behavior during the last 14 days. "
            "Statistical deviation indicates an unusual pattern, not a confirmed billing error."
        ),
        estimated_impact_usd=impact,
        impact_basis="Observed excess USD above recent normal median cost on flagged days"
        if impact is not None
        else "Insufficient finalized cost data on flagged days",
    )