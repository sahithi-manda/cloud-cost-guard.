from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from cloud_cost_guard.config import HOURS_PER_MONTH
from cloud_cost_guard.data.preprocess import infer_step_hours
from cloud_cost_guard.data.schema import AnomalyType


@dataclass(frozen=True)
class ActionPlaybook:
    """Remediation playbook template for a detected FinOps incident type."""

    title: str
    action: str
    rationale_template: str


@dataclass(frozen=True)
class CostRecommendation:
    """Actionable, explainable cost optimization recommendation for one resource incident."""

    resource_id: str
    service: str
    region: str
    environment: str
    incident_type: str
    severity: str
    title: str
    action: str
    explanation: str
    drivers: tuple[str, ...]
    hours_flagged: int
    observed_waste_usd: float
    estimated_monthly_savings_usd: float
    first_seen: str
    last_seen: str
    savings_estimated: bool = True


PLAYBOOKS: dict[str, ActionPlaybook] = {
    AnomalyType.IDLE_RESOURCE.value: ActionPlaybook(
        title="Stop or Right-Size Idle Compute Instance",
        action=(
            "Schedule non-production auto-stop outside business hours or downsize instance type; "
            "terminate if owner confirms it is unused."
        ),
        rationale_template=(
            "Sustained low CPU utilization ({avg_cpu:.1f}%) while paying continuous compute charges."
        ),
    ),
    AnomalyType.CRYPTO_MINING_SPIKE.value: ActionPlaybook(
        title="Investigate Compromised Compute / High-CPU Spike",
        action=(
            "Inspect running processes/containers, rotate potentially exposed IAM credentials, "
            "and isolate the affected instance security group."
        ),
        rationale_template=(
            "CPU surged to {avg_cpu:.1f}% alongside {cost_multiplier:.1f}x baseline hourly spend."
        ),
    ),
    AnomalyType.STORAGE_RUNAWAY.value: ActionPlaybook(
        title="Audit S3 Bucket Growth & Outbound Egress Spike",
        action=(
            "Audit debug logs/ETL pipelines for runaway uploads, apply S3 Lifecycle expiration rules, "
            "and block unexpected cross-region or internet egress."
        ),
        rationale_template=(
            "S3 spend jumped {cost_multiplier:.1f}x with outbound network traffic peaking at "
            "{max_net_ratio:.1f}x baseline."
        ),
    ),
    AnomalyType.AUTOSCALING_BURST.value: ActionPlaybook(
        title="Throttle Runaway Autoscaling / Retry Storm",
        action=(
            "Check upstream retry loops or dead-letter queues, enforce max concurrency/node caps, "
            "and set CloudWatch spend alarms."
        ),
        rationale_template=(
            "Elastic workload spend spiked {cost_multiplier:.1f}x above its 24h rolling baseline."
        ),
    ),
}

DEFAULT_PLAYBOOK = ActionPlaybook(
    title="Review Unexpected Cloud Spend Anomaly",
    action="Inspect recent resource configuration changes and billing breakdown in AWS Cost Explorer.",
    rationale_template="Hourly spend reached {cost_multiplier:.1f}x its 24h rolling baseline.",
)


def _compute_severity(monthly_savings_usd: float, incident_type: str) -> str:
    if incident_type == AnomalyType.CRYPTO_MINING_SPIKE.value:
        return "critical"
    if monthly_savings_usd >= 100.0:
        return "high"
    if monthly_savings_usd >= 25.0:
        return "medium"
    return "low"


def _estimate_savings(
    group: pd.DataFrame,
    incident_type: str,
    step_hours: float = 1.0,
) -> tuple[float, float]:
    costs = group["cost_usd"].to_numpy(dtype=float)
    if incident_type == AnomalyType.IDLE_RESOURCE.value:
        waste_series = costs
    else:
        baselines = group["cost_roll_mean_24h"].to_numpy(dtype=float)
        waste_series = np.maximum(costs - baselines, 0.0)

    observed_waste = float(np.sum(waste_series))
    monthly_multiplier = HOURS_PER_MONTH / max(step_hours, 1.0)
    monthly_savings = float(np.mean(waste_series) * monthly_multiplier)
    return round(observed_waste, 2), round(monthly_savings, 2)


def _build_drivers(
    group: pd.DataFrame,
    hours: int,
    step_hours: float = 1.0,
) -> tuple[tuple[str, ...], dict[str, float]]:
    avg_cost = float(group["cost_usd"].mean())
    baseline_cost = max(float(group["cost_roll_mean_24h"].mean()), 1e-4)
    cost_multiplier = avg_cost / baseline_cost
    unit = "/day" if step_hours >= 20.0 else "/hr"

    has_cpu = int(group["has_cpu_metric"].iloc[0]) == 1
    avg_cpu = float(group["cpu_utilization_pct"].mean()) if has_cpu else 0.0
    avg_cost_per_cpu = float(group["cost_per_cpu"].mean()) if has_cpu else 0.0
    max_net_ratio = float(group["network_ratio_24h"].max())
    max_score = float(group["anomaly_score"].max())

    drivers = [
        f"Spend averaged ${avg_cost:.2f}{unit} vs ${baseline_cost:.2f}{unit} baseline ({cost_multiplier:.1f}x)",
        f"Peak outbound network ratio reached {max_net_ratio:.1f}x baseline",
        f"Peak ML anomaly score: {max_score:.3f} over {hours} flagged hour(s)",
    ]
    if has_cpu:
        drivers.insert(
            1,
            f"Average CPU utilization: {avg_cpu:.1f}% (cost per CPU%: ${avg_cost_per_cpu:.3f})",
        )

    metrics = {
        "avg_cpu": avg_cpu,
        "cost_multiplier": cost_multiplier,
        "max_net_ratio": max_net_ratio,
    }
    return tuple(drivers), metrics


def generate_recommendations(
    annotated_df: pd.DataFrame,
    min_hours: int = 1,
) -> list[CostRecommendation]:
    """Convert row-level anomaly detections into prioritized, explainable recommendations."""
    required = {
        "resource_id",
        "predicted_anomaly",
        "predicted_type",
        "cost_usd",
        "cost_roll_mean_24h",
        "has_cpu_metric",
        "cpu_utilization_pct",
        "cost_per_cpu",
        "network_ratio_24h",
        "anomaly_score",
    }
    missing = sorted(required - set(annotated_df.columns))
    if missing:
        raise ValueError(f"Missing required columns for recommendations: {missing}")

    flagged = annotated_df[annotated_df["predicted_anomaly"].astype(bool)].copy()
    if flagged.empty:
        return []

    step_hours = infer_step_hours(annotated_df["timestamp"]) if "timestamp" in annotated_df.columns else 1.0
    hours_per_row = int(round(step_hours))

    recommendations: list[CostRecommendation] = []
    for (resource_id, incident_type), group in flagged.groupby(["resource_id", "predicted_type"]):
        inc_type = str(incident_type)
        hours = int(len(group) * hours_per_row)
        if inc_type == AnomalyType.NONE.value or hours < min_hours:
            continue

        all_delayed = (
            bool(group["is_billing_delayed"].astype(bool).all())
            if "is_billing_delayed" in group.columns
            else False
        )
        has_cost_data = (not all_delayed) and float(group["cost_usd"].sum()) > 0.0
        if has_cost_data:
            observed_waste, monthly_savings = _estimate_savings(group, inc_type, step_hours=step_hours)
        else:
            observed_waste, monthly_savings = 0.0, 0.0

        drivers, metrics = _build_drivers(group, hours, step_hours=step_hours)
        if not has_cost_data:
            drivers = drivers + ("Cost savings omitted due to delayed or zero billing data.",)
        playbook = PLAYBOOKS.get(inc_type, DEFAULT_PLAYBOOK)

        first_seen = (
            pd.to_datetime(group["timestamp"].min(), utc=True).isoformat()
            if "timestamp" in group.columns
            else ""
        )
        last_seen = (
            pd.to_datetime(group["timestamp"].max(), utc=True).isoformat()
            if "timestamp" in group.columns
            else ""
        )

        recommendations.append(
            CostRecommendation(
                resource_id=str(resource_id),
                service=str(group["service"].iloc[0]) if "service" in group.columns else "unknown",
                region=str(group["region"].iloc[0]) if "region" in group.columns else "unknown",
                environment=(
                    str(group["environment"].iloc[0]) if "environment" in group.columns else "unknown"
                ),
                incident_type=inc_type,
                severity=_compute_severity(monthly_savings, inc_type),
                title=playbook.title,
                action=playbook.action,
                explanation=playbook.rationale_template.format(**metrics),
                drivers=drivers,
                hours_flagged=hours,
                observed_waste_usd=observed_waste,
                estimated_monthly_savings_usd=monthly_savings,
                first_seen=first_seen,
                last_seen=last_seen,
                savings_estimated=has_cost_data,
            )
        )

    recommendations.sort(key=lambda r: r.estimated_monthly_savings_usd, reverse=True)
    return recommendations


class RecommendationReport(BaseModel):
    """Account-level FinOps recommendation summary formatted for API responses."""

    model_config = ConfigDict(frozen=True)

    automated_action_allowed: bool = False
    disclaimer: str = (
        "Read-only FinOps advisory recommendations; verify resource ownership before making changes."
    )
    total_recommendations: int
    critical_count: int
    high_count: int
    total_observed_waste_usd: float
    total_estimated_monthly_savings_usd: float
    recommendations: list[CostRecommendation]


def build_recommendation_report(
    annotated_df: pd.DataFrame,
    min_hours: int = 2,
    min_waste_usd: float = 1.0,
) -> RecommendationReport:
    """Filter immaterial noise and aggregate recommendations into an executive report."""
    all_recs = generate_recommendations(annotated_df, min_hours=min_hours)
    filtered = [rec for rec in all_recs if rec.observed_waste_usd >= min_waste_usd]

    return RecommendationReport(
        total_recommendations=len(filtered),
        critical_count=sum(1 for rec in filtered if rec.severity == "critical"),
        high_count=sum(1 for rec in filtered if rec.severity == "high"),
        total_observed_waste_usd=round(sum(rec.observed_waste_usd for rec in filtered), 2),
        total_estimated_monthly_savings_usd=round(
            sum(rec.estimated_monthly_savings_usd for rec in filtered), 2
        ),
        recommendations=filtered,
    )


if __name__ == "__main__":
    from cloud_cost_guard.models.anomaly_detector import load_detector

    hourly_df = pd.read_csv("data/processed/features_hourly.csv")
    hourly_df["timestamp"] = pd.to_datetime(hourly_df["timestamp"], utc=True)

    detector = load_detector("models/artifacts/hybrid_detector.joblib")
    annotated = detector.detect(hourly_df)
    report = build_recommendation_report(annotated, min_hours=2, min_waste_usd=1.0)

    print(
        f"Summary: {report.total_recommendations} recommendations | "
        f"Critical: {report.critical_count} | High: {report.high_count} | "
        f"Total Waste: ${report.total_observed_waste_usd:.2f} | "
        f"Est. Monthly Savings: ${report.total_estimated_monthly_savings_usd:.2f}"
    )
    print(report.model_dump_json(indent=2))