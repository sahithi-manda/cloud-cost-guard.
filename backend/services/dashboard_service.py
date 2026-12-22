from __future__ import annotations

from collections import defaultdict
from typing import Any

from backend.schemas import DashboardResponse
from cloud_cost_guard.integrations.ml_client import MLClientError, MLServiceClient
from database.repositories.store import CostGuardRepository


def build_dashboard_summary(
    repo: CostGuardRepository,
    ml_client: MLServiceClient,
    user_id: str,
    account_id: str | None = None,
) -> DashboardResponse:
    """Aggregate DB spend/alerts/recommendations and enrich with live ML predictions."""
    accounts = repo.list_cloud_accounts(user_id)
    target_accounts = (
        [a for a in accounts if a.id == account_id] if account_id else accounts
    )

    all_costs: list[dict[str, Any]] = []
    all_alerts: list[dict[str, Any]] = []
    all_recs: list[dict[str, Any]] = []
    for acct in target_accounts:
        all_costs.extend(repo.list_costs(acct.id))
        all_alerts.extend(repo.list_alerts(acct.id))
        all_recs.extend(repo.list_recommendations(acct.id))

    daily_totals: dict[str, float] = defaultdict(float)
    for row in all_costs:
        if not row["is_billing_delayed"] and row["cost_usd"] is not None:
            daily_totals[str(row["snapshot_date"])] += float(row["cost_usd"])

    daily_trend = [
        {"date": d, "total_cost_usd": round(daily_totals[d], 4)}
        for d in sorted(daily_totals)
    ]
    total_spend = round(sum(item["total_cost_usd"] for item in daily_trend), 2)

    ml_status = "unavailable"
    forecasts: list[dict[str, Any]] = []
    cost_forecast: list[dict[str, Any]] = []
    cost_explanation = ""
    risk_score = 0.0
    risk_tier = "low"

    primary_account = target_accounts[0] if target_accounts else None
    try:
        health = ml_client.health()
        ml_status = str(health.get("status", "ok"))
        if primary_account is not None:
            records, entitlements = repo.build_ml_payload_for_account(primary_account.id)
            if records:
                ft_res = ml_client.free_tier_prediction(records, entitlements=entitlements)
                forecasts = ft_res.get("forecasts", [])
                risk_res = ml_client.risk_score(records, entitlements=entitlements)
                risk_score = float(risk_res.get("overall_score", 0.0))
                risk_tier = str(risk_res.get("risk_tier", "low"))
            if len(daily_trend) >= 5:
                fc_res = ml_client.forecast(horizon=7, model="arima", daily_history=daily_trend)
                cost_forecast = fc_res.get("forecast", [])
                cost_explanation = str(fc_res.get("explanation", ""))
    except MLClientError:
        ml_status = "degraded"

    applicable_utils = [
        float(f["utilization_pct"])
        for f in forecasts
        if f.get("status") != "NOT_APPLICABLE"
    ]
    overall_util = round(max(applicable_utils), 2) if applicable_utils else 0.0

    rem_days = [
        float(f["expected_days_remaining"])
        for f in forecasts
        if f.get("expected_days_remaining") is not None and f.get("status") != "EXCEEDED"
    ]
    min_exhaustion = min(rem_days) if rem_days else None

    monthly_savings = round(
        sum(float(r.get("estimated_monthly_savings_usd", 0.0)) for r in all_recs), 2
    )

    return DashboardResponse(
        total_accounts=len(accounts),
        total_spend_usd=total_spend,
        overall_utilization_pct=overall_util,
        predicted_exhaustion_days=min_exhaustion,
        risk_score=risk_score,
        risk_tier=risk_tier,
        active_alerts_count=len(all_alerts),
        recommendations_count=len(all_recs),
        estimated_monthly_savings_usd=monthly_savings,
        ml_service_status=ml_status,
        free_tier_forecasts=forecasts,
        cost_forecast=cost_forecast,
        cost_forecast_explanation=cost_explanation,
        daily_spend_trend=daily_trend,
        alerts=all_alerts,
        recommendations=all_recs,
    )
