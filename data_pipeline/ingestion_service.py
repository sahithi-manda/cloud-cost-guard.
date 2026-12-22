from __future__ import annotations

from typing import Any

from cloud_cost_guard.integrations.ml_client import MLServiceClient
from data_pipeline.collector import collect_account_telemetry
from data_pipeline.etl import normalize_and_deduplicate
from data_pipeline.validator import validate_etl_batch
from database.repositories.store import CostGuardRepository
from notifications.dispatcher import NotificationDispatcher


def _build_alerts_from_ml(
    free_tier_resp: dict[str, Any],
    recs_resp: dict[str, Any],
    risk_resp: dict[str, Any],
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    overall_score = float(risk_resp.get("overall_score", 0.0))

    for item in free_tier_resp.get("forecasts", []):
        status = item.get("status")
        if status in {"AT_RISK", "EXCEEDED"}:
            alerts.append(
                {
                    "service": item["service"],
                    "resource_id": None,
                    "severity": "critical" if status == "EXCEEDED" else "high",
                    "alert_type": f"free_tier_{status.lower()}",
                    "title": f"{item['service']} Free Tier {status}",
                    "message": item["alert_message"],
                    "risk_score": overall_score,
                }
            )

    for rec in recs_resp.get("recommendations", []):
        alerts.append(
            {
                "service": rec["service"],
                "resource_id": rec["resource_id"],
                "severity": rec["severity"],
                "alert_type": rec["incident_type"],
                "title": rec["title"],
                "message": f"{rec['explanation']} Suggested action: {rec['action']}",
                "risk_score": overall_score,
            }
        )
    return alerts


def sync_account_pipeline(
    repo: CostGuardRepository,
    ml_client: MLServiceClient,
    cloud_account_id: str,
    dispatcher: NotificationDispatcher | None = None,
    use_demo_data: bool = True,
    days: int = 14,
) -> dict[str, Any]:
    """Run collect -> ETL -> DB upsert -> ML inference -> alert dispatch for one account."""
    account = repo.get_cloud_account(cloud_account_id)
    if account is None:
        raise ValueError(f"Cloud account '{cloud_account_id}' not found")

    raw_records, raw_entitlements = collect_account_telemetry(
        aws_account_id=account.aws_account_id,
        role_arn=account.role_arn,
        external_id=account.external_id,
        region=account.region,
        environment=account.environment,
        free_tier_type=account.free_tier_type,
        use_demo_data=use_demo_data,
        days=days,
    )
    clean_records = normalize_and_deduplicate(raw_records)
    validate_etl_batch(clean_records, raw_entitlements)

    repo.upsert_daily_snapshots(account.id, clean_records)
    repo.upsert_free_tier_limits(account.id, raw_entitlements)
    repo.mark_account_synced(account.id)

    ml_records, ml_entitlements = repo.build_ml_payload_for_account(account.id)
    ml_payload_records = [
        {k: v for k, v in rec.items() if k != "network_out_gb"}
        | {"network_out_gb": rec.get("network_out_gb", 0.0)}
        for rec in ml_records
    ]

    free_tier_resp = ml_client.free_tier_prediction(
        usage_records=ml_payload_records,
        entitlements=ml_entitlements,
    )
    anomalies_resp = ml_client.detect_anomalies(ml_payload_records)
    risk_resp = ml_client.risk_score(
        usage_records=ml_payload_records,
        entitlements=ml_entitlements,
    )
    recs_resp = ml_client.recommendations(ml_payload_records, min_hours=1, min_waste_usd=0.0)

    alerts = _build_alerts_from_ml(free_tier_resp, recs_resp, risk_resp)
    repo.replace_alerts(account.id, alerts)
    repo.replace_recommendations(account.id, recs_resp.get("recommendations", []))

    notif_receipts: list[dict[str, Any]] = []
    if dispatcher is not None:
        settings = repo.get_notification_settings(account.user_id)
        notif_receipts = dispatcher.dispatch(account.account_alias, alerts, settings)

    return {
        "cloud_account_id": account.id,
        "aws_account_id": account.aws_account_id,
        "records_ingested": len(clean_records),
        "anomaly_count": int(anomalies_resp.get("anomaly_count", 0)),
        "risk_score": risk_resp.get("overall_score", 0.0),
        "risk_tier": risk_resp.get("risk_tier", "low"),
        "alerts_generated": len(alerts),
        "recommendations_saved": len(recs_resp.get("recommendations", [])),
        "notifications": notif_receipts,
        "free_tier_forecasts": free_tier_resp.get("forecasts", []),
    }
