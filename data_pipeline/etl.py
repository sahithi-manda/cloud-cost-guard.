from __future__ import annotations

from typing import Any

COMPUTE_NAMES = {"EC2", "RDS", "EKS"}


def normalize_and_deduplicate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize ETL daily records, deduplicate snapshots, and preserve delayed billing flags."""
    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in records:
        row = dict(raw)
        snap_date = str(row.get("date") or row.get("timestamp", ""))[:10]
        service = str(row["service"]).strip()
        resource_id = str(row["resource_id"]).strip()

        is_delayed = bool(row.get("is_billing_delayed", False)) or row.get("cost_usd") is None
        cost_usd = None if is_delayed else max(0.0, float(row["cost_usd"]))

        cpu = row.get("avg_cpu_utilization")
        if service in COMPUTE_NAMES and cpu is None:
            cpu = 0.0
        elif service not in COMPUTE_NAMES:
            cpu = None

        normalized = {
            "date": snap_date,
            "billing_period": str(row.get("billing_period") or snap_date[:7]),
            "account_id": str(row["account_id"]),
            "region": str(row.get("region", "us-east-1")),
            "environment": str(row.get("environment", "prod")),
            "service": service,
            "resource_id": resource_id,
            "usage_type": row.get("usage_type"),
            "usage_amount": max(0.0, float(row.get("usage_amount", 0.0))),
            "usage_unit": str(row.get("usage_unit", "units")),
            "metric_type": str(row.get("metric_type", "additive")),
            "cost_usd": cost_usd,
            "currency": str(row.get("currency", "USD")),
            "is_billing_delayed": is_delayed,
            "avg_cpu_utilization": None if cpu is None else min(100.0, max(0.0, float(cpu))),
            "network_out_gb": max(0.0, float(row.get("network_out_gb", 0.0))),
        }
        deduped[(snap_date, resource_id, service)] = normalized

    return [deduped[k] for k in sorted(deduped)]
