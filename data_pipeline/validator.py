from __future__ import annotations

from typing import Any

SUPPORTED_SERVICES = {"EC2", "S3", "RDS", "Lambda", "EKS", "DataTransfer"}


def validate_etl_batch(
    records: list[dict[str, Any]],
    entitlements: list[dict[str, Any]] | None = None,
) -> None:
    """Validate normalized ETL telemetry records and entitlements before persistence."""
    if not records:
        raise ValueError("ETL batch cannot be empty")

    for idx, row in enumerate(records):
        svc = str(row.get("service", ""))
        if svc not in SUPPORTED_SERVICES:
            raise ValueError(f"Row {idx} has unsupported service '{svc}'")
        if float(row.get("usage_amount", -1.0)) < 0.0:
            raise ValueError(f"Row {idx} cannot have negative usage_amount")
        if row.get("metric_type") not in {"additive", "gauge"}:
            raise ValueError(f"Row {idx} has invalid metric_type '{row.get('metric_type')}'")
        if bool(row.get("is_billing_delayed")) and row.get("cost_usd") is not None:
            raise ValueError(f"Row {idx} has is_billing_delayed=True with non-null cost_usd")

    for idx, ent in enumerate(entitlements or []):
        svc = str(ent.get("service", ""))
        if svc not in SUPPORTED_SERVICES:
            raise ValueError(f"Entitlement {idx} has unsupported service '{svc}'")
