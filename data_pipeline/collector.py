from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from cloud.aws_client import AWSClientFactory
from cloud.cloudwatch_collector import collect_cloudwatch_metrics
from cloud.cost_explorer import collect_cost_explorer_daily
from cloud.free_tier_collector import collect_free_tier_entitlements
from cloud.resource_inventory import collect_resource_inventory
from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import clean_usage_data


def _generate_demo_daily_telemetry(
    aws_account_id: str,
    region: str,
    environment: str,
    free_tier_type: str,
    days: int = 14,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_df = clean_usage_data(generate_usage_dataset(days=days, account_id=aws_account_id))
    raw_df["date"] = pd.to_datetime(raw_df["timestamp"], utc=True).dt.strftime("%Y-%m-%d")

    records: list[dict[str, Any]] = []
    for (snap_date, resource_id, service, unit), group in raw_df.groupby(
        ["date", "resource_id", "service", "usage_unit"], sort=True
    ):
        svc = str(service)
        is_s3 = svc == "S3"
        records.append(
            {
                "date": str(snap_date),
                "billing_period": str(snap_date)[:7],
                "account_id": aws_account_id,
                "region": str(group["region"].iloc[0]) or region,
                "environment": str(group["environment"].iloc[0]) or environment,
                "service": svc,
                "resource_id": str(resource_id),
                "usage_type": None,
                "usage_amount": round(float(group["usage_qty"].sum()), 4),
                "usage_unit": str(unit),
                "metric_type": "gauge" if is_s3 else "additive",
                "cost_usd": round(float(group["cost_usd"].sum()), 4),
                "currency": "USD",
                "is_billing_delayed": False,
                "avg_cpu_utilization": (
                    round(float(group["cpu_utilization_pct"].mean()), 2)
                    if svc in {"EC2", "RDS", "EKS"}
                    else None
                ),
                "network_out_gb": round(float(group["network_out_gb"].sum()), 4),
            }
        )

    applicable = free_tier_type != "none"
    entitlements = [
        {
            "service": "EC2",
            "usage_unit": "vCPU-hours",
            "free_tier_type": free_tier_type,
            "free_tier_applicable": applicable,
            "monthly_free_limit": 750.0 if applicable else None,
            "metric_type": "additive",
        },
        {
            "service": "S3",
            "usage_unit": "GB-month",
            "free_tier_type": free_tier_type,
            "free_tier_applicable": applicable,
            "monthly_free_limit": 5.0 if applicable else None,
            "metric_type": "gauge",
        },
        {
            "service": "Lambda",
            "usage_unit": "1M-requests",
            "free_tier_type": "always_free" if applicable else "none",
            "free_tier_applicable": applicable,
            "monthly_free_limit": 1.0 if applicable else None,
            "metric_type": "additive",
        },
        {
            "service": "DataTransfer",
            "usage_unit": "GB",
            "free_tier_type": "always_free" if applicable else "none",
            "free_tier_applicable": applicable,
            "monthly_free_limit": 100.0 if applicable else None,
            "metric_type": "additive",
        },
    ]
    return records, entitlements


def collect_account_telemetry(
    aws_account_id: str,
    role_arn: str,
    external_id: str | None = None,
    region: str = "us-east-1",
    environment: str = "prod",
    free_tier_type: str = "12_month_free",
    use_demo_data: bool = True,
    days: int = 14,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect daily usage, cost, and entitlements via demo simulator or live AWS APIs."""
    if use_demo_data:
        return _generate_demo_daily_telemetry(
            aws_account_id=aws_account_id,
            region=region,
            environment=environment,
            free_tier_type=free_tier_type,
            days=days,
        )

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    factory = AWSClientFactory(role_arn=role_arn, external_id=external_id, region_name=region)

    ce_rows = collect_cost_explorer_daily(
        factory,
        account_id=aws_account_id,
        start_date=start_dt.date().isoformat(),
        end_date=end_dt.date().isoformat(),
        region=region,
        environment=environment,
    )
    inventory = collect_resource_inventory(factory, region=region)
    cw_metrics = collect_cloudwatch_metrics(
        factory,
        instance_ids=inventory["ec2_instances"][:20],
        bucket_names=inventory["s3_buckets"][:20],
        start_time=start_dt,
        end_time=end_dt,
        region=region,
    )
    for row in ce_rows:
        cw = cw_metrics.get((row["resource_id"], row["date"]))
        if cw:
            if "avg_cpu_utilization" in cw:
                row["avg_cpu_utilization"] = cw["avg_cpu_utilization"]
            if "network_out_gb" in cw:
                row["network_out_gb"] = cw["network_out_gb"]
            if row["service"] == "S3" and "s3_storage_gb" in cw:
                row["usage_amount"] = cw["s3_storage_gb"]
                row["usage_unit"] = "GB"
                row["metric_type"] = "gauge"

    entitlements = collect_free_tier_entitlements(factory, account_free_tier_type=free_tier_type)
    return ce_rows, entitlements
