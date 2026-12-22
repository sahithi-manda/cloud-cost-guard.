from __future__ import annotations

from typing import Any, Iterable

from cloud.aws_client import AWSClientFactory, call_with_backoff

CE_SERVICE_MAP: dict[str, tuple[str, str, str]] = {
    "Amazon Elastic Compute Cloud - Compute": ("EC2", "instance-hours", "additive"),
    "Amazon Simple Storage Service": ("S3", "GB-month", "additive"),
    "AWS Lambda": ("Lambda", "requests", "additive"),
    "AWS Data Transfer": ("DataTransfer", "GB", "additive"),
    "Amazon Relational Database Service": ("RDS", "DB-hours", "additive"),
}


def parse_cost_explorer_pages(
    pages: Iterable[dict[str, Any]],
    account_id: str,
    region: str = "us-east-1",
    environment: str = "prod",
) -> list[dict[str, Any]]:
    """Normalize paginated AWS Cost Explorer GetCostAndUsage responses into daily rows."""
    records: list[dict[str, Any]] = []
    for page in pages:
        for bucket in page.get("ResultsByTime", []):
            date_str = str(bucket["TimePeriod"]["Start"])[:10]
            is_estimated = bool(bucket.get("Estimated", False))
            for group in bucket.get("Groups", []):
                keys = group.get("Keys", [])
                raw_svc = str(keys[0]) if keys else "Unknown"
                mapped = CE_SERVICE_MAP.get(raw_svc)
                if mapped is None:
                    continue
                svc_name, default_unit, metric_type = mapped
                usage_type = str(keys[1]) if len(keys) > 1 else None
                metrics = group.get("Metrics", {})
                usage_val = float(metrics.get("UsageQuantity", {}).get("Amount", 0.0))
                raw_cost = metrics.get("UnblendedCost", {}).get("Amount")
                currency = str(metrics.get("UnblendedCost", {}).get("Unit", "USD"))

                if is_estimated or raw_cost is None:
                    cost_usd: float | None = None
                    delayed = True
                else:
                    cost_usd = round(float(raw_cost), 4)
                    delayed = False

                records.append(
                    {
                        "date": date_str,
                        "billing_period": date_str[:7],
                        "account_id": account_id,
                        "region": region,
                        "environment": environment,
                        "service": svc_name,
                        "resource_id": f"{svc_name.lower()}-{region}-{usage_type or 'usage'}",
                        "usage_type": usage_type,
                        "usage_amount": round(max(0.0, usage_val), 4),
                        "usage_unit": default_unit,
                        "metric_type": metric_type,
                        "cost_usd": cost_usd,
                        "currency": currency,
                        "is_billing_delayed": delayed,
                        "avg_cpu_utilization": 50.0 if svc_name in {"EC2", "RDS"} else None,
                    }
                )
    return records


def collect_cost_explorer_daily(
    factory: AWSClientFactory,
    account_id: str,
    start_date: str,
    end_date: str,
    region: str = "us-east-1",
    environment: str = "prod",
) -> list[dict[str, Any]]:
    """Fetch paginated daily usage and cost breakdown from AWS Cost Explorer."""
    ce = factory.client("ce", region_name="us-east-1")
    pages: list[dict[str, Any]] = []
    next_token: str | None = None

    while True:
        kwargs: dict[str, Any] = {
            "TimePeriod": {"Start": start_date, "End": end_date},
            "Granularity": "DAILY",
            "Metrics": ["UnblendedCost", "UsageQuantity"],
            "GroupBy": [
                {"Type": "DIMENSION", "Key": "SERVICE"},
                {"Type": "DIMENSION", "Key": "USAGE_TYPE"},
            ],
        }
        if next_token:
            kwargs["NextPageToken"] = next_token
        resp = call_with_backoff(ce.get_cost_and_usage, **kwargs)
        pages.append(resp)
        next_token = resp.get("NextPageToken")
        if not next_token:
            break

    return parse_cost_explorer_pages(pages, account_id=account_id, region=region, environment=environment)
