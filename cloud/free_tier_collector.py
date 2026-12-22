from __future__ import annotations

from typing import Any, Iterable

from cloud.aws_client import AWSClientFactory, call_with_backoff

FREETIER_SERVICE_MAP: dict[str, tuple[str, str]] = {
    "AmazonEC2": ("EC2", "additive"),
    "AmazonS3": ("S3", "gauge"),
    "AWSLambda": ("Lambda", "additive"),
    "AWSDataTransfer": ("DataTransfer", "additive"),
    "AmazonRDS": ("RDS", "additive"),
}


def parse_free_tier_pages(
    pages: Iterable[dict[str, Any]],
    account_free_tier_type: str = "12_month_free",
) -> list[dict[str, Any]]:
    """Normalize AWS GetFreeTierUsage API entries into ServiceEntitlement dicts."""
    if account_free_tier_type == "none":
        return [
            {
                "service": svc,
                "usage_unit": "GB" if svc in {"S3", "DataTransfer"} else "instance-hours",
                "free_tier_type": "none",
                "free_tier_applicable": False,
                "monthly_free_limit": None,
                "metric_type": mtype,
            }
            for svc, mtype in (("EC2", "additive"), ("S3", "gauge"), ("DataTransfer", "additive"))
        ]

    aggregated: dict[str, dict[str, Any]] = {}
    for page in pages:
        for item in page.get("freeTierUsages", []):
            raw_svc = str(item.get("service", ""))
            mapped = FREETIER_SERVICE_MAP.get(raw_svc)
            if mapped is None:
                continue
            svc_name, metric_type = mapped
            limit_val = item.get("limit")
            unit = str(item.get("unit", "units"))
            raw_type = str(item.get("freeTierType", account_free_tier_type)).lower()
            ft_type = (
                "always_free"
                if "always" in raw_type
                else ("trial" if "trial" in raw_type else "12_month_free")
            )
            aggregated[svc_name] = {
                "service": svc_name,
                "usage_unit": unit,
                "free_tier_type": ft_type,
                "free_tier_applicable": bool(limit_val and float(limit_val) > 0.0),
                "monthly_free_limit": float(limit_val) if limit_val else None,
                "metric_type": metric_type,
            }
    return list(aggregated.values())


def collect_free_tier_entitlements(
    factory: AWSClientFactory,
    account_free_tier_type: str = "12_month_free",
) -> list[dict[str, Any]]:
    """Fetch account-specific AWS Free Tier limits via the Free Tier API."""
    if account_free_tier_type == "none":
        return parse_free_tier_pages([], account_free_tier_type="none")

    ft = factory.client("freetier", region_name="us-east-1")
    pages: list[dict[str, Any]] = []
    next_token: str | None = None
    while True:
        kwargs: dict[str, Any] = {}
        if next_token:
            kwargs["nextToken"] = next_token
        resp = call_with_backoff(ft.get_free_tier_usage, **kwargs)
        pages.append(resp)
        next_token = resp.get("nextToken")
        if not next_token:
            break
    return parse_free_tier_pages(pages, account_free_tier_type=account_free_tier_type)
