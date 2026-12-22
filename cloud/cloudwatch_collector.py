from __future__ import annotations

from datetime import datetime
from typing import Any

from cloud.aws_client import AWSClientFactory, call_with_backoff

BYTES_PER_GB = 1024.0**3


def parse_cloudwatch_metric_data(
    metric_results: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, float]]:
    """Map CloudWatch GetMetricData results into {(resource_id, date): metric_values}."""
    parsed: dict[tuple[str, str], dict[str, float]] = {}
    for series in metric_results:
        metric_id = str(series.get("Id", ""))
        label = str(series.get("Label", ""))
        if "__" in label:
            resource_id, field_name = label.split("__", 1)
        else:
            resource_id, field_name = metric_id, "value"

        for ts, val in zip(series.get("Timestamps", []), series.get("Values", [])):
            date_str = (
                ts.date().isoformat()
                if isinstance(ts, datetime)
                else str(ts)[:10]
            )
            bucket = parsed.setdefault((resource_id, date_str), {})
            numeric = float(val)
            if field_name in {"network_out_bytes", "s3_bucket_bytes"}:
                target_key = (
                    "network_out_gb"
                    if field_name == "network_out_bytes"
                    else "s3_storage_gb"
                )
                bucket[target_key] = round(numeric / BYTES_PER_GB, 4)
            else:
                bucket[field_name] = round(numeric, 2)
    return parsed


def collect_cloudwatch_metrics(
    factory: AWSClientFactory,
    instance_ids: list[str],
    bucket_names: list[str],
    start_time: datetime,
    end_time: datetime,
    region: str = "us-east-1",
) -> dict[tuple[str, str], dict[str, float]]:
    """Query daily EC2 CPU/NetworkOut and S3 BucketSizeBytes from Amazon CloudWatch."""
    queries: list[dict[str, Any]] = []
    for idx, inst in enumerate(instance_ids):
        queries.append(
            {
                "Id": f"cpu_{idx}",
                "Label": f"{inst}__avg_cpu_utilization",
                "MetricStat": {
                    "Metric": {
                        "Namespace": "AWS/EC2",
                        "MetricName": "CPUUtilization",
                        "Dimensions": [{"Name": "InstanceId", "Value": inst}],
                    },
                    "Period": 86400,
                    "Stat": "Average",
                },
            }
        )
        queries.append(
            {
                "Id": f"net_{idx}",
                "Label": f"{inst}__network_out_bytes",
                "MetricStat": {
                    "Metric": {
                        "Namespace": "AWS/EC2",
                        "MetricName": "NetworkOut",
                        "Dimensions": [{"Name": "InstanceId", "Value": inst}],
                    },
                    "Period": 86400,
                    "Stat": "Sum",
                },
            }
        )
    for idx, bucket in enumerate(bucket_names):
        queries.append(
            {
                "Id": f"s3_{idx}",
                "Label": f"{bucket}__s3_bucket_bytes",
                "MetricStat": {
                    "Metric": {
                        "Namespace": "AWS/S3",
                        "MetricName": "BucketSizeBytes",
                        "Dimensions": [
                            {"Name": "BucketName", "Value": bucket},
                            {"Name": "StorageType", "Value": "StandardStorage"},
                        ],
                    },
                    "Period": 86400,
                    "Stat": "Average",
                },
            }
        )

    if not queries:
        return {}

    cw = factory.client("cloudwatch", region_name=region)
    resp = call_with_backoff(
        cw.get_metric_data,
        MetricDataQueries=queries,
        StartTime=start_time,
        EndTime=end_time,
    )
    return parse_cloudwatch_metric_data(resp.get("MetricDataResults", []))
