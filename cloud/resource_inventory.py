from __future__ import annotations

from typing import Any

from cloud.aws_client import AWSClientFactory, call_with_backoff


def collect_resource_inventory(
    factory: AWSClientFactory,
    region: str = "us-east-1",
) -> dict[str, list[str]]:
    """Discover EC2 instance IDs, S3 bucket names, and Lambda functions in read-only mode."""
    ec2 = factory.client("ec2", region_name=region)
    s3 = factory.client("s3", region_name=region)
    lam = factory.client("lambda", region_name=region)

    ec2_resp = call_with_backoff(ec2.describe_instances)
    instance_ids: list[str] = []
    for reservation in ec2_resp.get("Reservations", []):
        for inst in reservation.get("Instances", []):
            if inst.get("InstanceId"):
                instance_ids.append(str(inst["InstanceId"]))

    s3_resp = call_with_backoff(s3.list_all_my_buckets)
    bucket_names = [str(b["Name"]) for b in s3_resp.get("Buckets", []) if b.get("Name")]

    lam_resp = call_with_backoff(lam.list_functions)
    function_names = [
        str(fn["FunctionName"]) for fn in lam_resp.get("Functions", []) if fn.get("FunctionName")
    ]

    return {
        "ec2_instances": instance_ids,
        "s3_buckets": bucket_names,
        "lambda_functions": function_names,
    }
