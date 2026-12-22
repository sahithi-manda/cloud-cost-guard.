import json
from pathlib import Path

import pytest

from cloud.aws_client import validate_role_arn
from cloud.cloudwatch_collector import parse_cloudwatch_metric_data
from cloud.cost_explorer import parse_cost_explorer_pages
from cloud.free_tier_collector import parse_free_tier_pages


def test_iam_policy_is_strictly_read_only() -> None:
    policy_path = Path("cloud/iam_configuration/readonly_policy.json")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    actions = policy["Statement"][0]["Action"]
    forbidden_prefixes = ("ec2:Terminate", "ec2:Stop", "s3:Delete", "iam:", "sts:")
    for act in actions:
        assert not act.startswith(forbidden_prefixes)


def test_validate_role_arn_rejects_malformed() -> None:
    valid = "arn:aws:iam::123456789012:role/CloudCostGuardReadOnly"
    assert validate_role_arn(valid) == valid
    with pytest.raises(ValueError, match="Invalid IAM Role ARN"):
        validate_role_arn("not-an-arn")


def test_parse_cost_explorer_handles_delayed_estimated_rows_and_data_transfer() -> None:
    pages = [
        {
            "ResultsByTime": [
                {
                    "TimePeriod": {"Start": "2026-06-01", "End": "2026-06-02"},
                    "Estimated": False,
                    "Groups": [
                        {
                            "Keys": ["AWS Data Transfer", "USW2-AWS-Out-Bytes"],
                            "Metrics": {
                                "UnblendedCost": {"Amount": "1.35", "Unit": "USD"},
                                "UsageQuantity": {"Amount": "15.0"},
                            },
                        }
                    ],
                },
                {
                    "TimePeriod": {"Start": "2026-06-02", "End": "2026-06-03"},
                    "Estimated": True,
                    "Groups": [
                        {
                            "Keys": ["Amazon Elastic Compute Cloud - Compute", "BoxUsage:t3.micro"],
                            "Metrics": {
                                "UnblendedCost": {"Amount": "0.0", "Unit": "USD"},
                                "UsageQuantity": {"Amount": "24.0"},
                            },
                        }
                    ],
                },
            ]
        }
    ]
    rows = parse_cost_explorer_pages(pages, account_id="123456789012")
    assert len(rows) == 2
    assert rows[0]["service"] == "DataTransfer"
    assert rows[0]["cost_usd"] == 1.35
    assert rows[0]["is_billing_delayed"] is False
    # Estimated/pending row forces cost_usd=None and is_billing_delayed=True
    assert rows[1]["service"] == "EC2"
    assert rows[1]["cost_usd"] is None
    assert rows[1]["is_billing_delayed"] is True


def test_parse_cloudwatch_and_free_tier_entitlements() -> None:
    metrics = parse_cloudwatch_metric_data(
        [
            {
                "Id": "s3_0",
                "Label": "bucket-logs__s3_bucket_bytes",
                "Timestamps": ["2026-06-01T00:00:00Z"],
                "Values": [3.5 * (1024**3)],
            },
            {
                "Id": "cpu_0",
                "Label": "i-0web__avg_cpu_utilization",
                "Timestamps": ["2026-06-01T00:00:00Z"],
                "Values": [2.4],
            },
        ]
    )
    assert metrics[("bucket-logs", "2026-06-01")]["s3_storage_gb"] == pytest.approx(3.5)
    assert metrics[("i-0web", "2026-06-01")]["avg_cpu_utilization"] == pytest.approx(2.4)

    no_ft = parse_free_tier_pages([], account_free_tier_type="none")
    assert all(item["free_tier_applicable"] is False for item in no_ft)
