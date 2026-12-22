from pathlib import Path

from database import CostGuardRepository, init_db


def test_database_schema_seeds_services_and_round_trips_snapshots(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'test_guard.db'}"
    init_db(db_url)
    repo = CostGuardRepository(db_url)

    user = repo.create_user("sahithi@example.com", "Sahithi Manda", "hashed_secret")
    assert repo.get_user_by_email("sahithi@example.com").id == user.id

    acct = repo.upsert_cloud_account(
        user_id=user.id,
        aws_account_id="123456789012",
        account_alias="aws-learning",
        role_arn="arn:aws:iam::123456789012:role/CloudCostGuardReadOnly",
    )
    assert len(repo.list_cloud_accounts(user.id)) == 1

    repo.upsert_free_tier_limits(
        acct.id,
        [
            {
                "service": "S3",
                "usage_unit": "GB",
                "free_tier_type": "12_month_free",
                "free_tier_applicable": True,
                "monthly_free_limit": 5.0,
                "metric_type": "gauge",
            }
        ],
    )
    repo.upsert_daily_snapshots(
        acct.id,
        [
            {
                "date": "2026-06-01",
                "service": "S3",
                "resource_id": "bucket-01",
                "region": "us-east-1",
                "environment": "prod",
                "usage_amount": 3.4,
                "usage_unit": "GB",
                "metric_type": "gauge",
                "cost_usd": None,
                "is_billing_delayed": True,
            }
        ],
    )
    # Upserting same day updates cleanly without duplicate rows
    repo.upsert_daily_snapshots(
        acct.id,
        [
            {
                "date": "2026-06-01",
                "service": "S3",
                "resource_id": "bucket-01",
                "usage_amount": 3.6,
                "usage_unit": "GB",
                "metric_type": "gauge",
                "cost_usd": 0.08,
                "is_billing_delayed": False,
            }
        ],
    )

    records, entitlements = repo.build_ml_payload_for_account(acct.id)
    assert len(records) == 1
    assert records[0]["usage_amount"] == 3.6
    assert records[0]["cost_usd"] == 0.08
    assert records[0]["is_billing_delayed"] is False
    assert len(entitlements) == 1
    assert entitlements[0]["metric_type"] == "gauge"
