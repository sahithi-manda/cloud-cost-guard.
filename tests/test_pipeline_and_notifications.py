from pathlib import Path

from fastapi.testclient import TestClient

from cloud_cost_guard.api.main import create_app
from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import clean_usage_data
from cloud_cost_guard.features.engineer import build_hourly_features
from cloud_cost_guard.integrations import MLServiceClient
from cloud_cost_guard.models.anomaly_detector import HybridCostGuardDetector
from data_pipeline.etl import normalize_and_deduplicate
from data_pipeline.ingestion_service import sync_account_pipeline
from data_pipeline.validator import validate_etl_batch
from database import CostGuardRepository, init_db
from notifications import NotificationDispatcher


def test_etl_deduplication_and_validation() -> None:
    raw = [
        {
            "date": "2026-06-01",
            "account_id": "123456789012",
            "service": "EC2",
            "resource_id": "i-01",
            "usage_amount": 10.0,
            "usage_unit": "instance-hours",
            "metric_type": "additive",
            "cost_usd": 0.0,
            "is_billing_delayed": True,
        },
        {
            "date": "2026-06-01",
            "account_id": "123456789012",
            "service": "EC2",
            "resource_id": "i-01",
            "usage_amount": 24.0,
            "usage_unit": "instance-hours",
            "metric_type": "additive",
            "cost_usd": 0.0,
            "is_billing_delayed": True,
        },
    ]
    clean = normalize_and_deduplicate(raw)
    assert len(clean) == 1
    assert clean[0]["usage_amount"] == 24.0
    assert clean[0]["cost_usd"] is None
    validate_etl_batch(clean)


def test_full_ingestion_pipeline_stores_alerts_and_dispatches_notifications(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'pipeline.db'}"
    init_db(db_url)
    repo = CostGuardRepository(db_url)
    user = repo.create_user("sahithi@example.com", "Sahithi", "pw_hash")
    acct = repo.upsert_cloud_account(
        user_id=user.id,
        aws_account_id="123456789012",
        account_alias="prod-aws",
        role_arn="arn:aws:iam::123456789012:role/CostGuardReadOnly",
    )
    repo.upsert_notification_settings(
        user_id=user.id,
        email_enabled=True,
        email_address="sahithi@example.com",
        slack_enabled=True,
        slack_webhook_url="https://hooks.slack.example/test",
        min_severity="medium",
    )

    sample_raw = generate_usage_dataset(days=7)
    feat = build_hourly_features(clean_usage_data(sample_raw))
    det = HybridCostGuardDetector(contamination=0.03, random_state=42).fit(feat)
    ml_app = create_app(detector=det, reference_df=feat)

    with TestClient(ml_app) as ml_tc:
        ml_client = MLServiceClient(base_url="http://testserver", client=ml_tc)
        result = sync_account_pipeline(
            repo=repo,
            ml_client=ml_client,
            cloud_account_id=acct.id,
            dispatcher=NotificationDispatcher(dry_run=True),
            use_demo_data=True,
            days=10,
        )

    assert result["records_ingested"] > 0
    assert result["alerts_generated"] >= 1
    assert len(result["notifications"]) == 2
    assert len(repo.list_alerts(acct.id)) == result["alerts_generated"]
    assert len(repo.list_recommendations(acct.id)) == result["recommendations_saved"]
