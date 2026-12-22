from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_backend_app
from cloud_cost_guard.api.main import create_app
from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import clean_usage_data
from cloud_cost_guard.features.engineer import build_hourly_features
from cloud_cost_guard.integrations import MLServiceClient
from cloud_cost_guard.models.anomaly_detector import HybridCostGuardDetector


def test_backend_end_to_end_auth_connect_sync_and_dashboard(tmp_path: Path) -> None:
    raw = generate_usage_dataset(days=7)
    feat = build_hourly_features(clean_usage_data(raw))
    det = HybridCostGuardDetector(contamination=0.03, random_state=42).fit(feat)
    ml_app = create_app(detector=det, reference_df=feat)

    db_url = f"sqlite:///{tmp_path / 'backend_e2e.db'}"
    with TestClient(ml_app) as ml_tc:
        ml_client = MLServiceClient(base_url="http://testserver", client=ml_tc)
        backend_app = create_backend_app(
            db_url=db_url,
            ml_client=ml_client,
            auth_secret="test-secret-signing-key",
        )
        with TestClient(backend_app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["ml_engine_connected"] is True

            # Unauthenticated route rejected
            assert client.get("/accounts").status_code == 401

            # Register + duplicate check + login
            reg = client.post(
                "/auth/register",
                json={
                    "email": "sahithi@example.com",
                    "full_name": "Sahithi Manda",
                    "password": "secure-password-123",
                },
            )
            assert reg.status_code == 201
            assert client.post(
                "/auth/register",
                json={
                    "email": "sahithi@example.com",
                    "full_name": "Sahithi Manda",
                    "password": "secure-password-123",
                },
            ).status_code == 409

            login = client.post(
                "/auth/login",
                json={"email": "sahithi@example.com", "password": "secure-password-123"},
            )
            assert login.status_code == 200
            token = login.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # Connect AWS account
            acct_resp = client.post(
                "/accounts/connect",
                headers=headers,
                json={
                    "aws_account_id": "123456789012",
                    "account_alias": "student-sandbox",
                    "role_arn": "arn:aws:iam::123456789012:role/CloudCostGuardReadOnly",
                    "free_tier_type": "12_month_free",
                },
            )
            assert acct_resp.status_code == 201
            acct_id = acct_resp.json()["id"]

            # Sync pipeline (Collect -> ETL -> DB -> ML :8001 -> Alerts/Recs)
            sync_resp = client.post(
                "/pipeline/sync",
                headers=headers,
                json={"cloud_account_id": acct_id, "use_demo_data": True, "days": 10},
            )
            assert sync_resp.status_code == 200
            assert sync_resp.json()["records_ingested"] > 0
            assert sync_resp.json()["alerts_generated"] >= 1

            # Verify dashboard + data endpoints + Prometheus metrics
            dash = client.get("/dashboard", headers=headers)
            assert dash.status_code == 200
            dash_body = dash.json()
            assert dash_body["total_accounts"] == 1
            assert dash_body["ml_service_status"] == "ok"
            assert len(dash_body["free_tier_forecasts"]) >= 1
            assert len(dash_body["cost_forecast"]) == 7

            assert len(client.get("/usage", headers=headers).json()) > 0
            assert len(client.get("/costs", headers=headers).json()) > 0
            assert len(client.get("/resources", headers=headers).json()) > 0
            assert len(client.get("/alerts", headers=headers).json()) >= 1
            assert len(client.get("/recommendations", headers=headers).json()) >= 1

            notif = client.put(
                "/notifications/settings",
                headers=headers,
                json={
                    "email_enabled": True,
                    "email_address": "sahithi@example.com",
                    "slack_enabled": True,
                    "slack_webhook_url": "https://hooks.slack.example/webhook",
                    "telegram_enabled": False,
                    "min_severity": "high",
                },
            )
            assert notif.status_code == 200
            assert notif.json()["min_severity"] == "high"

            metrics = client.get("/metrics")
            assert metrics.status_code == 200
            assert "cloud_cost_guard_pipeline_syncs_total 1" in metrics.text

            ui_root = client.get("/")
            assert ui_root.status_code == 200
            assert "Cloud Cost Guard" in ui_root.text
