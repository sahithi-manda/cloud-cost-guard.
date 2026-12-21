import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from cloud_cost_guard.api.main import create_app
from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import clean_usage_data
from cloud_cost_guard.features.engineer import build_hourly_features
from cloud_cost_guard.models.anomaly_detector import HybridCostGuardDetector


@pytest.fixture
def client():
    sample_raw = generate_usage_dataset(days=7)
    sample_feat = build_hourly_features(clean_usage_data(sample_raw))
    detector = HybridCostGuardDetector(contamination=0.03, random_state=42).fit(sample_feat)

    dates = pd.date_range("2026-01-01", periods=21, freq="D", tz="UTC")
    weekly = np.array([70.0, 72.0, 71.0, 73.0, 69.0, 50.0, 49.0])
    daily_df = pd.DataFrame(
        {"date": dates, "total_cost_usd": [weekly[i % 7] for i in range(21)]}
    )

    app = create_app(detector=detector, daily_df=daily_df)
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint_reports_ready(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["detector_loaded"] is True
    assert body["daily_history_days"] == 21


@pytest.mark.parametrize("model_name", ["holt_winters", "ridge", "arima"])
def test_forecast_endpoint_supports_all_models(client: TestClient, model_name: str) -> None:
    response = client.post("/forecast", json={"horizon": 5, "model": model_name})
    assert response.status_code == 200
    body = response.json()
    assert body["model_used"] == model_name
    assert body["horizon"] == 5
    assert len(body["forecast"]) == 5
    assert body["total_predicted_spend_usd"] > 0.0
    if model_name == "arima":
        point = body["forecast"][0]
        assert point["lower_bound"] <= point["predicted_cost_usd"] <= point["upper_bound"]


def test_forecast_endpoint_rejects_too_short_custom_history(client: TestClient) -> None:
    payload = {
        "horizon": 3,
        "daily_history": [
            {"date": "2026-01-01T00:00:00Z", "total_cost_usd": 50.0},
            {"date": "2026-01-02T00:00:00Z", "total_cost_usd": 55.0},
        ],
    }
    response = client.post("/forecast", json=payload)
    assert response.status_code == 422


def test_detect_endpoint_flags_idle_ec2_and_returns_recommendation(client: TestClient) -> None:
    payload = {
        "records": [
            {
                "timestamp": "2026-01-15T12:00:00Z",
                "account_id": "123456789012",
                "service": "EC2",
                "region": "us-east-1",
                "environment": "dev",
                "resource_id": "i-0idle-test",
                "usage_qty": 4.0,
                "usage_unit": "vCPU-hours",
                "cpu_utilization_pct": 1.2,
                "network_out_gb": 0.02,
                "cost_usd": 0.40,
            }
        ],
        "min_hours": 1,
        "min_waste_usd": 0.0,
    }
    response = client.post("/detect", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["total_records"] == 1
    assert body["anomaly_count"] == 1
    assert body["detections"][0]["predicted_type"] == "idle_resource"
    assert body["report"]["total_recommendations"] == 1


def test_detect_endpoint_rejects_compute_without_cpu(client: TestClient) -> None:
    payload = {
        "records": [
            {
                "timestamp": "2026-01-15T12:00:00Z",
                "account_id": "123456789012",
                "service": "EC2",
                "region": "us-east-1",
                "environment": "prod",
                "resource_id": "i-0bad",
                "usage_qty": 4.0,
                "usage_unit": "vCPU-hours",
                "cpu_utilization_pct": None,
                "network_out_gb": 1.0,
                "cost_usd": 0.40,
            }
        ]
    }
    response = client.post("/detect", json=payload)
    assert response.status_code == 422


def test_demo_report_endpoint_runs_end_to_end(client: TestClient) -> None:
    response = client.get("/demo/report", params={"days": 7, "horizon": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["days_simulated"] == 7
    assert body["total_spend_usd"] > 0.0
    assert len(body["forecast"]["forecast"]) == 5
    assert "recommendations" in body["report"]


def test_ml_contract_endpoints_work_for_teammate_integration(client: TestClient) -> None:
    fc_resp = client.post("/ml/forecast", json={"horizon": 4, "model": "arima"})
    assert fc_resp.status_code == 200
    assert len(fc_resp.json()["forecast"]) == 4

    sample_payload = {
        "records": [
            {
                "timestamp": "2026-01-15T12:00:00Z",
                "account_id": "123456789012",
                "service": "EC2",
                "region": "us-east-1",
                "environment": "dev",
                "resource_id": "i-0idle-test",
                "usage_qty": 4.0,
                "usage_unit": "vCPU-hours",
                "cpu_utilization_pct": 1.2,
                "network_out_gb": 0.02,
                "cost_usd": 0.40,
            }
        ]
    }
    anom_resp = client.post("/ml/anomalies", json=sample_payload)
    assert anom_resp.status_code == 200
    assert anom_resp.json()["anomaly_count"] == 1

    rec_resp = client.post("/ml/recommendations", json=sample_payload)
    assert rec_resp.status_code == 200
    assert rec_resp.json()["total_recommendations"] == 1

    ft_resp = client.post("/ml/free-tier", json=sample_payload)
    assert ft_resp.status_code == 200
    assert ft_resp.json()["services_tracked"] >= 1


def test_cors_headers_allow_frontend_origins(client: TestClient) -> None:
    resp = client.options(
        "/ml/forecast",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"