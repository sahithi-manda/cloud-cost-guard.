import httpx
import pytest
from fastapi.testclient import TestClient

from cloud_cost_guard.api.main import create_app
from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import clean_usage_data
from cloud_cost_guard.features.engineer import build_hourly_features
from cloud_cost_guard.integrations import MLClientError, MLServiceClient
from cloud_cost_guard.models.anomaly_detector import HybridCostGuardDetector


def test_ml_client_calls_real_fastapi_endpoints_end_to_end() -> None:
    raw = generate_usage_dataset(days=7)
    feat = build_hourly_features(clean_usage_data(raw))
    det = HybridCostGuardDetector(contamination=0.03, random_state=42).fit(feat)
    app = create_app(detector=det, reference_df=feat)

    records = [
        {
            "date": "2026-06-01",
            "account_id": "acct-startup-free",
            "region": "us-east-1",
            "service": "EC2",
            "resource_id": "i-0idle-client",
            "usage_amount": 24.0,
            "usage_unit": "instance-hours",
            "metric_type": "additive",
            "cost_usd": 5.0,
            "is_billing_delayed": False,
            "avg_cpu_utilization": 1.2,
        }
    ]
    with TestClient(app) as tc:
        ml = MLServiceClient(base_url="http://testserver", client=tc)
        assert ml.health()["model_version"] == "v1"
        fc = ml.forecast(horizon=4, model="arima")
        assert fc["horizon"] == 4
        assert fc["explanation"]

        assert ml.detect_anomalies(records)["anomaly_count"] == 1
        rec_rep = ml.recommendations(records)
        assert rec_rep["total_recommendations"] == 1
        assert rec_rep["automated_action_allowed"] is False

        assert ml.free_tier_prediction(records)["services_tracked"] >= 1
        assert ml.risk_score(records)["overall_score"] > 0.0
        assert ml.check_drift(records)["features_checked"] >= 4


def test_ml_client_wraps_http_and_connection_errors() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "bad payload"}, request=request)

    http_client = httpx.Client(
        transport=httpx.MockTransport(failing_handler),
        base_url="http://ml:8001",
    )
    with MLServiceClient(client=http_client) as ml:
        with pytest.raises(MLClientError) as exc_info:
            ml.health()
        assert exc_info.value.status_code == 422
    http_client.close()

    def down_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    down_client = httpx.Client(
        transport=httpx.MockTransport(down_handler),
        base_url="http://ml:8001",
    )
    with MLServiceClient(client=down_client) as ml:
        with pytest.raises(MLClientError) as exc_info:
            ml.health()
        assert exc_info.value.status_code is None
    down_client.close()
