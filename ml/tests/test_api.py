"""Sprint 12 FastAPI router integration tests using TestClient."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml.api.router import local_app
from ml.data_generation.dataset_generator import generate_synthetic_datasets
from ml.data_generation.schema import SYNTHETIC_LABEL_COLUMNS

client = TestClient(local_app)


def _build_valid_payload(num_days: int = 35, horizon_days: int = 7) -> dict:
    u_df, e_df, _ = generate_synthetic_datasets("2026-01-01", num_days, seed=42)
    u_df = u_df.drop(columns=list(SYNTHETIC_LABEL_COLUMNS))
    # Cast to object before replacing NaN so pandas preserves Python None for strict JSON
    u_records = u_df.astype(object).where(pd.notna(u_df), None).to_dict(orient="records")
    e_records = e_df.astype(object).where(pd.notna(e_df), None).to_dict(orient="records")
    return {
        "usage_records": u_records,
        "entitlements": e_records,
        "horizon_days": horizon_days,
    }


def test_health_endpoint_returns_ok() -> None:
    resp = client.get("/ml/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model_version" in body


@pytest.mark.parametrize(
    "endpoint",
    [
        "/ml/forecast",
        "/ml/usage-forecast",
        "/ml/free-tier-prediction",
        "/ml/anomalies",
        "/ml/risk-score",
        "/ml/recommendations",
    ],
)
def test_all_six_ml_endpoints_return_200(endpoint: str) -> None:
    payload = _build_valid_payload(num_days=35, horizon_days=7)
    resp = client.post(endpoint, json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["horizon_days"] == 7
    assert isinstance(body["data"], list)
    assert "Synthetic data" in body["disclaimer"]


def test_api_rejects_invalid_service_and_negative_usage() -> None:
    bad_payload = {
        "usage_records": [
            {
                "date": "2026-01-01",
                "billing_period": "2026-01",
                "account_id": "a1",
                "region": "us-east-1",
                "service": "INVALID_SVC",
                "resource_id": "r1",
                "usage_type": "x",
                "usage_amount": -5.0,
                "usage_unit": "GB",
                "metric_type": "additive",
                "cost_usd": 1.0,
                "currency": "USD",
                "is_billing_delayed": False,
                "avg_cpu_utilization": None,
            }
        ],
        "entitlements": [],
        "horizon_days": 7,
    }
    resp = client.post("/ml/forecast", json=bad_payload)
    assert resp.status_code == 422