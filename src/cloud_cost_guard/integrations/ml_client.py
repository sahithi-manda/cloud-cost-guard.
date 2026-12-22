from __future__ import annotations

import os
from typing import Any

import httpx


class MLClientError(RuntimeError):
    """Raised when the ML microservice returns an HTTP error or cannot be reached."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class MLServiceClient:
    """Typed HTTP client for calling the Cloud Cost Guard ML API on port 8001."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = 10.0,
        client: httpx.Client | None = None,
    ) -> None:
        resolved = (
            base_url or os.getenv("ML_SERVICE_URL", "http://127.0.0.1:8001")
        ).rstrip("/")
        if not resolved:
            raise ValueError("base_url cannot be empty")
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be greater than 0")

        self.base_url = resolved
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(base_url=resolved, timeout=timeout_seconds)
        )

    def __enter__(self) -> MLServiceClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx client if managed by this instance."""
        if self._owns_client:
            self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise MLClientError(
                f"ML API returned HTTP {exc.response.status_code} on {path}: {exc.response.text}",
                status_code=exc.response.status_code,
            ) from exc
        except httpx.RequestError as exc:
            raise MLClientError(
                f"Failed to reach ML service at {self.base_url}{path}: {exc}"
            ) from exc
        return dict(response.json())

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/ml/health")

    def forecast(
        self,
        horizon: int = 7,
        model: str = "arima",
        daily_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"horizon": horizon, "model": model}
        if daily_history is not None:
            body["daily_history"] = daily_history
        return self._request("POST", "/ml/forecast", body)

    def free_tier_prediction(
        self,
        usage_records: list[dict[str, Any]],
        entitlements: list[dict[str, Any]] | None = None,
        billing_cycle_days: int = 30,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "usage_records": usage_records,
            "billing_cycle_days": billing_cycle_days,
        }
        if entitlements is not None:
            body["entitlements"] = entitlements
        return self._request("POST", "/ml/free-tier-prediction", body)

    def usage_forecast(
        self,
        usage_records: list[dict[str, Any]],
        service: str | None = None,
        entitlements: list[dict[str, Any]] | None = None,
        billing_cycle_days: int = 30,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "usage_records": usage_records,
            "billing_cycle_days": billing_cycle_days,
        }
        if service is not None:
            body["service"] = service
        if entitlements is not None:
            body["entitlements"] = entitlements
        return self._request("POST", "/ml/usage-forecast", body)

    def detect_anomalies(self, usage_records: list[dict[str, Any]]) -> dict[str, Any]:
        return self._request("POST", "/ml/anomalies", {"usage_records": usage_records})

    def risk_score(
        self,
        usage_records: list[dict[str, Any]],
        entitlements: list[dict[str, Any]] | None = None,
        billing_cycle_days: int = 30,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "usage_records": usage_records,
            "billing_cycle_days": billing_cycle_days,
        }
        if entitlements is not None:
            body["entitlements"] = entitlements
        return self._request("POST", "/ml/risk-score", body)

    def recommendations(
        self,
        usage_records: list[dict[str, Any]],
        min_hours: int = 1,
        min_waste_usd: float = 0.0,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/ml/recommendations",
            {
                "usage_records": usage_records,
                "min_hours": min_hours,
                "min_waste_usd": min_waste_usd,
            },
        )

    def check_drift(
        self,
        usage_records: list[dict[str, Any]],
        ks_threshold: float = 0.20,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/ml/drift",
            {"usage_records": usage_records, "ks_threshold": ks_threshold},
        )

    def evaluate(self, train_ratio: float = 0.8) -> dict[str, Any]:
        return self._request("POST", "/ml/evaluate", {"train_ratio": train_ratio})


if __name__ == "__main__":
    sample_records = [
        {
            "date": "2026-06-01",
            "account_id": "acct-startup-free",
            "region": "us-east-1",
            "service": "S3",
            "resource_id": "bucket-daily-01",
            "usage_amount": 3.0,
            "usage_unit": "GB",
            "metric_type": "gauge",
            "cost_usd": 0.07,
            "is_billing_delayed": False,
        },
        {
            "date": "2026-06-02",
            "account_id": "acct-startup-free",
            "region": "us-east-1",
            "service": "EC2",
            "resource_id": "i-0idle-web-01",
            "usage_amount": 24.0,
            "usage_unit": "instance-hours",
            "metric_type": "additive",
            "cost_usd": 5.0,
            "is_billing_delayed": False,
            "avg_cpu_utilization": 1.2,
        },
    ]
    with MLServiceClient() as ml:
        print("Health:     ", ml.health())
        print("Anomalies:  ", ml.detect_anomalies(sample_records)["anomaly_count"])
        print("Risk Score: ", ml.risk_score(sample_records)["risk_tier"])
        print("Recs Count: ", ml.recommendations(sample_records)["total_recommendations"])
