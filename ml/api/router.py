"""FastAPI router exposing Cloud Cost Guard AI/ML endpoints (Sprint 12).

Integration into teammate's main backend:
    from ml.api.router import router as ml_router
    app.include_router(ml_router)

Optional local standalone test server (Swagger UI at http://127.0.0.1:8001/docs):
    uvicorn ml.api.router:local_app --host 127.0.0.1 --port 8001 --reload
"""

from __future__ import annotations

from fastapi import APIRouter, FastAPI, HTTPException

from ml.api.prediction_service import execute_intelligence_request, get_model_status
from ml.api.schemas import MLHealthResponse, MLRequestPayload, MLSectionResponse

router = APIRouter(prefix="/ml", tags=["AI/ML Intelligence"])


def _run_or_http_error(payload: MLRequestPayload) -> dict:
    try:
        return execute_intelligence_request(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"ML inference error: {exc}",
        ) from exc


@router.get("/health", response_model=MLHealthResponse)
def ml_health() -> MLHealthResponse:
    """Return ML module readiness and active persisted model version."""
    return MLHealthResponse(**get_model_status())


@router.post("/forecast", response_model=MLSectionResponse)
def predict_cost_forecast(payload: MLRequestPayload) -> MLSectionResponse:
    """Generate account-level cloud cost forecasts with 95% bounds."""
    out = _run_or_http_error(payload)
    items = out["cost_forecasts"]
    return MLSectionResponse(
        model_version=out["model_version"],
        horizon_days=out["horizon_days"],
        count=len(items),
        disclaimer=out["disclaimer"],
        data=items,
    )


@router.post("/usage-forecast", response_model=MLSectionResponse)
def predict_usage_forecast(payload: MLRequestPayload) -> MLSectionResponse:
    """Generate unit-safe service-level usage forecasts with 95% bounds."""
    out = _run_or_http_error(payload)
    items = out["usage_forecasts"]
    return MLSectionResponse(
        model_version=out["model_version"],
        horizon_days=out["horizon_days"],
        count=len(items),
        disclaimer=out["disclaimer"],
        data=items,
    )


@router.post("/free-tier-prediction", response_model=MLSectionResponse)
def predict_free_tier_limits(payload: MLRequestPayload) -> MLSectionResponse:
    """Predict free-tier quota utilization and exhaustion date ranges."""
    out = _run_or_http_error(payload)
    items = out["free_tier_predictions"]
    return MLSectionResponse(
        model_version=out["model_version"],
        horizon_days=out["horizon_days"],
        count=len(items),
        disclaimer=out["disclaimer"],
        data=items,
    )


@router.post("/anomalies", response_model=MLSectionResponse)
def detect_anomalies(payload: MLRequestPayload) -> MLSectionResponse:
    """Return flagged usage/cost/idle-resource anomalies with explanations."""
    out = _run_or_http_error(payload)
    items = out["anomalies"]
    return MLSectionResponse(
        model_version=out["model_version"],
        horizon_days=out["horizon_days"],
        count=len(items),
        disclaimer=out["disclaimer"],
        data=items,
        explanations=out["anomaly_explanations"],
    )


@router.post("/risk-score", response_model=MLSectionResponse)
def compute_risk_scores(payload: MLRequestPayload) -> MLSectionResponse:
    """Return interpretable 0-100 risk scores and severity levels."""
    out = _run_or_http_error(payload)
    items = out["risk_scores"]
    return MLSectionResponse(
        model_version=out["model_version"],
        horizon_days=out["horizon_days"],
        count=len(items),
        disclaimer=out["disclaimer"],
        data=items,
    )


@router.post("/recommendations", response_model=MLSectionResponse)
def get_recommendations(payload: MLRequestPayload) -> MLSectionResponse:
    """Return prioritized read-only FinOps recommendations with explanations."""
    out = _run_or_http_error(payload)
    items = out["recommendations"]
    return MLSectionResponse(
        model_version=out["model_version"],
        horizon_days=out["horizon_days"],
        count=len(items),
        disclaimer=out["disclaimer"],
        data=items,
        explanations=out["recommendation_explanations"],
    )


# Local-only FastAPI app for standalone testing (NOT a duplicate production backend!)
local_app = FastAPI(
    title="Cloud Cost Guard — ML Intelligence API (Local Test Harness)",
    version="1.0.0",
)
local_app.include_router(router)