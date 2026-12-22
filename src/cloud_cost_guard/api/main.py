from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import (
    aggregate_daily_spend,
    clean_usage_data,
)
from cloud_cost_guard.data.schema import (
    AWSRegion,
    AWSService,
    COMPUTE_SERVICES,
    Environment,
)
from cloud_cost_guard.features.engineer import build_hourly_features
from cloud_cost_guard.models.anomaly_detector import (
    BaseAnomalyDetector,
    HybridCostGuardDetector,
    load_detector,
)
from cloud_cost_guard.models.forecaster import (
    ARIMAForecaster,
    HoltWintersForecaster,
    RidgeRecursiveForecaster,
    despike_training_series,
)
from cloud_cost_guard.models.free_tier import (
    FreeTierForecast,
    forecast_all_free_tier_services,
)
from cloud_cost_guard.models.risk_scorer import (
    RiskScoreReport,
    compute_risk_score,
)
from cloud_cost_guard.monitoring.drift import DriftReport, detect_data_drift
from cloud_cost_guard.recommendations.advisor import (
    RecommendationReport,
    build_recommendation_report,
)

DEFAULT_MODEL_PATH = Path("models/artifacts/hybrid_detector.joblib")
DEFAULT_DAILY_PATH = Path("data/processed/daily_spend.csv")
DEFAULT_REFERENCE_PATH = Path("data/processed/features_hourly.csv")


class HealthResponse(BaseModel):
    status: str
    detector_loaded: bool
    daily_history_days: int


class DailySpendInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: datetime
    total_cost_usd: float = Field(ge=0.0)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon: int = Field(default=7, ge=1, le=30)
    model: Literal["holt_winters", "ridge", "arima"] = "holt_winters"
    daily_history: Optional[list[DailySpendInput]] = Field(default=None, min_length=3)


class ForecastPoint(BaseModel):
    date: str
    predicted_cost_usd: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None


class ForecastResponse(BaseModel):
    model_used: str
    horizon: int
    total_predicted_spend_usd: float
    forecast: list[ForecastPoint]


class TelemetryRecordInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    account_id: str = Field(pattern=r"^\d{12}$")
    service: AWSService
    region: AWSRegion
    environment: Environment
    resource_id: str = Field(min_length=1, max_length=64)
    usage_qty: float = Field(ge=0.0)
    usage_unit: str = Field(min_length=1, max_length=32)
    cpu_utilization_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    network_out_gb: float = Field(default=0.0, ge=0.0)
    cost_usd: Optional[float] = Field(default=None, ge=0.0)
    is_billing_delayed: bool = False

    @model_validator(mode="after")
    def validate_compute_cpu(self) -> TelemetryRecordInput:
        if self.service in COMPUTE_SERVICES and self.cpu_utilization_pct is None:
            raise ValueError(
                f"cpu_utilization_pct is required for compute service {self.service.value}"
            )
        return self


class AnomaliesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[TelemetryRecordInput] = Field(min_length=1)


class DetectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[TelemetryRecordInput] = Field(min_length=1)
    min_hours: int = Field(default=1, ge=1)
    min_waste_usd: float = Field(default=0.0, ge=0.0)


class DetectionItem(BaseModel):
    timestamp: str
    resource_id: str
    service: str
    cost_usd: float
    predicted_anomaly: bool
    predicted_type: str
    anomaly_score: float


class AnomaliesResponse(BaseModel):
    total_records: int
    anomaly_count: int
    detections: list[DetectionItem]


class DetectResponse(BaseModel):
    total_records: int
    anomaly_count: int
    detections: list[DetectionItem]
    report: RecommendationReport


class FreeTierRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[TelemetryRecordInput] = Field(min_length=1)
    billing_cycle_days: int = Field(default=30, ge=1, le=31)


class FreeTierResponse(BaseModel):
    services_tracked: int
    at_risk_or_exceeded_count: int
    forecasts: list[FreeTierForecast]


class DriftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[TelemetryRecordInput] = Field(min_length=1)
    ks_threshold: float = Field(default=0.20, gt=0.0, le=1.0)


class DemoReportResponse(BaseModel):
    days_simulated: int
    total_spend_usd: float
    anomaly_count: int
    forecast: ForecastResponse
    report: RecommendationReport


def _load_default_detector() -> BaseAnomalyDetector:
    if DEFAULT_MODEL_PATH.exists():
        return load_detector(DEFAULT_MODEL_PATH)
    sample_raw = generate_usage_dataset(days=7)
    sample_feat = build_hourly_features(clean_usage_data(sample_raw))
    return HybridCostGuardDetector().fit(sample_feat)


def _load_default_daily_df() -> pd.DataFrame:
    if DEFAULT_DAILY_PATH.exists():
        df = pd.read_csv(DEFAULT_DAILY_PATH)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df
    sample_clean = clean_usage_data(generate_usage_dataset(days=30))
    return aggregate_daily_spend(sample_clean)


def _load_default_reference_df() -> pd.DataFrame:
    if DEFAULT_REFERENCE_PATH.exists():
        df = pd.read_csv(DEFAULT_REFERENCE_PATH, dtype={"account_id": str})
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df
    sample_raw = generate_usage_dataset(days=7)
    return build_hourly_features(clean_usage_data(sample_raw))


def _run_forecast(
    history_df: pd.DataFrame,
    horizon: int,
    model_name: Literal["holt_winters", "ridge", "arima"],
) -> ForecastResponse:
    min_days = 5 if model_name == "arima" else 3
    if history_df is None or len(history_df) < min_days:
        raise HTTPException(
            status_code=400,
            detail=f"At least {min_days} days of daily spend history are required for {model_name}.",
        )

    clean_history = despike_training_series(history_df)
    forecasters = {
        "holt_winters": lambda: HoltWintersForecaster(seasonal_periods=7),
        "ridge": lambda: RidgeRecursiveForecaster(alpha=1.0),
        "arima": lambda: ARIMAForecaster(seasonal_periods=7),
    }
    preds_df = forecasters[model_name]().fit(clean_history).predict(horizon)

    points = [
        ForecastPoint(
            date=row["date"].date().isoformat(),
            predicted_cost_usd=round(float(row["predicted_cost_usd"]), 4),
            lower_bound=round(float(row["lower_bound"]), 4)
            if "lower_bound" in preds_df.columns
            else None,
            upper_bound=round(float(row["upper_bound"]), 4)
            if "upper_bound" in preds_df.columns
            else None,
        )
        for _, row in preds_df.iterrows()
    ]
    total_spend = round(sum(pt.predicted_cost_usd for pt in points), 2)
    return ForecastResponse(
        model_used=model_name,
        horizon=horizon,
        total_predicted_spend_usd=total_spend,
        forecast=points,
    )


def _run_detection(
    detector_obj: BaseAnomalyDetector | None,
    records: list[TelemetryRecordInput],
) -> tuple[pd.DataFrame, list[DetectionItem]]:
    if detector_obj is None:
        raise HTTPException(status_code=503, detail="Anomaly detector not initialized")

    raw_df = pd.DataFrame([rec.model_dump(mode="json") for rec in records])
    clean_df = clean_usage_data(raw_df)
    feat_df = build_hourly_features(clean_df)
    annotated = detector_obj.detect(feat_df)

    detections = [
        DetectionItem(
            timestamp=pd.Timestamp(row["timestamp"]).isoformat(),
            resource_id=str(row["resource_id"]),
            service=str(row["service"]),
            cost_usd=round(float(row["cost_usd"]), 4),
            predicted_anomaly=bool(row["predicted_anomaly"]),
            predicted_type=str(row["predicted_type"]),
            anomaly_score=round(float(row["anomaly_score"]), 4),
        )
        for _, row in annotated.iterrows()
    ]
    return annotated, detections


def create_app(
    detector: Optional[BaseAnomalyDetector] = None,
    daily_df: Optional[pd.DataFrame] = None,
    reference_df: Optional[pd.DataFrame] = None,
) -> FastAPI:
    """Create and configure the Cloud Cost Guard FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.detector = (
            detector if detector is not None else _load_default_detector()
        )
        application.state.daily_df = (
            daily_df.copy() if daily_df is not None else _load_default_daily_df()
        )
        application.state.reference_df = (
            reference_df.copy() if reference_df is not None else _load_default_reference_df()
        )
        yield

    application = FastAPI(
        title="Cloud Cost Guard ML API",
        version="0.2.0",
        description="AWS spend & free-tier forecasting, anomaly detection, and FinOps recommendations",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _resolve_history(req: ForecastRequest) -> pd.DataFrame:
        if req.daily_history is not None:
            history_df = pd.DataFrame([pt.model_dump() for pt in req.daily_history])
            history_df["date"] = pd.to_datetime(history_df["date"], utc=True)
            return history_df
        return application.state.daily_df

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        det = getattr(application.state, "detector", None)
        daily = getattr(application.state, "daily_df", None)
        return HealthResponse(
            status="ok" if det is not None else "initializing",
            detector_loaded=det is not None,
            daily_history_days=int(len(daily)) if daily is not None else 0,
        )

    @application.post("/forecast", response_model=ForecastResponse)
    def forecast_spend(req: ForecastRequest) -> ForecastResponse:
        return _run_forecast(_resolve_history(req), horizon=req.horizon, model_name=req.model)

    @application.post("/detect", response_model=DetectResponse)
    def detect_anomalies(req: DetectRequest) -> DetectResponse:
        annotated, detections = _run_detection(
            getattr(application.state, "detector", None), req.records
        )
        report = build_recommendation_report(
            annotated,
            min_hours=req.min_hours,
            min_waste_usd=req.min_waste_usd,
        )
        return DetectResponse(
            total_records=len(detections),
            anomaly_count=sum(1 for d in detections if d.predicted_anomaly),
            detections=detections,
            report=report,
        )

    @application.get("/demo/report", response_model=DemoReportResponse)
    def demo_report(
        days: int = Query(default=30, ge=7, le=90),
        horizon: int = Query(default=7, ge=1, le=30),
    ) -> DemoReportResponse:
        detector_obj: BaseAnomalyDetector | None = getattr(application.state, "detector", None)
        if detector_obj is None:
            raise HTTPException(status_code=503, detail="Anomaly detector not initialized")

        raw_df = generate_usage_dataset(days=days)
        clean_df = clean_usage_data(raw_df)
        feat_df = build_hourly_features(clean_df)
        annotated = detector_obj.detect(feat_df)

        report = build_recommendation_report(annotated, min_hours=2, min_waste_usd=1.0)
        daily_df = aggregate_daily_spend(clean_df)
        forecast = _run_forecast(daily_df, horizon=horizon, model_name="arima")

        return DemoReportResponse(
            days_simulated=days,
            total_spend_usd=round(float(clean_df["cost_usd"].sum()), 2),
            anomaly_count=int(annotated["predicted_anomaly"].sum()),
            forecast=forecast,
            report=report,
        )

    ml_router = APIRouter(prefix="/ml", tags=["ML Engine"])

    @ml_router.get("/health", response_model=HealthResponse)
    def ml_health() -> HealthResponse:
        return health()

    @ml_router.post("/forecast", response_model=ForecastResponse)
    def ml_forecast(req: ForecastRequest) -> ForecastResponse:
        return _run_forecast(_resolve_history(req), horizon=req.horizon, model_name=req.model)

    @ml_router.post("/anomalies", response_model=AnomaliesResponse)
    def ml_anomalies(req: AnomaliesRequest) -> AnomaliesResponse:
        _, detections = _run_detection(
            getattr(application.state, "detector", None), req.records
        )
        return AnomaliesResponse(
            total_records=len(detections),
            anomaly_count=sum(1 for d in detections if d.predicted_anomaly),
            detections=detections,
        )

    @ml_router.post("/recommendations", response_model=RecommendationReport)
    def ml_recommendations(req: DetectRequest) -> RecommendationReport:
        annotated, _ = _run_detection(
            getattr(application.state, "detector", None), req.records
        )
        return build_recommendation_report(
            annotated,
            min_hours=req.min_hours,
            min_waste_usd=req.min_waste_usd,
        )

    @ml_router.post("/free-tier", response_model=FreeTierResponse)
    def ml_free_tier(req: FreeTierRequest) -> FreeTierResponse:
        raw_df = pd.DataFrame([rec.model_dump(mode="json") for rec in req.records])
        clean_df = clean_usage_data(raw_df)
        forecasts = forecast_all_free_tier_services(
            clean_df, billing_cycle_days=req.billing_cycle_days
        )
        at_risk = sum(1 for item in forecasts if item.status in {"AT_RISK", "EXCEEDED"})
        return FreeTierResponse(
            services_tracked=len(forecasts),
            at_risk_or_exceeded_count=at_risk,
            forecasts=forecasts,
        )

    @ml_router.post("/risk-score", response_model=RiskScoreReport)
    def ml_risk_score(req: AnomaliesRequest) -> RiskScoreReport:
        annotated, _ = _run_detection(
            getattr(application.state, "detector", None), req.records
        )
        return compute_risk_score(annotated)

    @ml_router.post("/drift", response_model=DriftReport)
    def ml_drift(req: DriftRequest) -> DriftReport:
        ref_df: pd.DataFrame | None = getattr(application.state, "reference_df", None)
        if ref_df is None or ref_df.empty:
            raise HTTPException(status_code=503, detail="Reference baseline not initialized")

        raw_df = pd.DataFrame([rec.model_dump(mode="json") for rec in req.records])
        current_df = build_hourly_features(clean_usage_data(raw_df))
        return detect_data_drift(ref_df, current_df, ks_threshold=req.ks_threshold)

    application.include_router(ml_router)
    return application


app = create_app()