from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.preprocess import (
    aggregate_daily_spend,
    chronological_split,
    clean_usage_data,
)
from cloud_cost_guard.data.schema import (
    AWSRegion,
    AWSService,
    AnomalyType,
    COMPUTE_SERVICES,
    EXPECTED_USAGE_UNITS,
    Environment,
)
from cloud_cost_guard.evaluation.metrics import (
    compute_interval_coverage,
    evaluate_anomaly_report,
)
from cloud_cost_guard.features.engineer import build_hourly_features
from cloud_cost_guard.models.anomaly_detector import (
    BaseAnomalyDetector,
    HybridCostGuardDetector,
    IsolationForestDetector,
    RollingMedianMADDetector,
    ZScoreAnomalyDetector,
    get_detector_metadata,
    load_detector,
)
from cloud_cost_guard.models.forecaster import (
    ARIMAForecaster,
    HoltWintersForecaster,
    MovingAverageForecaster,
    RidgeRecursiveForecaster,
    SeasonalNaiveForecaster,
    build_forecast_explanation,
    compute_forecast_feature_attributions,
    despike_training_series,
    evaluate_forecast,
)
from cloud_cost_guard.models.free_tier import (
    FreeTierForecast,
    ServiceEntitlement,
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


def _coerce_iso_date_to_utc(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            return f"{text}T00:00:00Z"
    return value


class HealthResponse(BaseModel):
    status: str
    detector_loaded: bool
    model_version: str = "v1"
    daily_history_days: int


class DailySpendInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: datetime
    total_cost_usd: float = Field(ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def normalize_date_input(cls, raw: Any) -> Any:
        if isinstance(raw, dict) and "date" in raw:
            data = dict(raw)
            data["date"] = _coerce_iso_date_to_utc(data["date"])
            return data
        return raw


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    horizon: int = Field(
        default=7,
        ge=1,
        le=30,
        validation_alias=AliasChoices("horizon", "horizon_days"),
    )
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
    explanation: str = ""
    top_feature_drivers: list[dict[str, Any]] = Field(default_factory=list)
    forecast: list[ForecastPoint]


class TelemetryRecordInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    account_id: str = Field(min_length=1, max_length=64)
    service: AWSService
    region: str = Field(default="us-east-1", min_length=1, max_length=32)
    environment: Environment = Environment.PROD
    resource_id: str = Field(min_length=1, max_length=64)
    usage_qty: float = Field(ge=0.0)
    usage_unit: str = Field(min_length=1, max_length=32)
    metric_type: Optional[Literal["additive", "gauge"]] = None
    cpu_utilization_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    network_out_gb: float = Field(default=0.0, ge=0.0)
    cost_usd: Optional[float] = Field(default=None, ge=0.0)
    is_billing_delayed: bool = False
    billing_period: Optional[str] = None
    usage_type: Optional[str] = None
    currency: Optional[str] = Field(default=None, min_length=3, max_length=3)

    @model_validator(mode="before")
    @classmethod
    def normalize_daily_aliases(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        data = dict(raw)
        if "timestamp" not in data and "date" in data:
            data["timestamp"] = _coerce_iso_date_to_utc(data.pop("date"))
        elif "timestamp" in data:
            data["timestamp"] = _coerce_iso_date_to_utc(data["timestamp"])
        if "usage_qty" not in data and "usage_amount" in data:
            data["usage_qty"] = data.pop("usage_amount")
        if "cpu_utilization_pct" not in data and "avg_cpu_utilization" in data:
            data["cpu_utilization_pct"] = data.pop("avg_cpu_utilization")
        return data

    @model_validator(mode="after")
    def validate_compute_cpu(self) -> TelemetryRecordInput:
        if self.is_billing_delayed and self.cost_usd is not None:
            raise ValueError("cost_usd must be null when is_billing_delayed is True")
        if self.service in COMPUTE_SERVICES and self.cpu_utilization_pct is None:
            raise ValueError(
                f"cpu_utilization_pct is required for compute service {self.service.value}"
            )
        allowed_units = EXPECTED_USAGE_UNITS.get(self.service)
        if allowed_units and self.usage_unit not in allowed_units:
            raise ValueError(
                f"Invalid usage_unit '{self.usage_unit}' for {self.service.value}; "
                f"expected one of {sorted(allowed_units)}"
            )
        return self


class AnomaliesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    records: list[TelemetryRecordInput] = Field(
        min_length=1,
        validation_alias=AliasChoices("records", "usage_records"),
    )


class DetectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    records: list[TelemetryRecordInput] = Field(
        min_length=1,
        validation_alias=AliasChoices("records", "usage_records"),
    )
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
    reason: str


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
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    records: list[TelemetryRecordInput] = Field(
        min_length=1,
        validation_alias=AliasChoices("records", "usage_records"),
    )
    billing_cycle_days: int = Field(default=30, ge=1, le=31)
    entitlements: Optional[list[ServiceEntitlement]] = None


class FreeTierResponse(BaseModel):
    services_tracked: int
    at_risk_or_exceeded_count: int
    forecasts: list[FreeTierForecast]


class DriftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    records: list[TelemetryRecordInput] = Field(
        min_length=1,
        validation_alias=AliasChoices("records", "usage_records"),
    )
    ks_threshold: float = Field(default=0.20, gt=0.0, le=1.0)


class RiskScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    records: list[TelemetryRecordInput] = Field(
        min_length=1,
        validation_alias=AliasChoices("records", "usage_records"),
    )
    entitlements: Optional[list[ServiceEntitlement]] = None
    billing_cycle_days: int = Field(default=30, ge=1, le=31)


class UsageForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    records: list[TelemetryRecordInput] = Field(
        min_length=1,
        validation_alias=AliasChoices("records", "usage_records"),
    )
    service: Optional[AWSService] = None
    billing_cycle_days: int = Field(default=30, ge=1, le=31)
    entitlements: Optional[list[ServiceEntitlement]] = None


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_ratio: float = Field(default=0.8, gt=0.5, lt=0.95)


class ForecastModelEvalItem(BaseModel):
    model: str
    mae: float
    rmse: float
    mape_pct: float
    interval_coverage_pct: Optional[float] = None


class AnomalyModelEvalItem(BaseModel):
    model: str
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float


class EvaluateResponse(BaseModel):
    forecast_train_days: int
    forecast_test_days: int
    best_forecast_model: str
    forecast_results: list[ForecastModelEvalItem]
    anomaly_test_rows: int
    best_anomaly_model: str
    anomaly_results: list[AnomalyModelEvalItem]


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
    attributions = compute_forecast_feature_attributions(clean_history)
    explanation = build_forecast_explanation(
        clean_history, preds_df, model_name, top_attributions=attributions
    )
    return ForecastResponse(
        model_used=model_name,
        horizon=horizon,
        total_predicted_spend_usd=total_spend,
        explanation=explanation,
        top_feature_drivers=attributions[:3],
        forecast=points,
    )


def _build_detection_reason(row: pd.Series) -> str:
    if not bool(row["predicted_anomaly"]):
        return "Within expected baseline."
    pred_type = str(row["predicted_type"])
    cost = float(row["cost_usd"])
    cpu = float(row["cpu_utilization_pct"])
    usage_ratio = float(row.get("usage_ratio_24h", 1.0))
    net_ratio = float(row.get("network_ratio_24h", 1.0))
    zscore = float(row.get("cost_zscore_24h", 0.0))

    reasons = {
        AnomalyType.IDLE_RESOURCE.value: (
            f"Idle compute resource: CPU at {cpu:.1f}% while incurring ${cost:.2f}/hr."
        ),
        AnomalyType.CRYPTO_MINING_SPIKE.value: (
            f"Compute spike: CPU at {cpu:.1f}% alongside {usage_ratio:.1f}x baseline usage."
        ),
        AnomalyType.STORAGE_RUNAWAY.value: (
            f"Storage/egress surge: network ratio {net_ratio:.1f}x and cost z-score {zscore:.2f}."
        ),
        AnomalyType.AUTOSCALING_BURST.value: (
            f"Usage increased {usage_ratio:.1f}x vs 24h rolling baseline (cost z-score {zscore:.2f})."
        ),
    }
    return reasons.get(pred_type, f"Anomalous usage detected (score {float(row['anomaly_score']):.3f}).")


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
            reason=_build_detection_reason(row),
        )
        for _, row in annotated.iterrows()
    ]
    return annotated, detections


def _compute_free_tier_response(
    records: list[TelemetryRecordInput],
    billing_cycle_days: int,
    entitlements: list[ServiceEntitlement] | None = None,
    service_filter: AWSService | None = None,
) -> FreeTierResponse:
    raw_df = pd.DataFrame([rec.model_dump(mode="json") for rec in records])
    clean_df = clean_usage_data(raw_df)
    if service_filter is not None:
        clean_df = clean_df[clean_df["service"] == service_filter.value]
        if clean_df.empty:
            raise HTTPException(
                status_code=400,
                detail=f"No telemetry records found for service {service_filter.value}.",
            )
    forecasts = forecast_all_free_tier_services(
        clean_df,
        billing_cycle_days=billing_cycle_days,
        entitlements=entitlements,
    )
    if service_filter is not None:
        accepted = (
            {"DataTransfer", "DATA_TRANSFER"}
            if service_filter == AWSService.DATA_TRANSFER
            else {service_filter.value}
        )
        forecasts = [item for item in forecasts if item.service in accepted]
    at_risk = sum(1 for item in forecasts if item.status in {"AT_RISK", "EXCEEDED"})
    return FreeTierResponse(
        services_tracked=len(forecasts),
        at_risk_or_exceeded_count=at_risk,
        forecasts=forecasts,
    )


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
        meta = get_detector_metadata(DEFAULT_MODEL_PATH) if detector is None else None
        application.state.model_version = str(meta["version"]) if meta and "version" in meta else "v1"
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
            model_version=str(getattr(application.state, "model_version", "v1")),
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
        return _compute_free_tier_response(
            records=req.records,
            billing_cycle_days=req.billing_cycle_days,
            entitlements=req.entitlements,
        )

    @ml_router.post("/free-tier-prediction", response_model=FreeTierResponse)
    def ml_free_tier_prediction(req: FreeTierRequest) -> FreeTierResponse:
        return _compute_free_tier_response(
            records=req.records,
            billing_cycle_days=req.billing_cycle_days,
            entitlements=req.entitlements,
        )

    @ml_router.post("/risk-score", response_model=RiskScoreReport)
    def ml_risk_score(req: RiskScoreRequest) -> RiskScoreReport:
        annotated, _ = _run_detection(
            getattr(application.state, "detector", None), req.records
        )
        ft_forecasts = forecast_all_free_tier_services(
            annotated,
            billing_cycle_days=req.billing_cycle_days,
            entitlements=req.entitlements,
        )
        return compute_risk_score(annotated, free_tier_forecasts=ft_forecasts)

    @ml_router.post("/drift", response_model=DriftReport)
    def ml_drift(req: DriftRequest) -> DriftReport:
        ref_df: pd.DataFrame | None = getattr(application.state, "reference_df", None)
        if ref_df is None or ref_df.empty:
            raise HTTPException(status_code=503, detail="Reference baseline not initialized")

        raw_df = pd.DataFrame([rec.model_dump(mode="json") for rec in req.records])
        current_df = build_hourly_features(clean_usage_data(raw_df))
        return detect_data_drift(ref_df, current_df, ks_threshold=req.ks_threshold)

    @ml_router.post("/usage-forecast", response_model=FreeTierResponse)
    def ml_usage_forecast(req: UsageForecastRequest) -> FreeTierResponse:
        return _compute_free_tier_response(
            records=req.records,
            billing_cycle_days=req.billing_cycle_days,
            entitlements=req.entitlements,
            service_filter=req.service,
        )

    @ml_router.post("/evaluate", response_model=EvaluateResponse)
    def ml_evaluate(req: EvaluateRequest) -> EvaluateResponse:
        daily_df: pd.DataFrame | None = getattr(application.state, "daily_df", None)
        ref_df: pd.DataFrame | None = getattr(application.state, "reference_df", None)
        if daily_df is None or len(daily_df) < 10 or ref_df is None or len(ref_df) < 48:
            raise HTTPException(
                status_code=400,
                detail="Insufficient daily or hourly history available for model evaluation.",
            )

        train_d, test_d = chronological_split(daily_df, train_ratio=req.train_ratio, time_col="date")
        clean_train_d = despike_training_series(train_d)
        horizon = len(test_d)
        y_true_d = test_d["total_cost_usd"]

        fc_candidates = [
            ("seasonal_naive", SeasonalNaiveForecaster(7).fit(train_d)),
            ("moving_average_7d", MovingAverageForecaster(7).fit(clean_train_d)),
            ("holt_winters", HoltWintersForecaster(7).fit(clean_train_d)),
            ("ridge_recursive", RidgeRecursiveForecaster(alpha=1.0).fit(clean_train_d)),
            ("arima", ARIMAForecaster(seasonal_periods=7).fit(clean_train_d)),
        ]
        fc_results: list[ForecastModelEvalItem] = []
        for model_name, fc_model in fc_candidates:
            pred_df = fc_model.predict(horizon)
            m = evaluate_forecast(y_true_d, pred_df["predicted_cost_usd"])
            coverage = (
                compute_interval_coverage(y_true_d, pred_df["lower_bound"], pred_df["upper_bound"])
                if {"lower_bound", "upper_bound"}.issubset(pred_df.columns)
                else None
            )
            fc_results.append(
                ForecastModelEvalItem(
                    model=model_name,
                    mae=m.mae,
                    rmse=m.rmse,
                    mape_pct=m.mape_pct,
                    interval_coverage_pct=coverage,
                )
            )
        best_fc = min(fc_results, key=lambda item: item.mae).model

        train_h, test_h = chronological_split(ref_df, train_ratio=0.5, time_col="timestamp")
        if "is_anomaly" not in test_h.columns or test_h["is_anomaly"].nunique() < 2:
            raise HTTPException(
                status_code=400,
                detail="Reference evaluation split lacks both normal and anomalous labels.",
            )

        y_true_h = test_h["is_anomaly"]
        det_candidates = [
            ("z_score", ZScoreAnomalyDetector(z_threshold=3.0).fit(train_h)),
            ("rolling_median_mad", RollingMedianMADDetector(window=24, z_threshold=3.5).fit(train_h)),
            ("isolation_forest", IsolationForestDetector(contamination=0.03).fit(train_h)),
            ("hybrid_cost_guard", HybridCostGuardDetector(contamination=0.025).fit(train_h)),
        ]
        anom_results: list[AnomalyModelEvalItem] = []
        for det_name, det_model in det_candidates:
            rep = evaluate_anomaly_report(
                y_true_h, det_model.predict(test_h), det_model.score_samples(test_h)
            )
            anom_results.append(
                AnomalyModelEvalItem(
                    model=det_name,
                    tp=rep.tp,
                    fp=rep.fp,
                    tn=rep.tn,
                    fn=rep.fn,
                    precision=rep.precision,
                    recall=rep.recall,
                    f1=rep.f1,
                    pr_auc=rep.pr_auc,
                    roc_auc=rep.roc_auc,
                )
            )
        best_anom = max(anom_results, key=lambda item: item.f1).model

        return EvaluateResponse(
            forecast_train_days=len(train_d),
            forecast_test_days=len(test_d),
            best_forecast_model=best_fc,
            forecast_results=fc_results,
            anomaly_test_rows=len(test_h),
            best_anomaly_model=best_anom,
            anomaly_results=anom_results,
        )

    application.include_router(ml_router)
    return application


app = create_app()