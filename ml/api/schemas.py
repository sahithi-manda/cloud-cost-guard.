"""Pydantic v2 request and response schemas for the ML FastAPI router (Sprint 12)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from ml.config.constants import (
    SUPPORTED_SERVICES,
    VALID_FREE_TIER_TYPES,
    VALID_METRIC_TYPES,
)


class UsageBillingRecord(BaseModel):
    """Single daily AWS usage/billing record matching ETL contract."""

    date: str = Field(..., examples=["2026-06-01"], description="ISO date YYYY-MM-DD")
    billing_period: str = Field(..., examples=["2026-06"], description="YYYY-MM")
    account_id: str = Field(..., min_length=1, examples=["acct-startup-free"])
    region: str = Field(..., min_length=1, examples=["us-east-1"])
    service: str = Field(..., examples=["EC2"])
    resource_id: str = Field(..., min_length=1, examples=["ec2-web-01"])
    usage_type: str = Field(..., min_length=1, examples=["t3.micro"])
    usage_amount: float = Field(..., ge=0.0)
    usage_unit: str = Field(..., min_length=1, examples=["instance-hours"])
    metric_type: Literal["additive", "gauge"]
    cost_usd: float | None = Field(default=None, ge=0.0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    is_billing_delayed: bool = False
    avg_cpu_utilization: float | None = Field(default=None, ge=0.0, le=100.0)

    @field_validator("service")
    @classmethod
    def validate_service(cls, value: str) -> str:
        clean = value.strip()
        if clean not in SUPPORTED_SERVICES:
            raise ValueError(f"Unsupported service '{clean}'. Expected one of {SUPPORTED_SERVICES}.")
        return clean

    @field_validator("metric_type")
    @classmethod
    def validate_metric_type(cls, value: str) -> str:
        if value not in VALID_METRIC_TYPES:
            raise ValueError(f"Invalid metric_type '{value}'.")
        return value


class EntitlementRecord(BaseModel):
    """Account- and billing-period-specific free-tier entitlement record."""

    account_id: str = Field(..., min_length=1)
    billing_period: str = Field(..., examples=["2026-06"])
    service: str = Field(..., examples=["EC2"])
    usage_unit: str = Field(..., min_length=1)
    free_tier_type: str = Field(..., examples=["12_month_free"])
    free_tier_applicable: bool
    monthly_free_limit: float | None = Field(default=None, gt=0.0)
    period_start: str = Field(..., examples=["2026-06-01"])
    period_end: str = Field(..., examples=["2026-06-30"])

    @field_validator("free_tier_type")
    @classmethod
    def validate_free_tier_type(cls, value: str) -> str:
        if value not in VALID_FREE_TIER_TYPES:
            raise ValueError(f"Invalid free_tier_type '{value}'.")
        return value


class MLRequestPayload(BaseModel):
    """Shared request body sent by the main backend to all ML POST endpoints."""

    usage_records: list[UsageBillingRecord] = Field(..., min_length=1)
    entitlements: list[EntitlementRecord] = Field(..., min_length=1)
    horizon_days: int = Field(default=30, ge=1, le=90)
    account_budgets_usd: dict[str, float] | None = None


class MLHealthResponse(BaseModel):
    """Health and loaded model-version status response."""

    status: str
    model_version: str
    environment: str


class MLSectionResponse(BaseModel):
    """Standard envelope returned by every ML intelligence endpoint."""

    model_version: str
    horizon_days: int
    count: int
    disclaimer: str
    data: list[dict[str, Any]]
    explanations: list[dict[str, Any]] | None = None