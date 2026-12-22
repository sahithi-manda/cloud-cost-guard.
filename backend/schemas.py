from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=5, max_length=120)
    full_name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=6, max_length=128)


class UserProfile(BaseModel):
    id: str
    email: str
    full_name: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserProfile


class ConnectAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aws_account_id: str = Field(pattern=r"^\d{12}$")
    account_alias: str = Field(min_length=1, max_length=80)
    role_arn: str = Field(min_length=20, max_length=200)
    external_id: Optional[str] = None
    region: str = "us-east-1"
    environment: Literal["prod", "staging", "dev"] = "prod"
    free_tier_type: Literal["12_month_free", "always_free", "trial", "none"] = "12_month_free"


class PipelineSyncRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cloud_account_id: str
    use_demo_data: bool = True
    days: int = Field(default=14, ge=3, le=90)


class NotificationSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email_enabled: bool = True
    email_address: Optional[str] = None
    slack_enabled: bool = False
    slack_webhook_url: Optional[str] = None
    telegram_enabled: bool = False
    telegram_chat_id: Optional[str] = None
    min_severity: Literal["low", "medium", "high", "critical"] = "medium"


class DashboardResponse(BaseModel):
    total_accounts: int
    total_spend_usd: float
    overall_utilization_pct: float
    predicted_exhaustion_days: Optional[float] = None
    risk_score: float
    risk_tier: str
    active_alerts_count: int
    recommendations_count: int
    estimated_monthly_savings_usd: float
    ml_service_status: str
    free_tier_forecasts: list[dict[str, Any]]
    cost_forecast: list[dict[str, Any]]
    cost_forecast_explanation: str = ""
    daily_spend_trend: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
