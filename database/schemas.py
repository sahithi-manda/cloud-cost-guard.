from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict


class UserRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    email: str
    full_name: str
    password_hash: str
    created_at: str


class CloudAccountRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    user_id: str
    aws_account_id: str
    account_alias: str
    role_arn: str
    external_id: Optional[str] = None
    region: str = "us-east-1"
    environment: str = "prod"
    free_tier_type: str = "12_month_free"
    created_at: str
    last_synced_at: Optional[str] = None


class NotificationSettingsRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    user_id: str
    email_enabled: bool = True
    email_address: Optional[str] = None
    slack_enabled: bool = False
    slack_webhook_url: Optional[str] = None
    telegram_enabled: bool = False
    telegram_chat_id: Optional[str] = None
    min_severity: str = "medium"
    updated_at: str
