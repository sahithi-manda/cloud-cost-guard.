from __future__ import annotations

import os
import secrets
from dataclasses import dataclass


@dataclass(frozen=True)
class BackendSettings:
    """Runtime settings for the Cloud Cost Guard main FastAPI backend."""

    db_url: str
    ml_service_url: str
    auth_secret_key: str
    token_ttl_minutes: int


def load_backend_settings(
    db_url: str | None = None,
    ml_service_url: str | None = None,
    auth_secret: str | None = None,
) -> BackendSettings:
    resolved_secret = (
        auth_secret
        or os.getenv("AUTH_SECRET_KEY")
        or secrets.token_urlsafe(32)
    )
    return BackendSettings(
        db_url=db_url or os.getenv("DATABASE_URL", "sqlite:///data/cloud_cost_guard.db"),
        ml_service_url=ml_service_url or os.getenv("ML_SERVICE_URL", "http://127.0.0.1:8001"),
        auth_secret_key=resolved_secret,
        token_ttl_minutes=int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120")),
    )
