from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.auth import decode_access_token
from cloud_cost_guard.integrations.ml_client import MLServiceClient
from database.repositories.store import CostGuardRepository
from database.schemas import UserRecord
from notifications.dispatcher import NotificationDispatcher

bearer_scheme = HTTPBearer(auto_error=False)


def get_repo(request: Request) -> CostGuardRepository:
    return request.app.state.repo


def get_ml_client(request: Request) -> MLServiceClient:
    return request.app.state.ml_client


def get_dispatcher(request: Request) -> NotificationDispatcher:
    return request.app.state.dispatcher


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> UserRecord:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
        )
    secret = request.app.state.settings.auth_secret_key
    try:
        claims = decode_access_token(credentials.credentials, secret)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    repo: CostGuardRepository = request.app.state.repo
    user = repo.get_user_by_id(str(claims.get("sub", "")))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user no longer exists",
        )
    return user
