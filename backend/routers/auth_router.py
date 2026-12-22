from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.auth import create_access_token, hash_password, verify_password
from backend.dependencies import get_repo
from backend.schemas import LoginRequest, RegisterRequest, TokenResponse, UserProfile
from database.repositories.store import CostGuardRepository

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(
    req: RegisterRequest,
    request: Request,
    repo: CostGuardRepository = Depends(get_repo),
) -> TokenResponse:
    existing = repo.get_user_by_email(req.email)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )
    user = repo.create_user(req.email, req.full_name, hash_password(req.password))
    repo.upsert_notification_settings(user.id, email_enabled=True, email_address=user.email)
    settings = request.app.state.settings
    token = create_access_token(
        subject=user.id,
        email=user.email,
        secret_key=settings.auth_secret_key,
        ttl_minutes=settings.token_ttl_minutes,
    )
    return TokenResponse(
        access_token=token,
        user=UserProfile(id=user.id, email=user.email, full_name=user.full_name),
    )


@router.post("/login", response_model=TokenResponse)
def login(
    req: LoginRequest,
    request: Request,
    repo: CostGuardRepository = Depends(get_repo),
) -> TokenResponse:
    user = repo.get_user_by_email(req.email)
    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    settings = request.app.state.settings
    token = create_access_token(
        subject=user.id,
        email=user.email,
        secret_key=settings.auth_secret_key,
        ttl_minutes=settings.token_ttl_minutes,
    )
    return TokenResponse(
        access_token=token,
        user=UserProfile(id=user.id, email=user.email, full_name=user.full_name),
    )
