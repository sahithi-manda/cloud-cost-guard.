from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.dependencies import (
    get_current_user,
    get_dispatcher,
    get_ml_client,
    get_repo,
)
from backend.schemas import DashboardResponse, NotificationSettingsUpdate, PipelineSyncRequest
from backend.services.dashboard_service import build_dashboard_summary
from cloud_cost_guard.integrations.ml_client import MLClientError, MLServiceClient
from data_pipeline.ingestion_service import sync_account_pipeline
from database.repositories.store import CostGuardRepository
from database.schemas import NotificationSettingsRecord, UserRecord
from notifications.dispatcher import NotificationDispatcher

router = APIRouter(tags=["Monitoring & FinOps"])


def _resolve_account_ids(
    repo: CostGuardRepository,
    user: UserRecord,
    account_id: str | None,
) -> list[str]:
    accounts = repo.list_cloud_accounts(user.id)
    if account_id is not None:
        if not any(a.id == account_id for a in accounts):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Cloud account not found",
            )
        return [account_id]
    return [a.id for a in accounts]


@router.get("/usage")
def get_usage(
    account_id: str | None = Query(default=None),
    service: str | None = Query(default=None),
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for acct_id in _resolve_account_ids(repo, user, account_id):
        rows.extend(repo.list_usage(cloud_account_id=acct_id, service=service))
    return rows


@router.get("/costs")
def get_costs(
    account_id: str | None = Query(default=None),
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for acct_id in _resolve_account_ids(repo, user, account_id):
        rows.extend(repo.list_costs(cloud_account_id=acct_id))
    return rows


@router.get("/resources")
def get_resources(
    account_id: str | None = Query(default=None),
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for acct_id in _resolve_account_ids(repo, user, account_id):
        rows.extend(repo.list_resources(cloud_account_id=acct_id))
    return rows


@router.get("/alerts")
def get_alerts(
    account_id: str | None = Query(default=None),
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for acct_id in _resolve_account_ids(repo, user, account_id):
        rows.extend(repo.list_alerts(cloud_account_id=acct_id))
    return rows


@router.get("/recommendations")
def get_recommendations(
    account_id: str | None = Query(default=None),
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for acct_id in _resolve_account_ids(repo, user, account_id):
        rows.extend(repo.list_recommendations(cloud_account_id=acct_id))
    return rows


@router.get("/dashboard", response_model=DashboardResponse)
def get_dashboard(
    account_id: str | None = Query(default=None),
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
    ml_client: MLServiceClient = Depends(get_ml_client),
) -> DashboardResponse:
    if account_id is not None:
        _resolve_account_ids(repo, user, account_id)
    return build_dashboard_summary(repo, ml_client, user_id=user.id, account_id=account_id)


@router.post("/pipeline/sync")
def trigger_pipeline_sync(
    req: PipelineSyncRequest,
    request: Request,
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
    ml_client: MLServiceClient = Depends(get_ml_client),
    dispatcher: NotificationDispatcher = Depends(get_dispatcher),
) -> dict[str, Any]:
    account = repo.get_cloud_account(req.cloud_account_id, user_id=user.id)
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cloud account not found",
        )
    try:
        result = sync_account_pipeline(
            repo=repo,
            ml_client=ml_client,
            cloud_account_id=account.id,
            dispatcher=dispatcher,
            use_demo_data=req.use_demo_data,
            days=req.days,
        )
    except MLClientError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"ML service communication error: {exc}",
        ) from exc

    request.app.state.pipeline_sync_count += 1
    return result


@router.get("/notifications/settings", response_model=NotificationSettingsRecord)
def get_notification_settings(
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> NotificationSettingsRecord:
    settings = repo.get_notification_settings(user.id)
    if settings is None:
        settings = repo.upsert_notification_settings(
            user_id=user.id,
            email_enabled=True,
            email_address=user.email,
        )
    return settings


@router.put("/notifications/settings", response_model=NotificationSettingsRecord)
def update_notification_settings(
    req: NotificationSettingsUpdate,
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> NotificationSettingsRecord:
    return repo.upsert_notification_settings(
        user_id=user.id,
        email_enabled=req.email_enabled,
        email_address=req.email_address,
        slack_enabled=req.slack_enabled,
        slack_webhook_url=req.slack_webhook_url,
        telegram_enabled=req.telegram_enabled,
        telegram_chat_id=req.telegram_chat_id,
        min_severity=req.min_severity,
    )
