from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.dependencies import get_current_user, get_repo
from backend.schemas import ConnectAccountRequest
from cloud.aws_client import validate_role_arn
from database.repositories.store import CostGuardRepository
from database.schemas import CloudAccountRecord, UserRecord

router = APIRouter(prefix="/accounts", tags=["Cloud Accounts"])


@router.post("/connect", response_model=CloudAccountRecord, status_code=status.HTTP_201_CREATED)
def connect_account(
    req: ConnectAccountRequest,
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> CloudAccountRecord:
    try:
        validated_arn = validate_role_arn(req.role_arn)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    return repo.upsert_cloud_account(
        user_id=user.id,
        aws_account_id=req.aws_account_id,
        account_alias=req.account_alias,
        role_arn=validated_arn,
        external_id=req.external_id,
        region=req.region,
        environment=req.environment,
        free_tier_type=req.free_tier_type,
    )


@router.get("", response_model=list[CloudAccountRecord])
def list_accounts(
    user: UserRecord = Depends(get_current_user),
    repo: CostGuardRepository = Depends(get_repo),
) -> list[CloudAccountRecord]:
    return repo.list_cloud_accounts(user.id)
