from __future__ import annotations

import re
import time
from typing import Any, Callable

ROLE_ARN_PATTERN = re.compile(r"^arn:aws:iam::\d{12}:role/[A-Za-z0-9+=,.@_-]+$")


def validate_role_arn(role_arn: str) -> str:
    """Validate an AWS IAM Role ARN before attempting STS AssumeRole."""
    cleaned = role_arn.strip()
    if not ROLE_ARN_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid IAM Role ARN '{role_arn}'; expected arn:aws:iam::<12-digit-id>:role/<name>"
        )
    return cleaned


def call_with_backoff(
    func: Callable[..., Any],
    *args: Any,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.2,
    **kwargs: Any,
) -> Any:
    """Execute an AWS SDK call with bounded exponential backoff on throttling errors."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            err_msg = str(exc).lower()
            if "throttling" not in err_msg and "rate exceeded" not in err_msg:
                raise
            if attempt + 1 < max_attempts:
                time.sleep(base_delay_seconds * (2**attempt))
    assert last_exc is not None
    raise last_exc


class AWSClientFactory:
    """STS AssumeRole factory producing scoped read-only boto3 service clients."""

    def __init__(
        self,
        role_arn: str,
        external_id: str | None = None,
        region_name: str = "us-east-1",
        boto3_session: Any | None = None,
    ) -> None:
        self.role_arn = validate_role_arn(role_arn)
        self.external_id = external_id
        self.region_name = region_name
        self._session = boto3_session

    def _get_session(self) -> Any:
        if self._session is not None:
            return self._session
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is required for live AWS collection; install platform requirements or use demo mode."
            ) from exc

        sts = boto3.client("sts", region_name=self.region_name)
        params: dict[str, Any] = {
            "RoleArn": self.role_arn,
            "RoleSessionName": "CloudCostGuardReadOnly",
        }
        if self.external_id:
            params["ExternalId"] = self.external_id
        creds = call_with_backoff(sts.assume_role, **params)["Credentials"]
        self._session = boto3.Session(
            aws_access_key_id=creds["AccessKeyId"],
            aws_secret_access_key=creds["SecretAccessKey"],
            aws_session_token=creds["SessionToken"],
            region_name=self.region_name,
        )
        return self._session

    def client(self, service_name: str, region_name: str | None = None) -> Any:
        session = self._get_session()
        return session.client(service_name, region_name=region_name or self.region_name)
