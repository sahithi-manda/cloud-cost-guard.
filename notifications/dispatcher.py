from __future__ import annotations

import os
from typing import Any

import httpx

SEVERITY_RANK: dict[str, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,
}


def format_alert_digest(account_alias: str, alerts: list[dict[str, Any]]) -> str:
    """Format prioritized cloud cost alerts into a plain-language notification message."""
    lines = [f"[Cloud Cost Guard] {len(alerts)} alert(s) for account '{account_alias}':"]
    for item in alerts:
        sev = str(item.get("severity", "medium")).upper()
        title = str(item.get("title", "Usage Alert"))
        msg = str(item.get("message", ""))
        lines.append(f"- [{sev}] {title}: {msg}")
    return "\n".join(lines)


class NotificationDispatcher:
    """Dispatches cost and quota exhaustion alerts via Email, Slack, or Telegram."""

    def __init__(self, dry_run: bool = True, timeout_seconds: float = 5.0) -> None:
        self.dry_run = dry_run
        self.timeout_seconds = timeout_seconds

    def dispatch(
        self,
        account_alias: str,
        alerts: list[dict[str, Any]],
        settings: Any | None,
    ) -> list[dict[str, Any]]:
        """Filter alerts by severity threshold and send across enabled channels."""
        if not alerts:
            return []

        min_sev = str(getattr(settings, "min_severity", "medium") or "medium").lower()
        min_rank = SEVERITY_RANK.get(min_sev, 1)
        eligible = [
            a
            for a in alerts
            if SEVERITY_RANK.get(str(a.get("severity", "medium")).lower(), 1) >= min_rank
        ]
        if not eligible:
            return []

        digest = format_alert_digest(account_alias, eligible)
        receipts: list[dict[str, Any]] = []

        if settings is None or getattr(settings, "email_enabled", True):
            recipient = getattr(settings, "email_address", None) or "owner@cloud-cost-guard.local"
            receipts.append(
                {
                    "channel": "email",
                    "target": recipient,
                    "alert_count": len(eligible),
                    "status": "simulated" if self.dry_run else "queued",
                    "preview": digest,
                }
            )

        if settings is not None and getattr(settings, "slack_enabled", False):
            webhook = getattr(settings, "slack_webhook_url", None)
            status = "simulated"
            if not self.dry_run and webhook:
                try:
                    resp = httpx.post(webhook, json={"text": digest}, timeout=self.timeout_seconds)
                    resp.raise_for_status()
                    status = "sent"
                except httpx.HTTPError:
                    status = "failed"
            receipts.append(
                {
                    "channel": "slack",
                    "target": webhook or "unconfigured",
                    "alert_count": len(eligible),
                    "status": status,
                    "preview": digest,
                }
            )

        if settings is not None and getattr(settings, "telegram_enabled", False):
            chat_id = getattr(settings, "telegram_chat_id", None)
            token = os.getenv("TELEGRAM_BOT_TOKEN")
            status = "simulated"
            if not self.dry_run and chat_id and token:
                try:
                    url = f"https://api.telegram.org/bot{token}/sendMessage"
                    resp = httpx.post(
                        url,
                        json={"chat_id": chat_id, "text": digest},
                        timeout=self.timeout_seconds,
                    )
                    resp.raise_for_status()
                    status = "sent"
                except httpx.HTTPError:
                    status = "failed"
            receipts.append(
                {
                    "channel": "telegram",
                    "target": chat_id or "unconfigured",
                    "alert_count": len(eligible),
                    "status": status,
                    "preview": digest,
                }
            )

        return receipts
