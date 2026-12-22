from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from database.connection import get_connection
from database.schemas import (
    CloudAccountRecord,
    NotificationSettingsRecord,
    UserRecord,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex


class CostGuardRepository:
    """Parameterized relational data access repository for Cloud Cost Guard."""

    def __init__(self, db_url: str | None = None) -> None:
        self.db_url = db_url

    # --- Users ---

    def create_user(self, email: str, full_name: str, password_hash: str) -> UserRecord:
        record = UserRecord(
            id=_new_id(),
            email=email.strip().lower(),
            full_name=full_name.strip(),
            password_hash=password_hash,
            created_at=_utc_now(),
        )
        with get_connection(self.db_url) as conn:
            conn.execute(
                """
                INSERT INTO users (id, email, full_name, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.email,
                    record.full_name,
                    record.password_hash,
                    record.created_at,
                ),
            )
        return record

    def get_user_by_email(self, email: str) -> UserRecord | None:
        with get_connection(self.db_url) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (email.strip().lower(),),
            ).fetchone()
        return UserRecord(**dict(row)) if row else None

    def get_user_by_id(self, user_id: str) -> UserRecord | None:
        with get_connection(self.db_url) as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return UserRecord(**dict(row)) if row else None

    # --- Cloud Accounts ---

    def upsert_cloud_account(
        self,
        user_id: str,
        aws_account_id: str,
        account_alias: str,
        role_arn: str,
        external_id: str | None = None,
        region: str = "us-east-1",
        environment: str = "prod",
        free_tier_type: str = "12_month_free",
    ) -> CloudAccountRecord:
        account_id = _new_id()
        now = _utc_now()
        with get_connection(self.db_url) as conn:
            conn.execute(
                """
                INSERT INTO cloud_accounts (
                    id, user_id, aws_account_id, account_alias, role_arn,
                    external_id, region, environment, free_tier_type, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, aws_account_id) DO UPDATE SET
                    account_alias = excluded.account_alias,
                    role_arn = excluded.role_arn,
                    external_id = excluded.external_id,
                    region = excluded.region,
                    environment = excluded.environment,
                    free_tier_type = excluded.free_tier_type
                """,
                (
                    account_id,
                    user_id,
                    aws_account_id.strip(),
                    account_alias.strip(),
                    role_arn.strip(),
                    external_id,
                    region,
                    environment,
                    free_tier_type,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM cloud_accounts WHERE user_id = ? AND aws_account_id = ?",
                (user_id, aws_account_id.strip()),
            ).fetchone()
        assert row is not None
        return CloudAccountRecord(**dict(row))

    def list_cloud_accounts(self, user_id: str) -> list[CloudAccountRecord]:
        with get_connection(self.db_url) as conn:
            rows = conn.execute(
                "SELECT * FROM cloud_accounts WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [CloudAccountRecord(**dict(r)) for r in rows]

    def get_cloud_account(self, account_db_id: str, user_id: str | None = None) -> CloudAccountRecord | None:
        with get_connection(self.db_url) as conn:
            if user_id is None:
                row = conn.execute(
                    "SELECT * FROM cloud_accounts WHERE id = ?",
                    (account_db_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM cloud_accounts WHERE id = ? AND user_id = ?",
                    (account_db_id, user_id),
                ).fetchone()
        return CloudAccountRecord(**dict(row)) if row else None

    def mark_account_synced(self, cloud_account_id: str) -> None:
        with get_connection(self.db_url) as conn:
            conn.execute(
                "UPDATE cloud_accounts SET last_synced_at = ? WHERE id = ?",
                (_utc_now(), cloud_account_id),
            )

    # --- Snapshots & Resources ---

    def upsert_daily_snapshots(
        self,
        cloud_account_id: str,
        records: list[dict[str, Any]],
    ) -> int:
        if not records:
            return 0
        with get_connection(self.db_url) as conn:
            for item in records:
                snap_date = str(item["date"])[:10]
                service = str(item["service"])
                resource_id = str(item["resource_id"])
                region = str(item.get("region", "us-east-1"))
                env = str(item.get("environment", "prod"))
                usage_type = item.get("usage_type")
                conn.execute(
                    """
                    INSERT INTO resources (
                        id, cloud_account_id, resource_id, service, region,
                        environment, usage_type, status, last_seen_date
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)
                    ON CONFLICT(cloud_account_id, resource_id, service) DO UPDATE SET
                        region = excluded.region,
                        environment = excluded.environment,
                        usage_type = excluded.usage_type,
                        last_seen_date = excluded.last_seen_date
                    """,
                    (_new_id(), cloud_account_id, resource_id, service, region, env, usage_type, snap_date),
                )
                conn.execute(
                    """
                    INSERT INTO usage_snapshots (
                        id, cloud_account_id, snapshot_date, service, resource_id,
                        region, environment, usage_type, usage_amount, usage_unit,
                        metric_type, avg_cpu_utilization, network_out_gb
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cloud_account_id, snapshot_date, resource_id, service) DO UPDATE SET
                        usage_amount = excluded.usage_amount,
                        usage_unit = excluded.usage_unit,
                        metric_type = excluded.metric_type,
                        avg_cpu_utilization = excluded.avg_cpu_utilization,
                        network_out_gb = excluded.network_out_gb
                    """,
                    (
                        _new_id(),
                        cloud_account_id,
                        snap_date,
                        service,
                        resource_id,
                        region,
                        env,
                        usage_type,
                        float(item["usage_amount"]),
                        str(item["usage_unit"]),
                        str(item.get("metric_type", "additive")),
                        item.get("avg_cpu_utilization"),
                        float(item.get("network_out_gb", 0.0)),
                    ),
                )
                is_delayed = 1 if bool(item.get("is_billing_delayed", False)) else 0
                cost_usd = None if is_delayed else item.get("cost_usd")
                conn.execute(
                    """
                    INSERT INTO cost_snapshots (
                        id, cloud_account_id, snapshot_date, service, resource_id,
                        cost_usd, currency, is_billing_delayed
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cloud_account_id, snapshot_date, resource_id, service) DO UPDATE SET
                        cost_usd = excluded.cost_usd,
                        is_billing_delayed = excluded.is_billing_delayed
                    """,
                    (
                        _new_id(),
                        cloud_account_id,
                        snap_date,
                        service,
                        resource_id,
                        None if cost_usd is None else float(cost_usd),
                        str(item.get("currency", "USD")),
                        is_delayed,
                    ),
                )
        return len(records)

    def upsert_free_tier_limits(
        self,
        cloud_account_id: str,
        entitlements: list[dict[str, Any]],
    ) -> int:
        if not entitlements:
            return 0
        with get_connection(self.db_url) as conn:
            for ent in entitlements:
                applicable = 1 if bool(ent.get("free_tier_applicable", True)) else 0
                limit = ent.get("monthly_free_limit")
                conn.execute(
                    """
                    INSERT INTO free_tier_limits (
                        id, cloud_account_id, service, usage_unit,
                        free_tier_type, free_tier_applicable, monthly_free_limit, metric_type
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cloud_account_id, service) DO UPDATE SET
                        usage_unit = excluded.usage_unit,
                        free_tier_type = excluded.free_tier_type,
                        free_tier_applicable = excluded.free_tier_applicable,
                        monthly_free_limit = excluded.monthly_free_limit,
                        metric_type = excluded.metric_type
                    """,
                    (
                        _new_id(),
                        cloud_account_id,
                        str(ent["service"]),
                        str(ent.get("usage_unit", "units")),
                        str(ent.get("free_tier_type", "12_month_free")),
                        applicable,
                        None if limit is None else float(limit),
                        str(ent.get("metric_type", "additive")),
                    ),
                )
        return len(entitlements)

    def list_usage(
        self,
        cloud_account_id: str | None = None,
        service: str | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT u.*, c.aws_account_id
            FROM usage_snapshots u
            JOIN cloud_accounts c ON c.id = u.cloud_account_id
            WHERE 1 = 1
        """
        params: list[Any] = []
        if cloud_account_id:
            query += " AND u.cloud_account_id = ?"
            params.append(cloud_account_id)
        if service:
            query += " AND u.service = ?"
            params.append(service)
        query += " ORDER BY u.snapshot_date ASC, u.service ASC"
        with get_connection(self.db_url) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def list_costs(self, cloud_account_id: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT cs.*, c.aws_account_id
            FROM cost_snapshots cs
            JOIN cloud_accounts c ON c.id = cs.cloud_account_id
            WHERE 1 = 1
        """
        params: list[Any] = []
        if cloud_account_id:
            query += " AND cs.cloud_account_id = ?"
            params.append(cloud_account_id)
        query += " ORDER BY cs.snapshot_date ASC, cs.service ASC"
        with get_connection(self.db_url) as conn:
            rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["is_billing_delayed"] = bool(item["is_billing_delayed"])
            out.append(item)
        return out

    def list_resources(self, cloud_account_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM resources WHERE 1 = 1"
        params: list[Any] = []
        if cloud_account_id:
            query += " AND cloud_account_id = ?"
            params.append(cloud_account_id)
        query += " ORDER BY service ASC, resource_id ASC"
        with get_connection(self.db_url) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def list_entitlements(self, cloud_account_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_url) as conn:
            rows = conn.execute(
                "SELECT * FROM free_tier_limits WHERE cloud_account_id = ?",
                (cloud_account_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            result.append(
                {
                    "service": item["service"],
                    "usage_unit": item["usage_unit"],
                    "free_tier_type": item["free_tier_type"],
                    "free_tier_applicable": bool(item["free_tier_applicable"]),
                    "monthly_free_limit": item["monthly_free_limit"],
                    "metric_type": item["metric_type"],
                }
            )
        return result

    def build_ml_payload_for_account(
        self,
        cloud_account_id: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with get_connection(self.db_url) as conn:
            rows = conn.execute(
                """
                SELECT
                    u.snapshot_date AS date,
                    c.aws_account_id AS account_id,
                    u.region,
                    u.environment,
                    u.service,
                    u.resource_id,
                    u.usage_type,
                    u.usage_amount,
                    u.usage_unit,
                    u.metric_type,
                    u.avg_cpu_utilization,
                    u.network_out_gb,
                    cs.cost_usd,
                    cs.currency,
                    cs.is_billing_delayed
                FROM usage_snapshots u
                JOIN cloud_accounts c ON c.id = u.cloud_account_id
                JOIN cost_snapshots cs
                  ON cs.cloud_account_id = u.cloud_account_id
                 AND cs.snapshot_date = u.snapshot_date
                 AND cs.resource_id = u.resource_id
                 AND cs.service = u.service
                WHERE u.cloud_account_id = ?
                ORDER BY u.snapshot_date ASC, u.resource_id ASC
                """,
                (cloud_account_id,),
            ).fetchall()
        records: list[dict[str, Any]] = []
        for r in rows:
            rec = dict(r)
            rec["is_billing_delayed"] = bool(rec["is_billing_delayed"])
            records.append(rec)
        return records, self.list_entitlements(cloud_account_id)

    # --- Alerts & Recommendations ---

    def replace_alerts(self, cloud_account_id: str, alerts: list[dict[str, Any]]) -> int:
        now = _utc_now()
        with get_connection(self.db_url) as conn:
            conn.execute("DELETE FROM alerts WHERE cloud_account_id = ?", (cloud_account_id,))
            for alert in alerts:
                conn.execute(
                    """
                    INSERT INTO alerts (
                        id, cloud_account_id, service, resource_id, severity,
                        alert_type, title, message, risk_score, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        _new_id(),
                        cloud_account_id,
                        str(alert["service"]),
                        alert.get("resource_id"),
                        str(alert["severity"]),
                        str(alert["alert_type"]),
                        str(alert["title"]),
                        str(alert["message"]),
                        alert.get("risk_score"),
                        now,
                    ),
                )
        return len(alerts)

    def list_alerts(self, cloud_account_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM alerts WHERE 1 = 1"
        params: list[Any] = []
        if cloud_account_id:
            query += " AND cloud_account_id = ?"
            params.append(cloud_account_id)
        query += " ORDER BY created_at DESC"
        with get_connection(self.db_url) as conn:
            rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["acknowledged"] = bool(item["acknowledged"])
            out.append(item)
        return out

    def replace_recommendations(self, cloud_account_id: str, recs: list[dict[str, Any]]) -> int:
        now = _utc_now()
        with get_connection(self.db_url) as conn:
            conn.execute(
                "DELETE FROM recommendations WHERE cloud_account_id = ?",
                (cloud_account_id,),
            )
            for rec in recs:
                conn.execute(
                    """
                    INSERT INTO recommendations (
                        id, cloud_account_id, resource_id, service, severity,
                        incident_type, title, action, explanation,
                        observed_waste_usd, estimated_monthly_savings_usd,
                        savings_estimated, automated_action_allowed, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        _new_id(),
                        cloud_account_id,
                        str(rec["resource_id"]),
                        str(rec["service"]),
                        str(rec["severity"]),
                        str(rec["incident_type"]),
                        str(rec["title"]),
                        str(rec["action"]),
                        str(rec["explanation"]),
                        float(rec.get("observed_waste_usd", 0.0)),
                        float(rec.get("estimated_monthly_savings_usd", 0.0)),
                        1 if bool(rec.get("savings_estimated", True)) else 0,
                        1 if bool(rec.get("automated_action_allowed", False)) else 0,
                        now,
                    ),
                )
        return len(recs)

    def list_recommendations(self, cloud_account_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM recommendations WHERE 1 = 1"
        params: list[Any] = []
        if cloud_account_id:
            query += " AND cloud_account_id = ?"
            params.append(cloud_account_id)
        query += " ORDER BY estimated_monthly_savings_usd DESC"
        with get_connection(self.db_url) as conn:
            rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["savings_estimated"] = bool(item["savings_estimated"])
            item["automated_action_allowed"] = bool(item["automated_action_allowed"])
            out.append(item)
        return out

    # --- Notification Settings ---

    def get_notification_settings(self, user_id: str) -> NotificationSettingsRecord | None:
        with get_connection(self.db_url) as conn:
            row = conn.execute(
                "SELECT * FROM notification_settings WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["email_enabled"] = bool(d["email_enabled"])
        d["slack_enabled"] = bool(d["slack_enabled"])
        d["telegram_enabled"] = bool(d["telegram_enabled"])
        return NotificationSettingsRecord(**d)

    def upsert_notification_settings(
        self,
        user_id: str,
        email_enabled: bool = True,
        email_address: str | None = None,
        slack_enabled: bool = False,
        slack_webhook_url: str | None = None,
        telegram_enabled: bool = False,
        telegram_chat_id: str | None = None,
        min_severity: str = "medium",
    ) -> NotificationSettingsRecord:
        now = _utc_now()
        with get_connection(self.db_url) as conn:
            conn.execute(
                """
                INSERT INTO notification_settings (
                    id, user_id, email_enabled, email_address, slack_enabled,
                    slack_webhook_url, telegram_enabled, telegram_chat_id,
                    min_severity, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    email_enabled = excluded.email_enabled,
                    email_address = excluded.email_address,
                    slack_enabled = excluded.slack_enabled,
                    slack_webhook_url = excluded.slack_webhook_url,
                    telegram_enabled = excluded.telegram_enabled,
                    telegram_chat_id = excluded.telegram_chat_id,
                    min_severity = excluded.min_severity,
                    updated_at = excluded.updated_at
                """,
                (
                    _new_id(),
                    user_id,
                    1 if email_enabled else 0,
                    email_address,
                    1 if slack_enabled else 0,
                    slack_webhook_url,
                    1 if telegram_enabled else 0,
                    telegram_chat_id,
                    min_severity,
                    now,
                ),
            )
        rec = self.get_notification_settings(user_id)
        assert rec is not None
        return rec
