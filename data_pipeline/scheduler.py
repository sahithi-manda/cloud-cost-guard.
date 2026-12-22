from __future__ import annotations

from cloud_cost_guard.integrations.ml_client import MLServiceClient
from data_pipeline.ingestion_service import sync_account_pipeline
from database.connection import get_connection, init_db
from database.repositories.store import CostGuardRepository
from notifications.dispatcher import NotificationDispatcher


def run_daily_sync_for_all_accounts(
    db_url: str | None = None,
    ml_base_url: str | None = None,
    use_demo_data: bool = True,
    days: int = 14,
) -> list[dict]:
    """Scheduled entrypoint syncing every connected AWS account in PostgreSQL/SQLite."""
    init_db(db_url)
    repo = CostGuardRepository(db_url)
    dispatcher = NotificationDispatcher(dry_run=True)

    with get_connection(db_url) as conn:
        account_rows = conn.execute("SELECT id FROM cloud_accounts").fetchall()

    results = []
    with MLServiceClient(base_url=ml_base_url) as ml_client:
        for row in account_rows:
            results.append(
                sync_account_pipeline(
                    repo=repo,
                    ml_client=ml_client,
                    cloud_account_id=str(row["id"]),
                    dispatcher=dispatcher,
                    use_demo_data=use_demo_data,
                    days=days,
                )
            )
    return results


if __name__ == "__main__":
    summary = run_daily_sync_for_all_accounts(use_demo_data=True)
    print(f"Synced {len(summary)} connected account(s).")
