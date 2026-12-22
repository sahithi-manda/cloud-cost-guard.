from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_DB_URL = "sqlite:///data/cloud_cost_guard.db"
MIGRATION_PATH = Path(__file__).resolve().parent / "migrations" / "001_initial_schema.sql"

DEFAULT_SERVICES: tuple[tuple[str, str, str, str], ...] = (
    ("EC2", "instance-hours", "additive", "Amazon EC2 compute runtime hours"),
    ("S3", "GB", "gauge", "Amazon S3 object storage consumption"),
    ("Lambda", "requests", "additive", "AWS Lambda serverless invocations"),
    ("DataTransfer", "GB", "additive", "Outbound AWS network data transfer"),
    ("RDS", "DB-hours", "additive", "Amazon RDS database instance hours"),
    ("EKS", "node-hours", "additive", "Amazon EKS worker node hours"),
)


def resolve_sqlite_path(db_url: str | None = None) -> Path:
    """Resolve a SQLite file path from a sqlite:/// URL or filesystem path."""
    raw = db_url or os.getenv("DATABASE_URL", DEFAULT_DB_URL)
    if raw.startswith("postgresql"):
        raise RuntimeError(
            "PostgreSQL URL configured without psycopg runtime; run via Docker or install psycopg."
        )
    if raw.startswith("sqlite:///"):
        target = Path(raw.removeprefix("sqlite:///"))
    else:
        target = Path(raw)
    if str(target) != ":memory:":
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


@contextmanager
def get_connection(db_url: str | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection configured with Row factory and foreign-key enforcement."""
    db_path = resolve_sqlite_path(db_url)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_url: str | None = None) -> Path:
    """Execute initial schema DDL and idempotently seed canonical AWS services."""
    ddl = MIGRATION_PATH.read_text(encoding="utf-8")
    db_path = resolve_sqlite_path(db_url)
    with get_connection(db_url) as conn:
        conn.executescript(ddl)
        conn.executemany(
            """
            INSERT INTO services (service_name, usage_unit, metric_type, description)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(service_name) DO UPDATE SET
                usage_unit = excluded.usage_unit,
                metric_type = excluded.metric_type,
                description = excluded.description
            """,
            DEFAULT_SERVICES,
        )
    return db_path
