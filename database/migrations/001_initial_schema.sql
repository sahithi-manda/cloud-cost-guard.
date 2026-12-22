-- Cloud Cost Guard Initial Relational Schema (Portable SQLite & PostgreSQL DDL)

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cloud_accounts (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    aws_account_id TEXT NOT NULL,
    account_alias TEXT NOT NULL,
    role_arn TEXT NOT NULL,
    external_id TEXT,
    region TEXT NOT NULL DEFAULT 'us-east-1',
    environment TEXT NOT NULL DEFAULT 'prod',
    free_tier_type TEXT NOT NULL DEFAULT '12_month_free',
    created_at TEXT NOT NULL,
    last_synced_at TEXT,
    UNIQUE(user_id, aws_account_id)
);

CREATE TABLE IF NOT EXISTS services (
    service_name TEXT PRIMARY KEY,
    usage_unit TEXT NOT NULL,
    metric_type TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resources (
    id TEXT PRIMARY KEY,
    cloud_account_id TEXT NOT NULL REFERENCES cloud_accounts(id) ON DELETE CASCADE,
    resource_id TEXT NOT NULL,
    service TEXT NOT NULL REFERENCES services(service_name),
    region TEXT NOT NULL,
    environment TEXT NOT NULL,
    usage_type TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    last_seen_date TEXT NOT NULL,
    UNIQUE(cloud_account_id, resource_id, service)
);

CREATE TABLE IF NOT EXISTS usage_snapshots (
    id TEXT PRIMARY KEY,
    cloud_account_id TEXT NOT NULL REFERENCES cloud_accounts(id) ON DELETE CASCADE,
    snapshot_date TEXT NOT NULL,
    service TEXT NOT NULL REFERENCES services(service_name),
    resource_id TEXT NOT NULL,
    region TEXT NOT NULL,
    environment TEXT NOT NULL,
    usage_type TEXT,
    usage_amount REAL NOT NULL,
    usage_unit TEXT NOT NULL,
    metric_type TEXT NOT NULL,
    avg_cpu_utilization REAL,
    network_out_gb REAL NOT NULL DEFAULT 0.0,
    UNIQUE(cloud_account_id, snapshot_date, resource_id, service)
);

CREATE TABLE IF NOT EXISTS cost_snapshots (
    id TEXT PRIMARY KEY,
    cloud_account_id TEXT NOT NULL REFERENCES cloud_accounts(id) ON DELETE CASCADE,
    snapshot_date TEXT NOT NULL,
    service TEXT NOT NULL REFERENCES services(service_name),
    resource_id TEXT NOT NULL,
    cost_usd REAL,
    currency TEXT NOT NULL DEFAULT 'USD',
    is_billing_delayed INTEGER NOT NULL DEFAULT 0,
    UNIQUE(cloud_account_id, snapshot_date, resource_id, service)
);

CREATE TABLE IF NOT EXISTS free_tier_limits (
    id TEXT PRIMARY KEY,
    cloud_account_id TEXT NOT NULL REFERENCES cloud_accounts(id) ON DELETE CASCADE,
    service TEXT NOT NULL REFERENCES services(service_name),
    usage_unit TEXT NOT NULL,
    free_tier_type TEXT NOT NULL,
    free_tier_applicable INTEGER NOT NULL DEFAULT 1,
    monthly_free_limit REAL,
    metric_type TEXT NOT NULL DEFAULT 'additive',
    UNIQUE(cloud_account_id, service)
);

CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    cloud_account_id TEXT NOT NULL REFERENCES cloud_accounts(id) ON DELETE CASCADE,
    service TEXT NOT NULL,
    resource_id TEXT,
    severity TEXT NOT NULL,
    alert_type TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    risk_score REAL,
    created_at TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS recommendations (
    id TEXT PRIMARY KEY,
    cloud_account_id TEXT NOT NULL REFERENCES cloud_accounts(id) ON DELETE CASCADE,
    resource_id TEXT NOT NULL,
    service TEXT NOT NULL,
    severity TEXT NOT NULL,
    incident_type TEXT NOT NULL,
    title TEXT NOT NULL,
    action TEXT NOT NULL,
    explanation TEXT NOT NULL,
    observed_waste_usd REAL NOT NULL DEFAULT 0.0,
    estimated_monthly_savings_usd REAL NOT NULL DEFAULT 0.0,
    savings_estimated INTEGER NOT NULL DEFAULT 1,
    automated_action_allowed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notification_settings (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    email_enabled INTEGER NOT NULL DEFAULT 1,
    email_address TEXT,
    slack_enabled INTEGER NOT NULL DEFAULT 0,
    slack_webhook_url TEXT,
    telegram_enabled INTEGER NOT NULL DEFAULT 0,
    telegram_chat_id TEXT,
    min_severity TEXT NOT NULL DEFAULT 'medium',
    updated_at TEXT NOT NULL
);
