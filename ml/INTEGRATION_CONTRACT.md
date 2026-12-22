# Cloud Cost Guard — AI/ML <-> Backend Integration Contract

## Mounting the ML Router (Main FastAPI Backend)

```python
# Cloud Cost Guard — AI/ML <-> Backend Integration Contract

## Mounting the ML Router (Main FastAPI Backend)

```python
from ml.api.router import router as ml_router

app.include_router(ml_router)
```

All endpoints live under `/ml` with Pydantic v2 validation (`ml/api/schemas.py`).

## Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/ml/health` | Returns service status and active persisted model version |
| `POST` | `/ml/forecast` | Account-level daily cost forecasts (with 95% bounds) |
| `POST` | `/ml/usage-forecast` | Unit-safe service-level daily usage forecasts |
| `POST` | `/ml/free-tier-prediction` | Quota utilization, remaining quota & exhaustion dates |
| `POST` | `/ml/anomalies` | Flagged usage/cost/idle-EC2 anomalies + explanations |
| `POST` | `/ml/risk-score` | Interpretable `0-100` risk scores & severity tiers |
| `POST` | `/ml/recommendations` | Prioritized read-only FinOps recommendations + XAI |

## Shared Request Payload (JSON)

```json
{
  "usage_records": [
    {
      "date": "2026-06-01",
      "billing_period": "2026-06",
      "account_id": "acct-startup-free",
      "region": "us-east-1",
      "service": "EC2",
      "resource_id": "ec2-web-01",
      "usage_type": "t3.micro",
      "usage_amount": 24.0,
      "usage_unit": "instance-hours",
      "metric_type": "additive",
      "cost_usd": 0.0,
      "currency": "USD",
      "is_billing_delayed": false,
      "avg_cpu_utilization": 32.5
    }
  ],
  "entitlements": [
    {
      "account_id": "acct-startup-free",
      "billing_period": "2026-06",
      "service": "EC2",
      "usage_unit": "instance-hours",
      "free_tier_type": "12_month_free",
      "free_tier_applicable": true,
      "monthly_free_limit": 750.0,
      "period_start": "2026-06-01",
      "period_end": "2026-06-30"
    }
  ],
  "horizon_days": 30,
  "account_budgets_usd": null
}
```

## Important Rules for ETL Integration

1. Use `null` (never `0.0`) for delayed/missing `cost_usd` with `is_billing_delayed: true`.
2. Use `null` for `avg_cpu_utilization` on non-EC2 services.
3. Never mix usage units across services (`EC2=instance-hours`, `S3=GB/gauge`, `Lambda=requests`, `DataTransfer=GB/additive`).
4. Pass `free_tier_applicable: false` and `monthly_free_limit: null` for accounts without a quota.
5. Never pass synthetic label columns (`is_anomaly`, `anomaly_type`, `scenario_name`) in production requests.
6. Recommendations are strictly read-only (`automated_action_allowed: false`).
```

All endpoints live under `/ml` with Pydantic v2 validation (`ml/api/schemas.py`).

## Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/ml/health` | Returns service status and active persisted model version |
| `POST` | `/ml/forecast` | Account-level daily cost forecasts (with 95% bounds) |
| `POST` | `/ml/usage-forecast` | Unit-safe service-level daily usage forecasts |
| `POST` | `/ml/free-tier-prediction` | Quota utilization, remaining quota & exhaustion dates |
| `POST` | `/ml/anomalies` | Flagged usage/cost/idle-EC2 anomalies + explanations |
| `POST` | `/ml/risk-score` | Interpretable `0-100` risk scores & severity tiers |
| `POST` | `/ml/recommendations` | Prioritized read-only FinOps recommendations + XAI |

## Shared Request Payload (JSON)

```json
{
  "usage_records": [
    {
      "date": "2026-06-01",
      "billing_period": "2026-06",
      "account_id": "acct-startup-free",
      "region": "us-east-1",
      "service": "EC2",
      "resource_id": "ec2-web-01",
      "usage_type": "t3.micro",
      "usage_amount": 24.0,
      "usage_unit": "instance-hours",
      "metric_type": "additive",
      "cost_usd": 0.0,
      "currency": "USD",
      "is_billing_delayed": false,
      "avg_cpu_utilization": 32.5
    }
  ],
  "entitlements": [
    {
      "account_id": "acct-startup-free",
      "billing_period": "2026-06",
      "service": "EC2",
      "usage_unit": "instance-hours",
      "free_tier_type": "12_month_free",
      "free_tier_applicable": true,
      "monthly_free_limit": 750.0,
      "period_start": "2026-06-01",
      "period_end": "2026-06-30"
    }
  ],
  "horizon_days": 30,
  "account_budgets_usd": null
}
```

## Important Rules for ETL Integration

1. Use `null` (never `0.0`) for delayed/missing `cost_usd` with `is_billing_delayed: true`.
2. Use `null` for `avg_cpu_utilization` on non-EC2 services.
3. Never mix usage units across services (`EC2=instance-hours`, `S3=GB/gauge`, `Lambda=requests`, `DataTransfer=GB/additive`).
4. Pass `free_tier_applicable: false` and `monthly_free_limit: null` for accounts without a quota.
5. Never pass synthetic label columns (`is_anomaly`, `anomaly_type`, `scenario_name`) in production requests.
6. Recommendations are strictly read-only (`automated_action_allowed: false`).