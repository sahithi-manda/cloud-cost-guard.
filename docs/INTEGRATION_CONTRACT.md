# Cloud Cost Guard — ML Engine Integration Contract (`port 8001`)

Canonical integration specification for the `src/cloud_cost_guard/` FastAPI ML microservice on `main`.

## 1. Running the ML Service (Local & Docker Compose)

Local development:

```powershell
$env:PYTHONPATH = "src"
uvicorn cloud_cost_guard.api.main:app --host 0.0.0.0 --port 8001 --reload
```

Docker Compose service snippet (for `docker-compose.yml` alongside `backend` and `postgres`):

```yaml
services:
  ml-engine:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8001:8001"
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/ml/health')"]
      interval: 30s
      timeout: 5s
      retries: 3
```

---

## 2. Endpoints Under `/ml`

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/ml/health` | Service readiness, `model_version` (`v1`), SHA-256-verified detector status, baseline history days |
| `POST` | `/ml/forecast` | Account-level daily cost forecasts (`arima`, `holt_winters`, `ridge`) with 95% confidence bounds |
| `POST` | `/ml/usage-forecast` | Unit-safe service usage forecast (7d/30d, exhaustion date, `confidence`, `data_period`) |
| `POST` | `/ml/free-tier` | Free-tier quota exhaustion predictions (`POST /ml/free-tier-prediction` also supported as alias) |
| `POST` | `/ml/anomalies` | Hybrid Isolation Forest + sustained-idle anomaly detections with human-readable `reason` |
| `POST` | `/ml/risk-score` | Interpretable `0-100` account & per-resource risk score and severity tier |
| `POST` | `/ml/recommendations` | Prioritized FinOps remediation playbook + waste & monthly savings (omits delayed billing) |
| `POST` | `/ml/drift` | Two-sample Kolmogorov-Smirnov (`scipy.stats.ks_2samp`) feature drift check |
| `POST` | `/ml/evaluate` | Holdout benchmark across 5 forecasters and 4 anomaly detectors (`PR-AUC`, `ROC-AUC`, `interval_coverage_pct`) |

---

## 3. Shared Daily Request Payload (`backend` -> `ml-engine:8001`)

Both `usage_records` and `records` are accepted as the outer array key, and both daily fields (`date`, `usage_amount`, `avg_cpu_utilization`) and hourly fields (`timestamp`, `usage_qty`, `cpu_utilization_pct`) normalize cleanly into the ML pipeline:

```json
{
  "usage_records": [
    {
      "date": "2026-06-01",
      "billing_period": "2026-06",
      "account_id": "123456789012",
      "region": "us-east-1",
      "environment": "prod",
      "service": "S3",
      "resource_id": "bucket-logs-prod",
      "usage_type": "TimedStorage-ByteHrs",
      "usage_amount": 3.4,
      "usage_unit": "GB",
      "metric_type": "gauge",
      "cost_usd": 0.08,
      "currency": "USD",
      "is_billing_delayed": false,
      "avg_cpu_utilization": null
    },
    {
      "date": "2026-06-02",
      "billing_period": "2026-06",
      "account_id": "123456789012",
      "region": "us-east-1",
      "environment": "prod",
      "service": "EC2",
      "resource_id": "i-0idle-web-01",
      "usage_type": "t3.micro",
      "usage_amount": 24.0,
      "usage_unit": "instance-hours",
      "metric_type": "additive",
      "cost_usd": null,
      "currency": "USD",
      "is_billing_delayed": true,
      "avg_cpu_utilization": 1.2
    }
  ],
  "entitlements": [
    {
      "service": "EC2",
      "free_tier_type": "none",
      "free_tier_applicable": false,
      "monthly_free_limit": null
    },
    {
      "service": "S3",
      "usage_unit": "GB",
      "free_tier_type": "12_month_free",
      "free_tier_applicable": true,
      "monthly_free_limit": 5.0,
      "metric_type": "gauge"
    }
  ],
  "billing_cycle_days": 30
}
```

### Mandatory Integration Invariants

1. **Canonical service names & units:**
   - `EC2`: `vCPU-hours` or `instance-hours` (requires `cpu_utilization_pct` / `avg_cpu_utilization`)
   - `S3`: `GB-month` (`additive` if already prorated by Cost Explorer) or `GB` (`gauge` if CloudWatch daily snapshot)
   - `Lambda`: `1M-requests` or `requests`
   - `DataTransfer`: `GB` (`additive`)
   - `RDS`: `DB-hours` (requires CPU), `EKS`: `node-hours` (requires CPU)
2. **Per-row `metric_type`:** Send `"additive"` for cumulative consumption (EC2 hours, Lambda requests, Cost Explorer prorated `GB-month`, DataTransfer) and `"gauge"` for daily snapshot levels (CloudWatch S3 `GB`). Mixing `"additive"` and `"gauge"` for the same service in a single request returns an error.
3. **Delayed billing:** Always send `cost_usd: null` with `is_billing_delayed: true` (never `0.0`). API validation rejects non-null `cost_usd` when `is_billing_delayed` is `true`, and `/ml/recommendations` sets `savings_estimated: false`.
4. **Per-account entitlements:** Pass `free_tier_applicable: false` and `monthly_free_limit: null` for services/accounts outside free tier (`status: "NOT_APPLICABLE"`).
5. **Artifact integrity:** `load_detector` verifies SHA-256 against `models/artifacts/hybrid_detector_metadata.json` at container startup.
