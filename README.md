# Cloud Cost Guard

**Cloud Cost Guard** is an end-to-end cloud monitoring, Free Tier exhaustion forecasting, anomaly detection, and explainable FinOps recommendation platform for AWS learners, developers, and startups.

## Platform Architecture

```text
cloud/ (IAM Read-Only Role, Cost Explorer, CloudWatch, Free Tier API, Inventory)
   │
   ▼
data_pipeline/ (Daily Collector -> ETL Normalization & Delayed-Billing Safety -> Sync)
   │
   ▼
database/ (Portable SQLite/PostgreSQL Schema, 10 Tables, Parameterized Repository)
   │
   ▼
backend/ (:8000) ──HTTP──▶ src/cloud_cost_guard/ ML Engine (:8001)
   │                           ├── Daily Spend Forecasts (ARIMA, Holt-Winters, Ridge + XAI)
   │                           ├── Free-Tier Exhaustion + 95% Bounds (additive & gauge)
   │                           ├── Hybrid Anomaly Detector (Isolation Forest + Sustained Idle)
   │                           ├── 0-100 Risk Scoring, Read-Only Recommendations, PSI/KS Drift
   ▼                           └── SHA-256 Model Integrity Verification
frontend/ (React + Vite Dashboard :5173) + notifications/ (Email, Slack, Telegram)
```

## Directory Layout

* `src/cloud_cost_guard/` — AI/ML division (synthetic AWS generator, preprocessing, features, forecasters, anomaly detectors, evaluation, visualization, risk scorer, PSI/KS drift, FastAPI `/ml/*` microservice on `:8001`, typed `MLServiceClient`).
* `cloud/` — Least-privilege IAM read-only policy (`cloud/iam_configuration/readonly_policy.json`), STS `AssumeRole` wrapper, Cost Explorer, CloudWatch, Free Tier API, and inventory collectors.
* `data_pipeline/` — Collector orchestrator, ETL deduplication, batch validation, ingestion service, and scheduled sync.
* `database/` — Portable schema DDL (`database/migrations/001_initial_schema.sql`), connection helper, and `CostGuardRepository`.
* `backend/` — FastAPI backend (`:8000`) with PBKDF2 + HS256 JWT auth (`/auth/*`), account connection (`/accounts/*`), monitoring endpoints (`/usage`, `/costs`, `/resources`, `/alerts`, `/recommendations`, `/dashboard`, `/pipeline/sync`, `/notifications/settings`), `/health`, and Prometheus `/metrics`.
* `notifications/` — Severity-filtered alert dispatcher for Email, Slack webhooks, and Telegram.
* `frontend/` — React + Vite dashboard (`:5173`) showing spend KPIs, ARIMA forecast chart, Free Tier progress trackers, alert feed, and recommendation actions.
* `devops/` — `Prometheus` scrape config (`devops/monitoring/prometheus.yml`), `Terraform` IAM + EventBridge infra (`devops/terraform/`), Dockerfiles, `docker-compose.yml`, and GitHub Actions CI (`.github/workflows/ci.yml`).

## Measured ML Holdout Results
* **Daily Spend Forecasting (`24` train days -> `6` holdout days):**
  * Seasonal Naive (raw): `MAE = $23.24` | `RMSE = $40.76` | `MAPE = 30.94%`
  * Holt-Winters (MAD-despiked): `MAE = $1.39` | `RMSE = $2.26` | `MAPE = 2.16%`
  * Ridge Recursive (MAD-despiked): `MAE = $1.52` | `RMSE = $2.12` | `MAPE = 2.29%`
  * Seasonal ARIMA (MAD-despiked): `MAE = $1.36` | `RMSE = $2.26` | `MAPE = 2.12%` (with 95% confidence bounds)
* **Anomaly Detection (`50/50` split, `44` holdout anomalies):**
  * Rolling Z-Score (`z >= 3.0`): `Precision = 0.20` | `Recall = 0.09` | `F1 = 0.13`
  * Isolation Forest (`contamination=0.03`): `Precision = 0.49` | `Recall = 1.00` | `F1 = 0.66` | `PR-AUC = 0.8885`
  * Hybrid Cost Guard: `Precision = 0.76` | `Recall = 1.00` | `F1 = 0.86` | `PR-AUC = 0.9615` | `ROC-AUC = 0.999`

## Local Development Runbook

1. **Start ML Engine (`port 8001`):**
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn cloud_cost_guard.api.main:app --host 0.0.0.0 --port 8001 --reload
```

2. **Start Main Backend (`port 8000`):**
```powershell
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

3. **Start React Dashboard (`port 5173`):**
```powershell
cd frontend
npm install
npm run dev
```

4. **Launch Standalone Electron Desktop App (Auto-Starts ML + Backend + Dashboard):**
```powershell
cd desktop
npm install
npm start
```

5. **Package Portable Windows Desktop `.exe`:**
```powershell
cd desktop
npm run pack:win
```

6. **Run All Automated Tests:**
```powershell
.\.venv\Scripts\python.exe -m pytest -v
cd desktop; npm test
```

## Documentation
* [Data Dictionary & Synthetic Generation Guide](docs/DATA_DICTIONARY.md)
* [ML Architecture & Deliverable Mapping](docs/ML_DOCUMENTATION.md)
* [ML Engine Integration Contract (Port 8001)](docs/INTEGRATION_CONTRACT.md)
