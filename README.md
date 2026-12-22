# Cloud Cost Guard

**Cloud Cost Guard** is an end-to-end AWS monitoring, Free Tier exhaustion forecasting, anomaly detection, explainable FinOps recommendation, and Windows desktop application designed for students, early-career engineers, and startups.

Traditional billing alerts (such as AWS Budgets) only fire *after* a spending threshold is already crossed. Cloud Cost Guard connects via a **read-only IAM role**, tracks daily service usage against Free Tier quotas, forecasts *when* limits will be exhausted with 95% confidence ranges, detects abnormal spend or idle resources, explains *why* they happened, and surfaces actionable remediation steps.

---

## Key Capabilities

### 1. AI/ML Intelligence Microservice (`src/cloud_cost_guard/` — Port `8001`)
* **Daily Spend Forecasting:** Compares 5 models (`SeasonalNaiveForecaster`, `MovingAverageForecaster`, `RidgeRecursiveForecaster`, `HoltWintersForecaster`, and `ARIMAForecaster` with 95% confidence bounds) using causal weekday/weekend MAD outlier despiking.
* **Forecast Explainability (XAI):** Computes exact standardized `Ridge` lag and calendar feature drivers (`top_feature_drivers`) alongside plain-English spend comparisons (`explanation`).
* **Free Tier Exhaustion Tracking:** Supports both **`additive`** metrics (`EC2`, `Lambda`, `DataTransfer`, Cost Explorer prorated `S3 GB-month`) and **`gauge`** snapshot metrics (`CloudWatch S3 GB`), returning 7-day / 30-day projected usage, exhaustion date + earliest/latest bounds, `confidence` (`low`/`medium`/`high`), and per-account `ServiceEntitlement` overrides (including `NOT_APPLICABLE` when no free tier applies).
* **Hybrid Anomaly Detection:** Combines an `IsolationForestDetector` with FinOps domain filters (sustained low-CPU idle detection adaptable to both hourly and daily grain, plus post-spike recovery filtering), alongside `ZScoreAnomalyDetector` and `RollingMedianMADDetector`.
* **Delayed Billing & Cost Safety:** Explicitly handles AWS delayed billing (`cost_usd: null` + `is_billing_delayed: true`), rejecting non-null delayed costs and omitting savings claims (`savings_estimated: false`) when billing data is incomplete.
* **Risk Scoring, Recommendations & Drift:**
  * Interpretable `0–100` account and resource risk score across Free Tier pressure, anomaly severity, and spend velocity (`risk_scorer.py`).
  * Prioritized **read-only** FinOps playbooks (`automated_action_allowed: false`) scaled accurately to daily or hourly spend (`advisor.py`).
  * Feature drift monitor combining two-sample Kolmogorov–Smirnov tests, Population Stability Index (`PSI`), and MAE degradation retrain triggers (`drift.py`).
  * **SHA-256 Artifact Integrity Verification:** Verifies `hybrid_detector.joblib` against `hybrid_detector_metadata.json` on load before unpickling.

### 2. Cloud, Data Pipeline & Relational Persistence
* **AWS Read-Only Integration (`cloud/`):** Least-privilege IAM policy (`cloud/iam_configuration/readonly_policy.json`), STS `AssumeRole` with `ExternalId` & exponential backoff, paginated Cost Explorer parser, CloudWatch `CPUUtilization` / `NetworkOut` / `BucketSizeBytes` collector, Free Tier usage parser, and resource inventory discovery.
* **Automated ETL Pipeline (`data_pipeline/`):** Collects live AWS telemetry or deterministic sandbox telemetry, deduplicates snapshots, enforces delayed-billing and CPU invariants, persists records to DB, calls the ML service on `:8001`, generates alerts, and records dispatches.
* **Relational Database (`database/`):** Portable SQLite/PostgreSQL DDL (`database/migrations/001_initial_schema.sql`) covering 10 tables (`users`, `cloud_accounts`, `services`, `resources`, `usage_snapshots`, `cost_snapshots`, `free_tier_limits`, `alerts`, `recommendations`, `notification_settings`) via parameterized SQL (`CostGuardRepository`).
* **Alert Notifications (`notifications/`):** Severity-filtered alert dispatcher supporting Email, Slack Incoming Webhooks, and Telegram (`dry_run=True` default for safe local operation).

### 3. Main Backend (`backend/` — Port `8000`), React Dashboard (`frontend/` — Port `5173`) & Electron Desktop App (`desktop/`)
* **FastAPI Main Backend:** PBKDF2-HMAC-SHA256 password hashing + signed HS256 JWT auth (`/auth/*`), AWS account onboarding (`/accounts/*`), telemetry & report endpoints (`/usage`, `/costs`, `/resources`, `/alerts`, `/recommendations`, `/dashboard`, `/pipeline/sync`, `/notifications/settings`), `/health`, and Prometheus `/metrics`.
* **React Dashboard (`frontend/`):** Vite + React UI displaying spend KPIs, interactive SVG actual + ARIMA confidence-band forecast chart, Free Tier progress bars, alert feed, FinOps recommendation cards, AWS account connection, and notification settings.
* **Standalone Electron Desktop App (`desktop/`):** Native Windows application (`Cloud Cost Guard 1.0.0.exe`) that automatically finds available ports, boots both Python services (`:8001` and `:8000`), persists SQLite state in AppData (`userData`), loads the React UI seamlessly, and cleanly terminates child processes on exit.

---

## System Architecture

```text
  [AWS Account (Read-Only IAM Role + ExternalId)]
     │ Cost Explorer │ CloudWatch │ Free Tier API
     ▼
  cloud/ + data_pipeline/  ──(Normalize, Deduplicate, Validate)──▶  database/ (SQLite / PostgreSQL)
                                                                            │
                                                                            ▼
  frontend/ (:5173)  ◀──REST + JWT──  backend/ (:8000)  ──MLServiceClient (HTTP)──▶  src/cloud_cost_guard/ (:8001)
        ▲                                     │                                          ├─ Forecasting + Ridge XAI
        │                                     ▼                                          ├─ Free Tier Exhaustion
        └─────── desktop/ (Electron Shell + Packager)                                    ├─ Hybrid Anomaly Detection
                 auto-manages backend (:8000) + ml-engine (:8001)                        ├─ Risk Score & Recommendations
                 + triggers notifications/ (Email / Slack / Telegram)                    └─ PSI/KS Drift + SHA-256 Check
```

---

## Measured ML Holdout Benchmarks

Synthetic 30-day multi-service AWS dataset (`seed=42`, evaluated via `POST /ml/evaluate`):

### Daily Spend Forecasting (`24` train days -> `6` holdout days)
| Model | MAE | RMSE | MAPE | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Seasonal Naive (raw) | `$23.24` | `$40.76` | `30.94%` | 7-day lag baseline without despiking |
| Moving Average (7d, despiked) | `$7.42` | `$7.48` | `10.34%` | Trailing 7-day smoothed baseline |
| Ridge Recursive (MAD-despiked) | `$1.52` | `$2.12` | `2.29%` | Standardized lag & calendar features |
| Holt-Winters (MAD-despiked) | `$1.39` | `$2.26` | `2.16%` | Additive trend + weekly seasonality |
| **Seasonal ARIMA (MAD-despiked)** | **`$1.36`** | **`$2.26`** | **`2.12%`** | **Selected model; 83.33% 95%-CI coverage** |

### Anomaly Detection (`50/50` chronological split, `44` holdout anomalies)
| Detector | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Z-Score (`z >= 3.0`) | `0.2000` | `0.0909` | `0.1250` | `0.1532` | `0.6725` |
| Rolling Median/MAD | `0.4348` | `0.4545` | `0.4444` | `0.4313` | `0.7563` |
| Isolation Forest | `0.4889` | `1.0000` | `0.6567` | `0.8885` | `0.9974` |
| **Hybrid Cost Guard** | **`0.7586`** | **`1.0000`** | **`0.8627`** | **`0.9615`** | **`0.9990`** |

*(Why synthetic data? Early-stage learner AWS accounts rarely have months of labeled billing history or production attacks. Every benchmark figure reflects reproducible holdout tests on synthetic telemetry.)*

---

## Repository Structure

```text
cloud-cost-guard/
├── src/cloud_cost_guard/       # AI/ML division + FastAPI /ml/* microservice + MLServiceClient
│   ├── api/                    # FastAPI app factory and unified daily/hourly /ml/* routes
│   ├── data/                   # Pydantic schemas, synthetic AWS generator, preprocessing, validator
│   ├── evaluation/             # Metrics (MAE/RMSE/MAPE/PR-AUC/ROC-AUC/coverage), walk-forward CV, SVG/HTML charts
│   ├── features/               # Causal rolling baselines, cyclical time encodings, cost_per_cpu, quota features
│   ├── integrations/           # Typed httpx MLServiceClient for backend <-> ML (:8001) calls
│   ├── models/                 # Forecasters, Hybrid anomaly detector + SHA-256 metadata, Free Tier, Risk Scorer
│   ├── monitoring/             # KS-test + PSI distribution drift & MAE retraining evaluation
│   └── recommendations/        # Explainable, read-only FinOps recommendation playbooks
├── cloud/                      # Read-only IAM policy, STS AssumeRole, Cost Explorer, CloudWatch & Free Tier collectors
├── data_pipeline/              # Daily telemetry collector, ETL deduplication, validator, ingestion & scheduler
├── database/                   # Portable SQL schema migrations, SQLite/Postgres connection, CostGuardRepository
├── notifications/              # Severity-filtered Email, Slack webhook, and Telegram alert dispatcher
├── backend/                    # FastAPI main backend (:8000), PBKDF2 + JWT auth, routers, Prometheus /metrics
├── frontend/                   # React 18 + Vite monitoring dashboard (:5173)
├── desktop/                    # Electron desktop app wrapper, Node runtime tests, Windows .exe packager
├── devops/                     # Prometheus scrape config & Terraform IAM/EventBridge IaC
├── docs/                       # Data dictionary, ML architecture map, and port 8001 integration contract
├── models/artifacts/           # Persisted HybridCostGuardDetector (.joblib) + SHA-256 metadata JSON
├── tests/                      # 110 automated Python unit & end-to-end integration tests
├── .github/workflows/ci.yml    # GitHub Actions CI running pytest and Vite production build
├── Dockerfile                  # Container image for ML engine (:8001)
├── Dockerfile.backend          # Container image for main backend (:8000)
└── docker-compose.yml          # Multi-service stack (postgres, ml-engine, backend, frontend, prometheus)
```

---

## Quick Start

### Prerequisites
* **Python 3.11+** (tested on **3.13.15**) with `.venv` created and `requirements.txt` installed
* **Node.js 20+** and **npm** (tested on **Node 24.14.0** / **npm 11.9.0**) for the React dashboard & Electron desktop app
* *(Optional for containers/AWS live sync)* Docker Desktop, Terraform, and `requirements-platform.txt` (`boto3`, `psycopg`)

First-time environment setup inside `cloud-cost-guard`:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend; npm install; npm run build; cd ..
```

---

### Option A — Launch as a Standalone Desktop App (Recommended on Windows)
Double-click the packaged portable executable at `desktop/dist/Cloud Cost Guard 1.0.0.exe`, **or** run Electron directly from source (it auto-starts both Python services on free local ports and opens the dashboard window):

```powershell
cd desktop
npm install
npm start
```

To rebuild the portable Windows `.exe`:
```powershell
cd desktop
npm run pack:win
```
*(Note: The desktop app automatically discovers `.venv\Scripts\python.exe` on your machine, or uses `CLOUD_COST_GUARD_PYTHON` if configured.)*

---

### Option B — Local Web Development (3 Terminals)

1. **Terminal 1 — ML Engine (`http://127.0.0.1:8001/docs`):**
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn cloud_cost_guard.api.main:app --host 0.0.0.0 --port 8001 --reload
```

2. **Terminal 2 — Main Backend (`http://127.0.0.1:8000/docs`):**
```powershell
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

3. **Terminal 3 — React Dashboard (`http://localhost:5173`):**
```powershell
cd frontend
npm run dev
```

---

### Option C — Docker Compose Stack
Start PostgreSQL, ML Engine (`8001`), Backend (`8000`), Frontend (`5173`), and Prometheus (`9090`):
```powershell
docker compose up -d --build
```

---

## API Overview

### Main Platform Backend (`:8000`)
* `POST /auth/register`, `POST /auth/login` — User onboarding & signed JWT access tokens
* `POST /accounts/connect`, `GET /accounts` — Connect AWS read-only IAM Role ARNs
* `POST /pipeline/sync` — Run collect -> ETL -> DB persistence -> ML `/ml/*` scoring -> alert dispatch
* `GET /dashboard` — Unified dashboard summary (spend trend, ARIMA forecast, Free Tier trackers, alerts, recommendations, risk score)
* `GET /usage`, `GET /costs`, `GET /resources`, `GET /alerts`, `GET /recommendations` — Detailed filtered tables
* `GET /notifications/settings`, `PUT /notifications/settings` — Email/Slack/Telegram threshold config
* `GET /health`, `GET /metrics` — Backend + ML connectivity check & Prometheus exposition metrics

### ML Microservice (`:8001` — see [docs/INTEGRATION_CONTRACT.md](docs/INTEGRATION_CONTRACT.md))
* `GET /ml/health` — Detector readiness, SHA-256-verified `model_version`, baseline history days
* `POST /ml/forecast` — Daily spend forecasts (`arima`, `holt_winters`, `ridge`), 95% bounds & standardized Ridge XAI drivers
* `POST /ml/free-tier` / `POST /ml/free-tier-prediction` & `POST /ml/usage-forecast` — Service usage forecasts & exhaustion dates with optional `entitlements`
* `POST /ml/anomalies`, `POST /ml/risk-score`, `POST /ml/recommendations` — Anomaly detection (`reason`), 0–100 risk score, read-only savings playbooks
* `POST /ml/drift` & `POST /ml/evaluate` — KS + PSI feature drift monitoring & multi-model holdout benchmark

---

## Running Tests & Builds

```powershell
# Full Python test suite (ML + Cloud + ETL + Database + Notifications + Backend + Integration Client)
.\.venv\Scripts\python.exe -m pytest -v

# Desktop runtime unit tests (Node built-in runner)
cd desktop; npm test

# Frontend production bundle check
cd frontend; npm run build
```

Current verified status:
* Python suite: **`110 passed`**
* Electron desktop runtime tests: **`3 passed`**
* Vite production build: **`33 modules transformed` cleanly**

---

## Security & Design Safeguards
* **Strictly Read-Only AWS Access:** [readonly_policy.json](cloud/iam_configuration/readonly_policy.json) contains zero resource modification/deletion permissions, and Terraform requires `sts:ExternalId`.
* **Advisory-Only FinOps:** Recommendations include `automated_action_allowed: false`; no automated instance termination occurs.
* **Artifact & Auth Hygiene:** Model loading validates SHA-256 digests prior to `joblib.load`; passwords use salted `PBKDF2-HMAC-SHA256`; tokens use signed HS256 JWT; all SQL queries use bound parameters.

---

## Additional Documentation
* [Data Dictionary & Synthetic Generation Guide](docs/DATA_DICTIONARY.md)
* [ML Architecture & Deliverable Map](docs/ML_DOCUMENTATION.md)
* [ML Engine Integration Contract (Port 8001)](docs/INTEGRATION_CONTRACT.md)
* [Read-Only AWS IAM Policy](cloud/iam_configuration/readonly_policy.json)

---

## Team & Contributors
* **Sahithi Manda** — **AI/ML Lead** (Synthetic AWS Data Generation, Preprocessing, Feature Engineering, Forecasting, Anomaly Detection, Risk Scoring, Drift Monitoring, Explainable Recommendations & FastAPI ML Engine)
* **Sravya** — **Cloud & Platform Collaborator** (Integration Contract Design, Per-Account Entitlements & SHA-256 Model Versioning Collaboration, and Cloud/Platform Architecture)
