# Cloud Cost Guard — AI/ML Engine

AI/ML intelligence engine for **Cloud Cost Guard**, a free-tier AWS tracker with spend forecasting, quota exhaustion alerts, anomaly detection, and explainable FinOps recommendations.

## Why Synthetic AWS Data?
Early-stage student and developer AWS accounts rarely have months of labeled billing history or production incidents. To train and evaluate models rigorously without cold-start bias, `src/cloud_cost_guard/data/generator.py` synthesizes realistic hourly telemetry (diurnal business cycles, weekend dips, organic growth, AWS CUR amortized S3 pricing, and `$0.09/GB` egress) with 4 labeled incident patterns:
* `crypto_mining_spike` (sustained ~96% CPU + compute scale-up)
* `idle_resource` (flat provisioned compute spend with `< 5%` CPU)
* `storage_runaway` (S3 volume growth + 6x–11x outbound egress spike)
* `autoscaling_burst` (short multi-fold serverless/container surge)

## Measured Holdout Results
### Daily Spend Forecasting (`24` train days → `6` holdout days)
* **Seasonal Naive (raw baseline):** `MAE = $23.24` | `RMSE = $40.76` | `MAPE = 30.94%`
* **Holt-Winters (raw):** `MAE = $18.33` | `RMSE = $21.51` | `MAPE = 24.44%`
* **Ridge Recursive (MAD-despiked):** `MAE = $1.52` | `RMSE = $2.12` | `MAPE = 2.29%`
* **Holt-Winters (MAD-despiked):** `MAE = $1.39` | `RMSE = $2.26` | `MAPE = 2.16%`
* **Seasonal ARIMA (MAD-despiked):** `MAE = $1.36` | `RMSE = $2.26` | `MAPE = 2.12%` (with 95% confidence intervals)

### Anomaly Detection (`50/50` chronological split, `44` holdout anomalies)
* **Rolling Z-Score (`z >= 3.0`):** `Precision = 0.20` | `Recall = 0.09` | `F1 = 0.13`
* **Isolation Forest (`contamination=0.03`):** `Precision = 0.49` | `Recall = 1.00` | `F1 = 0.66` | `PR-AUC = 0.8885`
* **Hybrid Cost Guard (Isolation Forest + 6h sustained-idle rule + recovery filter):** `Precision = 0.76` | `Recall = 1.00` | `F1 = 0.86` | `PR-AUC = 0.9615` | `ROC-AUC = 0.999`

## Teammate Integration Contract (FastAPI `/ml/*`)
Start the ML service locally:
```powershell
$env:PYTHONPATH = "src"
uvicorn cloud_cost_guard.api.main:app --reload
```
Interactive OpenAPI docs: `http://127.0.0.1:8000/docs` (CORS enabled for `localhost:3000` & `localhost:5173`).

* **`GET /ml/health`**: Returns service status, loaded model readiness, `model_version`, and baseline history length (backed by SHA-256 artifact integrity verification on persisted `.joblib` weights).
* **`POST /ml/forecast`**: Predicts daily spend (`model`: `"arima"` | `"holt_winters"` | `"ridge"`, `horizon`: `1..30`, optional `daily_history`) with `lower_bound` / `upper_bound` on ARIMA.
* **`POST /ml/anomalies`**: Accepts raw AWS `records` (`timestamp`, 12-digit `account_id`, `service`, `region`, `environment`, `resource_id`, `usage_qty`, `usage_unit`, `cpu_utilization_pct` required for `EC2`/`RDS`/`EKS`, `network_out_gb`, optional `cost_usd` + `is_billing_delayed` for delayed billing) and runs cleaning, feature engineering, and hybrid detection.
* **`POST /ml/recommendations`**: Returns prioritized `RecommendationReport` with observed waste, estimated monthly savings, root-cause drivers, and FinOps remediation actions.
* **`POST /ml/free-tier`** (alias **`POST /ml/free-tier-prediction`**): Computes Free-Tier utilization % and exhaustion dates with 95% confidence bounds (`AT_RISK`, `EXCEEDED`, `ON_TRACK`, `NOT_APPLICABLE`) across `EC2`, `S3`, `RDS`, `Lambda`, and `DataTransfer`/`DATA_TRANSFER`, supporting `additive`/`gauge` metrics and optional per-account `entitlements` overrides.
* **`POST /ml/risk-score`**: Computes an interpretable `0–100` account & per-resource risk score across Free-Tier pressure, anomaly severity, and spend velocity.
* **`POST /ml/drift`**: Runs two-sample Kolmogorov–Smirnov distribution checks (`scipy.stats.ks_2samp`) comparing incoming telemetry against reference baseline features.
* **`POST /ml/usage-forecast`**: Predicts per-service 7-day and 30-day usage, exhaustion date, `confidence` (`low`/`medium`/`high`), and `data_period`.
* **`POST /ml/evaluate`**: Runs holdout benchmarks across all 5 forecasting models (including prediction interval coverage) and 4 anomaly detectors (`Z-Score`, `Rolling Median/MAD`, `Isolation Forest`, `Hybrid Cost Guard`).
* **`GET /demo/report`**: One-click end-to-end simulation + forecast + recommendations demo payload.

## Documentation & Visual Report
* [Data Dictionary & Synthetic Generation Guide](docs/DATA_DICTIONARY.md)
* [ML Architecture & Deliverable Mapping](docs/ML_DOCUMENTATION.md)
* Visual HTML/SVG forecast report:
```powershell
$env:PYTHONPATH = "src"
python -m cloud_cost_guard.evaluation.forecast_visualization
```

## Setup & Tests
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
```
