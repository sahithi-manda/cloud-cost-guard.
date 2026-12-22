# Cloud Cost Guard — AI/ML Intelligence Division

Complete modular AI/ML system for AWS cost forecasting, usage forecasting, free-tier exhaustion prediction, anomaly detection, risk scoring, read-only optimization recommendations, explainability, drift monitoring, and FastAPI integration.

> **Disclaimer:** Development and benchmark metrics use **synthetic data** with illustrative pricing and free-tier assumptions. Real-world accuracy must be validated on live AWS Cost Explorer / CloudWatch / Free Tier data once integrated with the platform backend.

## End-to-End Execution Pipeline (Windows PowerShell)

```powershell
.\ml\.venv\Scripts\Activate.ps1

# 1. Generate & validate synthetic AWS datasets
python -m ml.data_generation.dataset_generator --start-date 2026-01-01 --days 180 --seed 42

# 2. Automated unit-safe EDA (6 figures + JSON summary)
python -m ml.notebooks.run_eda

# 3. Preprocess & engineer leak-free features
python -m ml.preprocessing.preprocessing_pipeline
python -m ml.feature_engineering.feature_pipeline

# 4. Run full benchmark, XAI & persist versioned artifact bundle
python -m ml.pipelines.training_pipeline --version v1

# 5. Run drift monitoring check
python -m ml.monitoring.model_monitor

# 6. Run full automated test suite
python -m pytest ml\tests -o cache_dir=ml/.pytest_cache -v

# 7. Optional local Swagger UI preview (http://127.0.0.1:8001/docs)
uvicorn ml.api.router:local_app --host 127.0.0.1 --port 8001
```

## Real Synthetic Benchmark Results (Recorded from Actual Runs)

- **Cost Forecasting (30-day chronological holdout, 7 models):**
  - `acct-growing-mixed`: `holt_winters_add_7d` — MAE `$0.6474/day`, RMSE `$1.0382/day`
  - `acct-mature-paid`: `holt_winters_add_7d` — MAE `$0.6229/day`, RMSE `$1.0055/day`
  - `acct-startup-free`: `ridge_lag_regression` — MAE `$0.0693/day`, RMSE `$0.1245/day`
- **Anomaly Detection (58/2160 anomalies = `2.69%`):**
  - `usage_zscore_3`: Precision `0.806`, Recall `0.500`, F1 `0.617` (`FP=7`)
  - `idle_ec2_cpu_rule`: Precision `1.000`, Recall `0.241`, F1 `0.389` (`FP=0`)
  - `isolation_forest_per_resource`: Precision `0.208`, Recall `0.345`, F1 `0.260` (`FP=76`)

## Teammate Integration

See [`INTEGRATION_CONTRACT.md`](INTEGRATION_CONTRACT.md) for the exact FastAPI mount line and JSON schemas.
