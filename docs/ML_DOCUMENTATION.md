# Cloud Cost Guard — AI/ML Architecture & Deliverable Map

## Syllabus Deliverable Mapping (`src/cloud_cost_guard/`)

| Spec Deliverable | Implemented Module | Key Responsibility |
| :--- | :--- | :--- |
| `generate_usage.py` | `src/cloud_cost_guard/data/generator.py` & `config.py` | Reproducible synthetic AWS scenarios & anomaly injection |
| `data_preprocessing.py` | `src/cloud_cost_guard/data/preprocess.py` | Type normalization, delayed billing, structural/sporadic nulls, chronological splits |
| `data_validation.py` | `src/cloud_cost_guard/data/schema.py` & `validator.py` | Pydantic domain contracts, unit checks, integrity gates |
| `feature_engineering.py` | `src/cloud_cost_guard/features/engineer.py` | Cyclical time, causal rolling stats, `cost_per_cpu`, quota tracking features |
| `forecasting.py` | `src/cloud_cost_guard/models/forecaster.py` & `free_tier.py` | Seasonal Naive, Moving Average, Ridge, Holt-Winters, ARIMA + Free-Tier exhaustion |
| `model_evaluation.py` | `src/cloud_cost_guard/evaluation/metrics.py` | MAE, RMSE, MAPE, interval coverage, PR-AUC, ROC-AUC, Walk-Forward CV, threshold sweep |
| `forecast_visualization.py` | `src/cloud_cost_guard/evaluation/forecast_visualization.py` | Standalone SVG/HTML forecast & Free-Tier quota report |
| `anomaly_detection.py` | `src/cloud_cost_guard/models/anomaly_detector.py` | Z-Score, Rolling Median/MAD, Isolation Forest, Hybrid Cost Guard + `joblib` persistence |
| `recommendation_engine.py` | `src/cloud_cost_guard/recommendations/advisor.py` & `risk_scorer.py` | Dollar-ranked FinOps playbooks, `0–100` risk scoring, delayed-cost safety |
| `drift_monitoring.py` | `src/cloud_cost_guard/monitoring/drift.py` | KS-test distribution drift monitor |
| `ml_service.py` / `ml_schemas.py` | `src/cloud_cost_guard/api/main.py` | FastAPI `/ml/*` endpoints + CORS |

## FastAPI ML Endpoints (`/ml/*`)
* `GET /ml/health` — Model readiness & loaded history length
* `POST /ml/forecast` — Daily spend forecast (`arima`, `holt_winters`, `ridge`) with 95% bounds on ARIMA
* `POST /ml/usage-forecast` — Service-level 7-day / 30-day usage forecasts, exhaustion date, confidence tier (`low`/`medium`/`high`), and data period
* `POST /ml/free-tier` — Free-Tier utilization & exhaustion tracking (`additive` and `gauge` modes)
* `POST /ml/anomalies` — Row-level anomaly flags, scores, and plain-English `reason` explanations
* `POST /ml/recommendations` — Grouped, dollar-prioritized FinOps recommendations
* `POST /ml/risk-score` — Interpretable `0–100` account and per-resource risk breakdown
* `POST /ml/drift` — Feature drift check vs baseline distribution
* `POST /ml/evaluate` — Live benchmark across all 5 forecasting models and 4 anomaly detectors
* `GET /demo/report` — One-click end-to-end demo report
