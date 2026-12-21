# Cloud Cost Guard (AI/ML Engine)

End-to-end AI/ML pipeline for synthetic AWS usage generation, daily cloud spend forecasting, hybrid anomaly detection, and explainable FinOps recommendations.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Pipeline Modules
```powershell
$env:PYTHONPATH = "src"
python -m cloud_cost_guard.data.validator
python -m cloud_cost_guard.data.preprocess
python -m cloud_cost_guard.features.engineer
python -m cloud_cost_guard.models.forecaster
python -m cloud_cost_guard.models.anomaly_detector
python -m cloud_cost_guard.evaluation.metrics
python -m cloud_cost_guard.recommendations.advisor
```

## Start FastAPI Server
```powershell
$env:PYTHONPATH = "src"
uvicorn cloud_cost_guard.api.main:app --reload
```
Open Swagger UI at `http://127.0.0.1:8000/docs` (`GET /health`, `POST /forecast`, `POST /detect`, `GET /demo/report`).

## Run Tests
```powershell
pytest -v
```
