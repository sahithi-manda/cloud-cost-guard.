# Cloud Cost Guard — AI/ML Intelligence Division

This directory contains the AI/ML intelligence engine for **Cloud Cost Guard**, developed on the `ml-development` branch of the shared repository.

## Ownership & Boundaries

- **AI/ML Division (`ml/`):** Synthetic AWS usage generation, EDA, preprocessing, feature engineering, cost/usage forecasting, free-tier exhaustion prediction, anomaly detection, risk scoring, recommendations, explainability, evaluation, persistence, and FastAPI ML routers.
- **Platform Division (teammate):** AWS IAM/Boto3 integration, Cost Explorer/CloudWatch/Free Tier collectors, ETL, PostgreSQL, SQLAlchemy/Alembic, main FastAPI backend, React frontend, notifications, Docker/Terraform, and CI/CD.

> **Disclaimer:** Synthetic datasets generated during development use illustrative pricing and free-tier assumptions only. They do not represent live AWS pricing or production account behavior.

## Local Setup (Windows PowerShell, Python 3.12)

Run all commands from the repository root (`cloud-cost-guard/`):

```powershell
py -3.12 -m venv ml\.venv
.\ml\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r ml\requirements.txt
```

## Verify Sprint 0

```powershell
python -m ml.config.settings
python -m pytest ml\tests\test_environment.py -v
```

## Git Workflow

- Develop only on `ml-development` (never commit directly to `main`).
- Keep changes scoped to `ml/` unless agreed with your teammate.
- Never commit `ml/.env`, `ml/.venv/`, credentials, large generated CSVs, or trained model binaries.