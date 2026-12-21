# Synthetic AWS Usage & Billing Data Generator (Sprint 1)

Generates reproducible, validated synthetic AWS datasets for developing and testing Cloud Cost Guard's AI/ML modules.

> **Disclaimer:** All pricing rates, usage baselines, and free-tier quotas are **illustrative synthetic assumptions** for development and testing only. They do not represent live AWS pricing or production account behavior.

## Generated Files (`ml/data/synthetic/`, git-ignored)

1. `usage_billing_daily.csv` — Daily usage and cost records per `(account_id, service, resource_id)`.
2. `free_tier_entitlements.csv` — Account- and billing-period-specific free-tier quotas (`NaN` when not applicable).
3. `dataset_metadata.json` — Random seed, disclaimer, pricing assumptions, column separation, and validation summary.

## Simulated Accounts & Services

- **Accounts:** `acct-startup-free` (eligible for 12-month & always-free), `acct-growing-mixed` (non-free-tier EC2, rising workloads), `acct-mature-paid` (past 12-month free tier).
- **Services:** `EC2` (`instance-hours`, `additive`), `S3` (`GB`, `gauge`), `Lambda` (`requests`, `additive`), `DataTransfer` (`GB`, `additive`).
- **Labeled Anomaly Scenarios (offline evaluation only — NEVER model inputs):** `multi_vm_leak`, `runaway_lambda`, `egress_spike`, `idle_ec2`, `s3_growth_drift`, `unexpected_cost_surge`.
- **Data Quality Simulation:** Delayed Cost Explorer billing (`cost_usd = NaN`, `is_billing_delayed = True`, NOT labeled as anomalies).

## Run

```powershell
python -m ml.data_generation.dataset_generator --start-date 2026-01-01 --days 180 --seed 42
python -m pytest ml\tests\test_environment.py ml\tests\test_data_generation.py -o cache_dir=ml/.pytest_cache -v
```