# Cloud Cost Guard — Data Dictionary & Synthetic Generation Guide

## 1. Synthetic Generation Design (`src/cloud_cost_guard/data/generator.py`)
Because early-stage AWS learner accounts lack months of labeled billing history, we simulate deterministic, schema-validated hourly AWS telemetry (`seed=42`) combining:
1. **Diurnal seasonality:** Sinusoidal daytime load peaking at ~14:00 UTC (`sin(2π * (hour - 8) / 24)`).
2. **Weekly seasonality:** Lower weekend utilization (`0.30` for dev EC2, `0.80` for prod EC2).
3. **Capacity elasticity:** Elastic services (`EC2`, `Lambda`, `EKS`) scale `usage_qty` with traffic; fixed-capacity services (`RDS`, `S3` storage) hold baseline capacity while CPU/egress follow traffic.
4. **AWS billing physics:** `cost_usd = usage_qty * unit_price_usd + network_out_gb * 0.09`, using AWS Cost & Usage Report (CUR) amortized `GB-month` (`stored_gb / 730`) for S3.
5. **Labeled anomaly scenarios:** `crypto_mining_spike`, `idle_resource`, `storage_runaway`, and `autoscaling_burst`.

## 2. Raw Usage Dataset (`UsageRecord` / `aws_usage_30d.csv`)

| Column | Type | Constraints / Values | Description |
| :--- | :--- | :--- | :--- |
| `timestamp` | `datetime (UTC)` | Timezone-aware ISO-8601 | Hourly telemetry timestamp |
| `account_id` | `str` | 12 digits (`^\d{12}$`) | Zero-padded AWS account ID |
| `service` | `str (Enum)` | `EC2`, `S3`, `RDS`, `Lambda`, `EKS` | AWS service name |
| `region` | `str (Enum)` | `us-east-1`, `us-west-2`, `eu-west-1`, `ap-south-1` | AWS deployment region |
| `environment` | `str (Enum)` | `prod`, `staging`, `dev` | Workload environment tag |
| `resource_id` | `str` | 1–64 chars | Unique AWS resource identifier |
| `usage_qty` | `float` | `>= 0.0` | Consumed service units during interval |
| `usage_unit` | `str` | Service-validated (`vCPU-hours`, `instance-hours`, `GB-month`, `GB`, `DB-hours`, `1M-requests`, `requests`, `node-hours`) | Billing measurement unit |
| `cpu_utilization_pct` | `float \| null` | `0.0..100.0` (required for `EC2`/`RDS`/`EKS`; `null` for `S3`/`Lambda`) | Average CPU % |
| `network_out_gb` | `float` | `>= 0.0` | Outbound network transfer in GB |
| `cost_usd` | `float` | `>= 0.0` | Interval cost in USD |
| `is_anomaly` | `bool` | `True` iff `anomaly_type != "none"` | Ground-truth anomaly flag |
| `anomaly_type` | `str (Enum)` | `none`, `crypto_mining_spike`, `idle_resource`, `storage_runaway`, `autoscaling_burst` | Ground-truth incident class |

## 3. Engineered Features (`src/cloud_cost_guard/features/engineer.py`)

### Hourly Features (`features_hourly.csv` — `ANOMALY_FEATURE_COLUMNS`)
* `has_cpu_metric`: Binary structural-missingness indicator (`1` for compute, `0` for `S3`/`Lambda`).
* `is_billing_delayed`: Flags delayed billing rows imputed per resource.
* `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`: Cyclical and calendar encodings.
* `cost_lag_1h`, `cost_lag_24h`: Strictly past hourly spend lags per `resource_id`.
* `cost_roll_mean_24h`, `cost_roll_std_24h`: Causal 24h rolling baseline computed via `.shift(1)` to avoid target leakage.
* `cost_zscore_24h`, `usage_ratio_24h`, `network_ratio_24h`: Standardized deviation vs each resource's own past 24h baseline.
* `cost_per_cpu`: `cost_usd / max(cpu_utilization_pct, 1.0)` for compute rows—highlights flat-cost idle instances.

### Daily Service Features (`build_daily_service_features`)
* `daily_usage`, `cumulative_usage`, `usage_growth_rate`, `usage_roll_mean_7d`, `usage_roll_std_7d`, `monthly_limit`, `remaining_quota`, `utilization_pct`, `day_of_week`.
