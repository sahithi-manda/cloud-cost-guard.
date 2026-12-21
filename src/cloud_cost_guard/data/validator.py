from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cloud_cost_guard.data.generator import generate_usage_dataset
from cloud_cost_guard.data.schema import AnomalyType, COMPUTE_SERVICES, UsageRecord

REQUIRED_COLUMNS = frozenset(UsageRecord.model_fields.keys())


@dataclass(frozen=True)
class DatasetSummary:
    """Diagnostic summary returned after passing dataset validation checks."""

    row_count: int
    resource_count: int
    start_timestamp: str
    end_timestamp: str
    anomaly_count: int
    anomaly_rate_pct: float
    total_cost_usd: float
    cost_by_service: dict[str, float]
    anomaly_counts_by_type: dict[str, int]


def validate_dataset(df: pd.DataFrame) -> DatasetSummary:
    """Run dataset-wide integrity, schema, and label consistency checks."""
    if df.empty:
        raise ValueError("Dataset cannot be empty")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if not isinstance(df["timestamp"].dtype, pd.DatetimeTZDtype):
        raise ValueError("timestamp column must be timezone-aware datetime")

    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("Dataset must be sorted chronologically by timestamp")

    if df.duplicated(subset=["timestamp", "resource_id"]).any():
        raise ValueError("Duplicate (timestamp, resource_id) rows detected")

    for col in ("usage_qty", "network_out_gb", "cost_usd"):
        if (df[col] < 0).any():
            raise ValueError(f"Negative values detected in {col}")

    compute_names = {s.value for s in COMPUTE_SERVICES}
    compute_mask = df["service"].isin(compute_names)
    if df.loc[compute_mask, "cpu_utilization_pct"].isna().any():
        raise ValueError("Missing cpu_utilization_pct for compute service rows")

    cpu_valid = df["cpu_utilization_pct"].dropna()
    if ((cpu_valid < 0.0) | (cpu_valid > 100.0)).any():
        raise ValueError("cpu_utilization_pct must be between 0 and 100")

    is_anom = df["is_anomaly"].astype(bool)
    anom_type = df["anomaly_type"].astype(str)
    bad_labels = (is_anom & (anom_type == AnomalyType.NONE.value)) | (
        ~is_anom & (anom_type != AnomalyType.NONE.value)
    )
    if bad_labels.any():
        raise ValueError("Inconsistent anomaly labels between is_anomaly and anomaly_type")

    cost_by_service = {
        str(service): round(float(total), 2)
        for service, total in df.groupby("service")["cost_usd"].sum().items()
    }
    anomaly_counts = {
        str(kind): int(count)
        for kind, count in df["anomaly_type"].value_counts().items()
    }

    return DatasetSummary(
        row_count=int(len(df)),
        resource_count=int(df["resource_id"].nunique()),
        start_timestamp=df["timestamp"].min().isoformat(),
        end_timestamp=df["timestamp"].max().isoformat(),
        anomaly_count=int(is_anom.sum()),
        anomaly_rate_pct=round(float(is_anom.mean() * 100.0), 2),
        total_cost_usd=round(float(df["cost_usd"].sum()), 2),
        cost_by_service=cost_by_service,
        anomaly_counts_by_type=anomaly_counts,
    )


def save_dataset_csv(df: pd.DataFrame, output_path: Path | str) -> DatasetSummary:
    """Validate dataset and write it to CSV."""
    summary = validate_dataset(df)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return summary


if __name__ == "__main__":
    dataset = generate_usage_dataset(days=30)
    out_path = Path("data/raw/aws_usage_30d.csv")
    report = save_dataset_csv(dataset, out_path)
    print(f"Saved validated dataset to {out_path}")
    print(f"Rows: {report.row_count} | Resources: {report.resource_count}")
    print(f"Window: {report.start_timestamp} -> {report.end_timestamp}")
    print(f"Total Spend: ${report.total_cost_usd:.2f} | Anomalies: {report.anomaly_count} ({report.anomaly_rate_pct}%)")
    print(f"Spend by service: {report.cost_by_service}")