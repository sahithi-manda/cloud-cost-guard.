"""Automated Exploratory Data Analysis (EDA) for Cloud Cost Guard (Sprint 2).

Generates 6 unit-safe visualization figures inside ``ml/reports/figures/`` and
a structured JSON summary inside ``ml/reports/metrics/eda_summary.json``.

Usage (from repository root):
    python -m ml.notebooks.run_eda
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Use non-interactive backend so saving PNGs works cleanly without GUI windows
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ml.config.constants import (
    SERVICE_DATA_TRANSFER,
    SERVICE_EC2,
    SERVICE_LAMBDA,
    SERVICE_METADATA,
    SUPPORTED_SERVICES,
    SYNTHETIC_DATA_DISCLAIMER,
)
from ml.config.settings import ensure_directories, load_settings
from ml.data_generation.schema import (
    ENTITLEMENTS_FILENAME,
    USAGE_BILLING_FILENAME,
    USAGE_BILLING_PRIMARY_KEY,
)
from ml.utils.logger import get_logger

DAY_ORDER: list[str] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def load_synthetic_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load usage/billing and free-tier entitlement CSVs with parsed dates."""
    usage_path = data_dir / USAGE_BILLING_FILENAME
    ent_path = data_dir / ENTITLEMENTS_FILENAME

    if not usage_path.exists():
        raise FileNotFoundError(
            f"Missing {usage_path}. Run: python -m ml.data_generation.dataset_generator"
        )
    if not ent_path.exists():
        raise FileNotFoundError(
            f"Missing {ent_path}. Run: python -m ml.data_generation.dataset_generator"
        )

    usage_df = pd.read_csv(usage_path, parse_dates=["date"])
    ent_df = pd.read_csv(ent_path, parse_dates=["period_start", "period_end"])
    usage_df["day_of_week"] = usage_df["date"].dt.day_name()
    return usage_df, ent_df


def build_eda_summary(
    usage_df: pd.DataFrame,
    ent_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute structured descriptive, quality, cost, and per-service statistics."""
    null_counts = {
        col: int(count) for col, count in usage_df.isna().sum().to_dict().items()
    }
    null_pct = {
        col: round(float(count / len(usage_df) * 100.0), 2)
        for col, count in null_counts.items()
    }

    cost_by_account = {
        str(k): round(float(v), 4)
        for k, v in usage_df.groupby("account_id")["cost_usd"].sum().to_dict().items()
    }
    cost_by_service = {
        str(k): round(float(v), 4)
        for k, v in usage_df.groupby("service")["cost_usd"].sum().to_dict().items()
    }

    # Compute usage stats & usage-vs-cost correlation strictly PER SERVICE (unit safe!)
    service_stats: dict[str, dict[str, Any]] = {}
    for service in SUPPORTED_SERVICES:
        sub = usage_df[usage_df["service"] == service]
        if sub.empty:
            continue
        desc = sub["usage_amount"].describe()
        valid_pair = sub[["usage_amount", "cost_usd"]].dropna()
        corr_val: float | None = None
        if len(valid_pair) >= 2 and valid_pair["usage_amount"].nunique() > 1 and valid_pair["cost_usd"].nunique() > 1:
            corr_val = round(float(valid_pair["usage_amount"].corr(valid_pair["cost_usd"])), 4)

        service_stats[service] = {
            "usage_unit": SERVICE_METADATA[service]["usage_unit"],
            "metric_type": SERVICE_METADATA[service]["metric_type"],
            "rows": int(len(sub)),
            "usage_min": round(float(desc["min"]), 2),
            "usage_median": round(float(desc["50%"]), 2),
            "usage_mean": round(float(desc["mean"]), 2),
            "usage_max": round(float(desc["max"]), 2),
            "usage_std": round(float(desc["std"]), 2),
            "total_observed_cost_usd": round(float(sub["cost_usd"].sum()), 4),
            "usage_cost_pearson_corr": corr_val,
        }

    scenario_counts = {
        str(k): int(v)
        for k, v in usage_df[usage_df["is_anomaly"]]["scenario_name"]
        .value_counts()
        .to_dict()
        .items()
    }

    return {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "dataset_shape": {
            "usage_billing_rows": int(len(usage_df)),
            "usage_billing_cols": int(len(usage_df.columns)),
            "entitlement_rows": int(len(ent_df)),
            "entitlement_cols": int(len(ent_df.columns)),
        },
        "date_range": {
            "start": str(usage_df["date"].min().date()),
            "end": str(usage_df["date"].max().date()),
            "unique_days": int(usage_df["date"].nunique()),
        },
        "duplicate_primary_keys": int(
            usage_df.duplicated(subset=list(USAGE_BILLING_PRIMARY_KEY)).sum()
        ),
        "missing_values": {"counts": null_counts, "percent": null_pct},
        "delayed_billing_rows": int(usage_df["is_billing_delayed"].sum()),
        "anomaly_rows": int(usage_df["is_anomaly"].sum()),
        "anomaly_percent": round(float(usage_df["is_anomaly"].mean() * 100.0), 2),
        "scenario_counts": scenario_counts,
        "total_observed_synthetic_cost_usd": round(float(usage_df["cost_usd"].sum()), 4),
        "cost_by_account_usd": cost_by_account,
        "cost_by_service_usd": cost_by_service,
        "service_level_stats": service_stats,
    }


def _save_fig(fig: plt.Figure, output_path: Path) -> Path:
    """Save figure cleanly and close it to release memory."""
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_eda_figures(
    usage_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate and save all 6 unit-safe Sprint 2 EDA figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. Missing values & delayed billing overview
    null_series = usage_df.isna().sum()
    null_series = null_series[null_series > 0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if not null_series.empty:
        sns.barplot(x=null_series.index, y=null_series.values, ax=ax, color="#4C78A8")
        for idx, val in enumerate(null_series.values):
            ax.text(idx, val + 5, f"{int(val)}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Missing Values by Column (Expected: delayed cost & non-EC2 CPU)")
    ax.set_ylabel("Null Row Count")
    ax.set_xlabel("Column")
    saved.append(_save_fig(fig, figures_dir / "01_missing_values_and_delay.png"))

    # 2. Total observed synthetic cost by account & service
    agg_cost = (
        usage_df.groupby(["account_id", "service"], as_index=False)["cost_usd"]
        .sum()
        .sort_values(["account_id", "service"])
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=agg_cost, x="account_id", y="cost_usd", hue="service", ax=ax)
    ax.set_title("Total Observed Synthetic Cost by Account and Service (USD)")
    ax.set_ylabel("Observed Cost (USD — Synthetic)")
    ax.set_xlabel("Account ID")
    saved.append(_save_fig(fig, figures_dir / "02_cost_by_service_and_account.png"))

    # 3. Daily total cost per account (highlighting delayed trailing days)
    daily_cost = (
        usage_df.groupby(["date", "account_id"], as_index=False)["cost_usd"]
        .sum(min_count=1)  # keep NaN when ALL rows for that day are delayed
    )
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.lineplot(data=daily_cost, x="date", y="cost_usd", hue="account_id", ax=ax, linewidth=1.6)
    cost_spikes = usage_df[usage_df["anomaly_type"] == "cost_spike"]
    if not cost_spikes.empty:
        spike_dates = cost_spikes["date"].unique()
        for d in spike_dates:
            ax.axvline(d, color="#E45756", linestyle="--", alpha=0.35)
    ax.set_title("Daily Total Synthetic Cost per Account (gaps = delayed billing)")
    ax.set_ylabel("Daily Cost (USD — Synthetic)")
    ax.set_xlabel("Date")
    saved.append(_save_fig(fig, figures_dir / "03_daily_total_cost_timeseries.png"))

    # 4. Usage time series — 2x2 grid (ONE subplot per service = unit-safe!)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ax, service in zip(axes.flat, SUPPORTED_SERVICES):
        sub = usage_df[usage_df["service"] == service]
        unit = SERVICE_METADATA[service]["usage_unit"]
        sns.lineplot(
            data=sub,
            x="date",
            y="usage_amount",
            hue="account_id",
            ax=ax,
            linewidth=1.2,
            legend=(service == SERVICE_EC2),
        )
        anom = sub[sub["is_anomaly"] & (sub["anomaly_type"] != "cost_spike")]
        if not anom.empty:
            ax.scatter(
                anom["date"],
                anom["usage_amount"],
                color="#E45756",
                s=22,
                zorder=5,
                label="Labeled Anomaly" if service == SERVICE_EC2 else None,
            )
        ax.set_title(f"{service} Daily Usage ({unit})")
        ax.set_ylabel(unit)
        ax.set_xlabel("")
    fig.suptitle(
        "Service-Wise Daily Usage & Labeled Anomalies (Unit-Safe Subplots)",
        fontsize=13,
        y=1.01,
    )
    saved.append(_save_fig(fig, figures_dir / "04_usage_timeseries_by_service.png"))

    # 5. Weekly seasonality for variable workloads (Lambda & DataTransfer)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, service in zip(axes, (SERVICE_LAMBDA, SERVICE_DATA_TRANSFER)):
        sub = usage_df[(usage_df["service"] == service) & (~usage_df["is_anomaly"])]
        unit = SERVICE_METADATA[service]["usage_unit"]
        sns.boxplot(
            data=sub,
            x="day_of_week",
            y="usage_amount",
            order=DAY_ORDER,
            ax=ax,
            color="#72B7B2",
        )
        ax.set_title(f"{service} Weekday Seasonality (Normal Rows Only)")
        ax.set_ylabel(unit)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Weekly Seasonality Check (Mon–Fri higher than Sat–Sun)", fontsize=12, y=1.02)
    saved.append(_save_fig(fig, figures_dir / "05_weekly_seasonality_lambda_egress.png"))

    # 6. EC2 CPU utilization (idle resource scenario detection)
    ec2_df = usage_df[usage_df["service"] == SERVICE_EC2].copy()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sns.lineplot(
        data=ec2_df,
        x="date",
        y="avg_cpu_utilization",
        hue="account_id",
        ax=ax,
        linewidth=1.3,
    )
    idle_rows = ec2_df[ec2_df["scenario_name"] == "idle_ec2"]
    if not idle_rows.empty:
        ax.scatter(
            idle_rows["date"],
            idle_rows["avg_cpu_utilization"],
            color="#E45756",
            s=28,
            zorder=5,
            label="Idle EC2 Scenario",
        )
    ax.axhline(10.0, color="#666666", linestyle=":", linewidth=1.2, label="10% Low-CPU Reference")
    ax.set_title("EC2 Average CPU Utilization Over Time (Idle Instance Visibility)")
    ax.set_ylabel("CPU Utilization (%)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right", fontsize=8)
    saved.append(_save_fig(fig, figures_dir / "06_ec2_idle_resource_check.png"))

    return saved


def main() -> None:
    """CLI entrypoint for Sprint 2 automated EDA."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.notebooks.run_eda",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )

    usage_df, ent_df = load_synthetic_data(settings.data_synthetic_dir)
    summary = build_eda_summary(usage_df, ent_df)

    summary_path = settings.reports_metrics_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure_paths = generate_eda_figures(usage_df, settings.reports_figures_dir)

    logger.info("EDA summary saved -> %s", summary_path)
    logger.info("Generated %d figures inside %s", len(figure_paths), settings.reports_figures_dir)
    logger.info("Cost by account (USD, synthetic): %s", summary["cost_by_account_usd"])
    logger.info("Cost by service (USD, synthetic): %s", summary["cost_by_service_usd"])
    logger.info("Anomaly rows: %d (%.2f%%)", summary["anomaly_rows"], summary["anomaly_percent"])
    logger.info("Delayed billing rows: %d", summary["delayed_billing_rows"])


if __name__ == "__main__":
    main()