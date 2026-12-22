"""Statistical local explanations for flagged anomaly records (Sprint 10)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def explain_flagged_anomalies(
    detections_df: pd.DataFrame,
    max_items: int = 20,
) -> list[dict[str, Any]]:
    """Build concrete, non-causal explanations for top high-precision anomaly rows."""
    df = detections_df.copy()
    high_prec = (
        df["flag_usage_zscore"].astype(bool)
        | df["flag_idle_ec2_rule"].astype(bool)
        | df["flag_cost_rolling_z"].astype(bool)
    )
    flagged = df[high_prec].sort_values("anomaly_score", ascending=False).head(max_items)
    if flagged.empty:
        return []

    explanations: list[dict[str, Any]] = []
    for row in flagged.itertuples(index=False):
        hist = df[
            (df["account_id"] == row.account_id)
            & (df["service"] == row.service)
            & (df["resource_id"] == row.resource_id)
        ]
        normal_hist = hist[
            ~(
                hist["flag_usage_zscore"].astype(bool)
                | hist["flag_idle_ec2_rule"].astype(bool)
                | hist["flag_cost_rolling_z"].astype(bool)
            )
        ]
        baseline_usage = float(normal_hist["usage_amount"].median()) if not normal_hist.empty else float(hist["usage_amount"].median())
        actual_usage = float(row.usage_amount)
        usage_ratio = round(actual_usage / baseline_usage, 2) if baseline_usage > 1e-6 else None

        triggers: list[str] = []
        if bool(row.flag_usage_zscore):
            triggers.append("usage_zscore_3")
        if bool(row.flag_cost_rolling_z):
            triggers.append("cost_rolling_z_14d")
        if bool(row.flag_idle_ec2_rule):
            triggers.append("idle_ec2_cpu_rule")

        date_str = pd.Timestamp(row.date).strftime("%Y-%m-%d")
        if bool(row.flag_idle_ec2_rule):
            summary = (
                f"On {date_str}, EC2 '{row.resource_id}' ran {actual_usage:.1f} hrs "
                f"with only {float(row.avg_cpu_utilization):.1f}% average CPU (below 10% threshold)."
            )
        else:
            ratio_txt = f" ({usage_ratio:.2f}x normal median {baseline_usage:.2f})" if usage_ratio is not None else ""
            summary = (
                f"On {date_str}, {row.service} '{row.resource_id}' recorded "
                f"{actual_usage:.2f} {row.usage_unit}{ratio_txt}. "
                f"Triggered by: {', '.join(triggers)}. "
                "Indicates an unusual deviation — verify logs before concluding root cause."
            )

        explanations.append(
            {
                "date": date_str,
                "account_id": str(row.account_id),
                "service": str(row.service),
                "resource_id": str(row.resource_id),
                "anomaly_score": float(row.anomaly_score),
                "triggered_detectors": triggers,
                "actual_usage": actual_usage,
                "baseline_median_usage": round(baseline_usage, 2),
                "usage_vs_baseline_ratio": usage_ratio,
                "human_explanation": summary,
            }
        )
    return explanations