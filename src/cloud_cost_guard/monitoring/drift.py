from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy.stats import ks_2samp

DEFAULT_DRIFT_FEATURES: tuple[str, ...] = (
    "usage_qty",
    "cpu_utilization_pct",
    "network_out_gb",
    "cost_usd",
    "cost_zscore_24h",
    "cost_per_cpu",
)


class FeatureDriftResult(BaseModel):
    """KS-test and mean-shift drift summary for a single numeric feature."""

    model_config = ConfigDict(frozen=True)

    feature: str
    reference_mean: float
    current_mean: float
    mean_shift_pct: float
    ks_statistic: float
    p_value: float
    drift_detected: bool


class DriftReport(BaseModel):
    """Overall dataset drift evaluation comparing reference vs incoming telemetry."""

    model_config = ConfigDict(frozen=True)

    reference_rows: int
    current_rows: int
    features_checked: int
    drifted_feature_count: int
    overall_drift_detected: bool
    alert_message: str
    feature_reports: list[FeatureDriftResult]


def detect_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: tuple[str, ...] = DEFAULT_DRIFT_FEATURES,
    ks_threshold: float = 0.20,
    alpha: float = 0.05,
) -> DriftReport:
    """Compare incoming telemetry feature distributions against reference training data."""
    if reference_df.empty or current_df.empty:
        raise ValueError("Both reference_df and current_df must be non-empty")
    if not (0.0 < ks_threshold <= 1.0) or not (0.0 < alpha < 1.0):
        raise ValueError("ks_threshold must be in (0, 1] and alpha in (0, 1)")

    common_features = [f for f in features if f in reference_df.columns and f in current_df.columns]
    if not common_features:
        raise ValueError("No matching drift features found across reference and current DataFrames")

    results: list[FeatureDriftResult] = []
    for col in common_features:
        ref_vals = reference_df[col].dropna().to_numpy(dtype=float)
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ref_mean = float(np.mean(ref_vals))
        cur_mean = float(np.mean(cur_vals))
        mean_shift_pct = ((cur_mean - ref_mean) / max(abs(ref_mean), 1e-6)) * 100.0

        ks_res = ks_2samp(ref_vals, cur_vals)
        ks_stat = float(ks_res.statistic)
        p_val = float(ks_res.pvalue)
        is_drifted = bool((ks_stat >= ks_threshold) and (p_val < alpha))

        results.append(
            FeatureDriftResult(
                feature=col,
                reference_mean=round(ref_mean, 4),
                current_mean=round(cur_mean, 4),
                mean_shift_pct=round(mean_shift_pct, 2),
                ks_statistic=round(ks_stat, 4),
                p_value=round(p_val, 6),
                drift_detected=is_drifted,
            )
        )

    if not results:
        raise ValueError("No non-empty numeric features available for drift detection")

    drifted_cols = [r.feature for r in results if r.drift_detected]
    drifted_count = len(drifted_cols)
    alert_msg = (
        f"Data drift detected in {drifted_count}/{len(results)} feature(s): {', '.join(drifted_cols)}."
        if drifted_count > 0
        else f"No significant feature drift across {len(results)} monitored feature(s)."
    )

    return DriftReport(
        reference_rows=int(len(reference_df)),
        current_rows=int(len(current_df)),
        features_checked=len(results),
        drifted_feature_count=drifted_count,
        overall_drift_detected=drifted_count > 0,
        alert_message=alert_msg,
        feature_reports=results,
    )
