from __future__ import annotations

from typing import Literal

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
PSI_MODERATE_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.25


def compute_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between two 1D numeric distributions."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 5 or len(cur) < 5:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)
    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi_val), 4)


class FeatureDriftResult(BaseModel):
    """KS-test, PSI, and mean-shift drift summary for a single numeric feature."""

    model_config = ConfigDict(frozen=True)

    feature: str
    reference_mean: float
    current_mean: float
    mean_shift_pct: float
    ks_statistic: float
    p_value: float
    psi: float = 0.0
    drift_level: Literal["none", "moderate", "significant"] = "none"
    drift_detected: bool


class DriftReport(BaseModel):
    """Overall dataset drift evaluation comparing reference vs incoming telemetry."""

    model_config = ConfigDict(frozen=True)

    reference_rows: int
    current_rows: int
    features_checked: int
    drifted_feature_count: int
    overall_drift_detected: bool
    retrain_recommended: bool = False
    retrain_reason: str = ""
    alert_message: str
    feature_reports: list[FeatureDriftResult]


def detect_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: tuple[str, ...] = DEFAULT_DRIFT_FEATURES,
    ks_threshold: float = 0.20,
    alpha: float = 0.05,
    mae_baseline: float | None = None,
    mae_current: float | None = None,
    mae_degradation_pct_threshold: float = 25.0,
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
        psi_val = compute_psi(ref_vals, cur_vals, bins=10)
        ks_triggered = bool((ks_stat >= ks_threshold) and (p_val < alpha))

        if psi_val >= PSI_SIGNIFICANT_THRESHOLD:
            drift_level: Literal["none", "moderate", "significant"] = "significant"
        elif psi_val >= PSI_MODERATE_THRESHOLD or ks_triggered:
            drift_level = "moderate"
        else:
            drift_level = "none"

        is_drifted = ks_triggered or (psi_val >= PSI_SIGNIFICANT_THRESHOLD)

        results.append(
            FeatureDriftResult(
                feature=col,
                reference_mean=round(ref_mean, 4),
                current_mean=round(cur_mean, 4),
                mean_shift_pct=round(mean_shift_pct, 2),
                ks_statistic=round(ks_stat, 4),
                p_value=round(p_val, 6),
                psi=psi_val,
                drift_level=drift_level,
                drift_detected=is_drifted,
            )
        )

    if not results:
        raise ValueError("No non-empty numeric features available for drift detection")

    drifted_cols = [r.feature for r in results if r.drift_detected]
    drifted_count = len(drifted_cols)
    sig_psi_cols = [r.feature for r in results if r.drift_level == "significant"]

    mae_degraded = False
    mae_reason = ""
    if mae_baseline is not None and mae_current is not None and mae_baseline > 1e-6:
        pct_change = ((mae_current - mae_baseline) / mae_baseline) * 100.0
        if pct_change >= mae_degradation_pct_threshold:
            mae_degraded = True
            mae_reason = (
                f"Forecast MAE degraded by {pct_change:.1f}% "
                f"(threshold {mae_degradation_pct_threshold:.1f}%)."
            )

    retrain_recommended = bool(sig_psi_cols) or mae_degraded
    reasons: list[str] = []
    if sig_psi_cols:
        reasons.append(f"Significant PSI >= {PSI_SIGNIFICANT_THRESHOLD} in {', '.join(sig_psi_cols)}.")
    if mae_reason:
        reasons.append(mae_reason)
    retrain_reason = (
        " ".join(reasons)
        if reasons
        else "No significant PSI drift or forecast error degradation detected."
    )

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
        retrain_recommended=retrain_recommended,
        retrain_reason=retrain_reason,
        alert_message=alert_msg,
        feature_reports=results,
    )
