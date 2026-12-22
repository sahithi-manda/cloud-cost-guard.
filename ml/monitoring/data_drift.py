"""Unit-safe data drift detection using PSI and KS two-sample test (Sprint 13)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

# Standard industry PSI interpretation thresholds
PSI_MODERATE_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.25


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between two 1D distributions.

    Returns ``0.0`` when either distribution is nearly constant.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 5 or len(cur) < 5:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Constant or near-constant series (e.g., flat 24h EC2 VM)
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


def detect_usage_and_cost_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    value_col: str = "usage_amount",
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Run unit-safe KS + PSI drift checks per ``(account_id, service)``."""
    results: list[dict[str, Any]] = []
    keys = sorted(
        set(zip(reference_df["account_id"].astype(str), reference_df["service"].astype(str)))
        & set(zip(current_df["account_id"].astype(str), current_df["service"].astype(str)))
    )
    for acct, svc in keys:
        ref_vals = (
            reference_df[(reference_df["account_id"] == acct) & (reference_df["service"] == svc)][value_col]
            .dropna()
            .to_numpy(dtype=float)
        )
        cur_vals = (
            current_df[(current_df["account_id"] == acct) & (current_df["service"] == svc)][value_col]
            .dropna()
            .to_numpy(dtype=float)
        )
        if len(ref_vals) < 10 or len(cur_vals) < 10:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        psi_val = compute_psi(ref_vals, cur_vals, bins=10)

        if psi_val >= PSI_SIGNIFICANT_THRESHOLD:
            level = "significant"
        elif psi_val >= PSI_MODERATE_THRESHOLD or p_val < alpha:
            level = "moderate"
        else:
            level = "none"

        results.append(
            {
                "account_id": acct,
                "service": svc,
                "metric": value_col,
                "ref_mean": round(float(np.mean(ref_vals)), 4),
                "cur_mean": round(float(np.mean(cur_vals)), 4),
                "psi": psi_val,
                "ks_statistic": round(float(ks_stat), 4),
                "ks_p_value": round(float(p_val), 6),
                "drift_level": level,
            }
        )
    return results