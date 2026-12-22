"""Per-resource Isolation Forest anomaly detector (Sprint 7)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config.constants import SERVICE_EC2

BASE_NUMERIC_FEATURES: tuple[str, ...] = (
    "usage_amount",
    "cost_usd",
    "usage_amount_lag_1",
    "usage_amount_roll_mean_7",
    "usage_vs_roll7_ratio",
    "cost_vs_roll7_ratio",
    "dow_sin",
    "dow_cos",
)


def detect_isolation_forest_anomalies(
    df: pd.DataFrame,
    group_cols: Sequence[str] = ("account_id", "service", "resource_id"),
    contamination: float = 0.04,
    random_state: int = 42,
) -> tuple[pd.Series, pd.Series]:
    """Fit IsolationForest independently per resource group (unit-safe!).

    Automatically adds ``avg_cpu_utilization`` for EC2 groups so low-CPU idle
    instances can be detected alongside usage and cost spikes.
    Never touches any synthetic ground-truth label column.

    Returns:
        Tuple of ``(is_anomaly_flag, normalized_risk_score)`` where higher score
        means MORE anomalous.
    """
    if not (0.0 < contamination < 0.5):
        raise ValueError("contamination must be between 0.0 and 0.5.")

    flags = pd.Series(False, index=df.index, dtype=bool)
    scores = pd.Series(0.0, index=df.index, dtype=float)

    for _, grp in df.groupby(list(group_cols), sort=False):
        if len(grp) < 15:
            continue

        service = str(grp["service"].iloc[0])
        feature_cols = [c for c in BASE_NUMERIC_FEATURES if c in grp.columns]
        if service == SERVICE_EC2 and "avg_cpu_utilization" in grp.columns:
            feature_cols.append("avg_cpu_utilization")

        # Keep only columns with at least one non-null value in this group
        usable_cols = [c for c in feature_cols if grp[c].notna().any()]
        if not usable_cols:
            continue

        X = grp[usable_cols].apply(pd.to_numeric, errors="coerce")
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=150,
                        contamination=contamination,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        preds = pipeline.fit_predict(X)  # -1 = anomaly, +1 = normal
        raw_normality = pipeline.decision_function(X)  # lower = more anomalous

        flags.loc[grp.index] = preds == -1
        # Flip sign so HIGHER score always means MORE anomalous (intuitive for Sprint 8!)
        scores.loc[grp.index] = np.round(-raw_normality, 4)

    return flags, scores