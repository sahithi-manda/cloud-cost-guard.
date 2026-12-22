"""Offline anomaly detection evaluation metrics (Sprint 7)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def evaluate_anomaly_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    scenario_names: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute binary classification metrics and optional per-scenario recall."""
    yt = np.asarray(y_true, dtype=bool).ravel()
    yp = np.asarray(y_pred, dtype=bool).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    if len(yt) == 0:
        raise ValueError("Cannot evaluate empty arrays.")

    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    result: dict[str, Any] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "predicted_anomalies": tp + fp,
        "actual_anomalies": tp + fn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "false_positive_rate": round(float(fpr), 4),
    }

    if scenario_names is not None:
        scen_arr = scenario_names.astype(str).to_numpy()
        per_scenario: dict[str, dict[str, Any]] = {}
        for scenario in sorted(set(scen_arr[yt])):
            mask = scen_arr == scenario
            total = int(np.sum(mask))
            caught = int(np.sum(mask & yp))
            per_scenario[str(scenario)] = {
                "caught": caught,
                "total": total,
                "recall": round(float(caught / total) if total > 0 else 0.0, 4),
            }
        result["per_scenario_recall"] = per_scenario

    return result