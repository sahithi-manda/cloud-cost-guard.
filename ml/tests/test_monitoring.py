"""Sprint 13 tests for data drift detection and retraining triggers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.monitoring.data_drift import compute_psi, detect_usage_and_cost_drift
from ml.monitoring.model_monitor import evaluate_retraining_need


def test_psi_is_low_for_same_distribution_and_high_for_shift() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(50.0, 5.0, size=200)
    same = rng.normal(50.0, 5.0, size=200)
    shifted = rng.normal(80.0, 5.0, size=200)

    assert compute_psi(ref, same) < 0.15
    assert compute_psi(ref, shifted) > 0.25


def test_evaluate_retraining_need_triggers_on_mae_degradation_and_drift() -> None:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    usage = np.concatenate([rng.normal(10.0, 1.0, 60), rng.normal(40.0, 2.0, 30)])
    df = pd.DataFrame(
        {
            "date": dates,
            "account_id": "a1",
            "service": "DataTransfer",
            "usage_amount": usage,
            "cost_usd": usage * 0.09,
        }
    )
    drift = detect_usage_and_cost_drift(df.iloc[:60], df.iloc[60:], "usage_amount")
    assert drift[0]["drift_level"] == "significant"

    report = evaluate_retraining_need(
        df, recent_days=30, mae_baseline=1.0, mae_current=1.5
    )
    assert report["retrain_recommended"] is True
    assert report["mae_degradation_triggered"] is True