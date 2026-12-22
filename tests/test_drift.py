import numpy as np
import pandas as pd
import pytest

from cloud_cost_guard.monitoring.drift import compute_psi, detect_data_drift


def _make_distribution(mean_cost: float, n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "usage_qty": rng.normal(10.0, 1.0, size=n),
            "cpu_utilization_pct": rng.normal(45.0, 5.0, size=n),
            "network_out_gb": rng.normal(2.0, 0.3, size=n),
            "cost_usd": rng.normal(mean_cost, 0.1, size=n),
        }
    )


def test_detect_data_drift_reports_no_drift_for_matching_distributions() -> None:
    ref = _make_distribution(mean_cost=1.0, n=200, seed=1)
    cur = _make_distribution(mean_cost=1.0, n=200, seed=2)

    report = detect_data_drift(ref, cur)
    assert report.features_checked == 4
    assert report.drifted_feature_count == 0
    assert report.overall_drift_detected is False


def test_detect_data_drift_flags_shifted_cost_distribution() -> None:
    ref = _make_distribution(mean_cost=1.0, n=200, seed=1)
    cur = _make_distribution(mean_cost=3.5, n=200, seed=2)

    report = detect_data_drift(ref, cur)
    assert report.overall_drift_detected is True
    cost_res = next(r for r in report.feature_reports if r.feature == "cost_usd")
    assert cost_res.drift_detected is True
    assert cost_res.ks_statistic > 0.8
    assert cost_res.mean_shift_pct > 200.0


def test_detect_data_drift_validates_inputs() -> None:
    ref = _make_distribution(1.0, n=20)
    with pytest.raises(ValueError, match="non-empty"):
        detect_data_drift(ref, pd.DataFrame())

    with pytest.raises(ValueError, match="No matching drift features"):
        detect_data_drift(ref, pd.DataFrame({"unrelated": [1.0, 2.0]}))


def test_psi_and_retrain_trigger_flag_significant_shift_and_mae_degradation() -> None:
    ref = _make_distribution(mean_cost=1.0, n=200, seed=1)
    cur_same = _make_distribution(mean_cost=1.0, n=200, seed=3)
    assert compute_psi(ref["cost_usd"], cur_same["cost_usd"]) < 0.25

    cur_shifted = _make_distribution(mean_cost=3.5, n=200, seed=2)
    report = detect_data_drift(ref, cur_shifted, mae_baseline=2.0, mae_current=3.0)
    cost_res = next(r for r in report.feature_reports if r.feature == "cost_usd")
    assert cost_res.psi >= 0.25
    assert cost_res.drift_level == "significant"
    assert report.retrain_recommended is True
    assert "PSI" in report.retrain_reason
    assert "MAE" in report.retrain_reason
