import numpy as np
import pandas as pd
import pytest

from cloud_cost_guard.evaluation.metrics import (
    compute_interval_coverage,
    error_analysis_report,
    evaluate_anomaly_report,
    threshold_sweep_report,
    walk_forward_forecast_eval,
)
from cloud_cost_guard.models.forecaster import HoltWintersForecaster


def test_evaluate_anomaly_report_computes_confusion_and_perfect_ranking() -> None:
    y_true = np.array([False] * 8 + [True, True])
    y_scores = np.array([0.1] * 7 + [0.6, 0.8, 0.9])
    y_pred = np.array([False] * 7 + [True, True, True])

    report = evaluate_anomaly_report(y_true, y_pred, y_scores)
    assert (report.tp, report.fp, report.tn, report.fn) == (2, 1, 7, 0)
    assert report.precision == pytest.approx(0.6667, abs=1e-3)
    assert report.recall == 1.0
    assert report.pr_auc == 1.0
    assert report.roc_auc == 1.0


def test_evaluate_anomaly_report_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="both positive and negative"):
        evaluate_anomaly_report([False, False], [False, False], [0.1, 0.2])


def test_error_analysis_reports_fp_by_service_and_recall_by_type() -> None:
    df = pd.DataFrame(
        {
            "service": ["EC2", "EC2", "S3", "Lambda"],
            "is_anomaly": [False, False, True, True],
            "anomaly_type": ["none", "none", "storage_runaway", "autoscaling_burst"],
        }
    )
    preds = np.array([True, False, True, False])
    analysis = error_analysis_report(df, preds)

    assert analysis["false_positives_by_service"] == {"EC2": 1}
    assert analysis["recall_by_anomaly_type"] == {
        "autoscaling_burst": 0.0,
        "storage_runaway": 1.0,
    }


def test_walk_forward_forecast_eval_runs_multiple_folds() -> None:
    dates = pd.date_range("2026-01-01", periods=28, freq="D", tz="UTC")
    weekly = np.array([70.0, 72.0, 71.0, 73.0, 69.0, 50.0, 49.0])
    spend = [weekly[i % 7] + 0.5 * i for i in range(28)]
    daily_df = pd.DataFrame({"date": dates, "total_cost_usd": spend})

    summary = walk_forward_forecast_eval(
        daily_df,
        model_factory=lambda tr: HoltWintersForecaster(7).fit(tr),
        min_train_days=14,
        horizon=5,
        step=3,
    )
    assert summary.n_folds == 4
    assert summary.mean_mape_pct < 5.0


def test_threshold_sweep_report_shows_precision_recall_tradeoff() -> None:
    y_true = np.array([False, False, False, True, True])
    y_scores = np.array([-0.1, 0.01, 0.03, 0.05, 0.2])

    sweep = threshold_sweep_report(y_true, y_scores, thresholds=(0.0, 0.04))
    assert list(sweep["flagged"]) == [4, 2]
    assert sweep.loc[1, "precision"] == 1.0
    assert sweep.loc[1, "recall"] == 1.0


def test_compute_interval_coverage_calculates_percentage() -> None:
    coverage = compute_interval_coverage(
        [10.0, 20.0, 35.0, 40.0],
        [8.0, 15.0, 25.0, 38.0],
        [12.0, 22.0, 30.0, 42.0],
    )
    assert coverage == 75.0