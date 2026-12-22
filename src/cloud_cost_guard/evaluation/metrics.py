from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cloud_cost_guard.models.forecaster import evaluate_forecast


@dataclass(frozen=True)
class AnomalyEvalReport:
    """Detailed evaluation metrics for imbalanced anomaly detection."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float


@dataclass(frozen=True)
class WalkForwardSummary:
    """Aggregated error metrics across expanding-window forecast folds."""

    n_folds: int
    mean_mae: float
    mean_rmse: float
    mean_mape_pct: float
    std_mae: float


def evaluate_anomaly_report(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_scores: np.ndarray | pd.Series,
) -> AnomalyEvalReport:
    """Compute confusion counts, F1, PR-AUC, and ROC-AUC from labels, preds, and scores."""
    actual = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    scores = np.asarray(y_scores, dtype=float)

    if len(actual) == 0 or not (len(actual) == len(pred) == len(scores)):
        raise ValueError("y_true, y_pred, and y_scores must be non-empty and equal length")
    if len(np.unique(actual)) < 2:
        raise ValueError("y_true must contain both positive and negative samples for AUC metrics")

    tn, fp, fn, tp = confusion_matrix(actual, pred, labels=[False, True]).ravel()
    return AnomalyEvalReport(
        tp=int(tp),
        fp=int(fp),
        tn=int(tn),
        fn=int(fn),
        precision=round(float(precision_score(actual, pred, zero_division=0)), 4),
        recall=round(float(recall_score(actual, pred, zero_division=0)), 4),
        f1=round(float(f1_score(actual, pred, zero_division=0)), 4),
        pr_auc=round(float(average_precision_score(actual, scores)), 4),
        roc_auc=round(float(roc_auc_score(actual, scores)), 4),
    )


def error_analysis_report(
    df: pd.DataFrame,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, dict[str, float | int]]:
    """Break down detection recall by anomaly_type and false positives by AWS service."""
    pred = np.asarray(y_pred, dtype=bool)
    if len(df) != len(pred):
        raise ValueError("df and y_pred must have equal length")

    work = df.copy()
    work["_pred"] = pred

    anom_rows = work[work["is_anomaly"]]
    recall_by_type = {
        str(kind): round(float(group["_pred"].mean()), 4)
        for kind, group in anom_rows.groupby("anomaly_type")
    }

    fp_rows = work[(~work["is_anomaly"]) & work["_pred"]]
    fp_by_service = {
        str(svc): int(count)
        for svc, count in fp_rows.groupby("service").size().items()
    }
    return {
        "recall_by_anomaly_type": recall_by_type,
        "false_positives_by_service": fp_by_service,
    }


def walk_forward_forecast_eval(
    daily_df: pd.DataFrame,
    model_factory: Callable[[pd.DataFrame], object],
    min_train_days: int = 14,
    horizon: int = 5,
    step: int = 3,
    date_col: str = "date",
    target_col: str = "total_cost_usd",
) -> WalkForwardSummary:
    """Evaluate a time-series forecaster across expanding chronological folds."""
    ordered = daily_df.sort_values(date_col).reset_index(drop=True)
    if len(ordered) < min_train_days + horizon:
        raise ValueError("Series is too short for min_train_days + horizon")

    maes: list[float] = []
    rmses: list[float] = []
    mapes: list[float] = []

    for cutoff in range(min_train_days, len(ordered) - horizon + 1, step):
        train_fold = ordered.iloc[:cutoff].copy()
        test_fold = ordered.iloc[cutoff : cutoff + horizon].copy()

        model = model_factory(train_fold)
        preds = model.predict(len(test_fold))["predicted_cost_usd"]
        metrics = evaluate_forecast(test_fold[target_col], preds)

        maes.append(metrics.mae)
        rmses.append(metrics.rmse)
        mapes.append(metrics.mape_pct)

    return WalkForwardSummary(
        n_folds=len(maes),
        mean_mae=round(float(np.mean(maes)), 4),
        mean_rmse=round(float(np.mean(rmses)), 4),
        mean_mape_pct=round(float(np.mean(mapes)), 2),
        std_mae=round(float(np.std(maes)), 4),
    )


def threshold_sweep_report(
    y_true: np.ndarray | pd.Series,
    y_scores: np.ndarray | pd.Series,
    thresholds: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08),
) -> pd.DataFrame:
    """Evaluate Precision, Recall, and F1 across candidate score cutoff thresholds."""
    actual = np.asarray(y_true, dtype=bool)
    scores = np.asarray(y_scores, dtype=float)
    rows: list[dict[str, float | int]] = []

    for thresh in thresholds:
        preds = scores > thresh
        rows.append(
            {
                "threshold": thresh,
                "flagged": int(preds.sum()),
                "precision": round(float(precision_score(actual, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(actual, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(actual, preds, zero_division=0)), 4),
            }
        )
    return pd.DataFrame(rows)


def compute_interval_coverage(
    y_true: np.ndarray | pd.Series,
    lower_bound: np.ndarray | pd.Series,
    upper_bound: np.ndarray | pd.Series,
) -> float:
    """Return percentage (0-100) of actual values falling inside [lower_bound, upper_bound]."""
    actual = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower_bound, dtype=float)
    upper = np.asarray(upper_bound, dtype=float)
    if len(actual) == 0 or not (len(actual) == len(lower) == len(upper)):
        raise ValueError("y_true, lower_bound, and upper_bound must be non-empty and equal length")
    if (lower > upper).any():
        raise ValueError("lower_bound cannot exceed upper_bound")

    covered = (actual >= lower) & (actual <= upper)
    return round(float(np.mean(covered) * 100.0), 2)


if __name__ == "__main__":
    from cloud_cost_guard.data.preprocess import chronological_split
    from cloud_cost_guard.models.anomaly_detector import (
        HybridCostGuardDetector,
        IsolationForestDetector,
    )
    from cloud_cost_guard.models.forecaster import (
        HoltWintersForecaster,
        RidgeRecursiveForecaster,
        despike_training_series,
    )

    hourly_df = pd.read_csv("data/processed/features_hourly.csv")
    hourly_df["timestamp"] = pd.to_datetime(hourly_df["timestamp"], utc=True)
    train_h, test_h = chronological_split(hourly_df, train_ratio=0.5, time_col="timestamp")

    hybrid = HybridCostGuardDetector(contamination=0.025, score_offset=0.04).fit(train_h)
    for name, det in [
        ("Isolation Forest", IsolationForestDetector(contamination=0.03).fit(train_h)),
        ("Hybrid Cost Guard", hybrid),
    ]:
        preds = det.predict(test_h)
        scores = det.score_samples(test_h)
        print(f"\n=== {name} ===")
        print(evaluate_anomaly_report(test_h["is_anomaly"], preds, scores))
        print("Error Analysis:", error_analysis_report(test_h, preds))

    print("\n=== Hybrid Threshold Sweep ===")
    print(
        threshold_sweep_report(
            test_h["is_anomaly"],
            hybrid.score_samples(test_h),
        ).to_string(index=False)
    )

    daily_df = pd.read_csv("data/processed/daily_spend.csv")
    daily_df["date"] = pd.to_datetime(daily_df["date"], utc=True)

    print("\n=== Walk-Forward Forecast Evaluation (horizon=5, step=3) ===")
    hw_cv = walk_forward_forecast_eval(
        daily_df,
        lambda tr: HoltWintersForecaster(7).fit(despike_training_series(tr)),
    )
    ridge_cv = walk_forward_forecast_eval(
        daily_df,
        lambda tr: RidgeRecursiveForecaster(alpha=1.0).fit(despike_training_series(tr)),
    )
    print("Holt-Winters (despiked):", hw_cv)
    print("Ridge (despiked):       ", ridge_cv)