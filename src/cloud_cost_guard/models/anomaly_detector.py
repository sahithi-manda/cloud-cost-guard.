from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cloud_cost_guard.config import DEFAULT_SEED
from cloud_cost_guard.data.schema import AnomalyType
from cloud_cost_guard.features.engineer import ANOMALY_FEATURE_COLUMNS


@dataclass(frozen=True)
class AnomalyMetrics:
    """Classification metrics for anomaly detection on imbalanced telemetry."""

    precision: float
    recall: float
    f1: float
    flagged_count: int
    true_count: int


def evaluate_anomaly_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> AnomalyMetrics:
    """Compute Precision, Recall, F1, and counts for binary anomaly predictions."""
    actual = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    if len(actual) == 0 or len(actual) != len(pred):
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length")

    return AnomalyMetrics(
        precision=round(float(precision_score(actual, pred, zero_division=0)), 4),
        recall=round(float(recall_score(actual, pred, zero_division=0)), 4),
        f1=round(float(f1_score(actual, pred, zero_division=0)), 4),
        flagged_count=int(pred.sum()),
        true_count=int(actual.sum()),
    )


class BaseAnomalyDetector:
    """Shared interface and DataFrame annotation helper for anomaly detectors."""

    def _require_columns(self, df: pd.DataFrame, cols: tuple[str, ...]) -> None:
        if df.empty:
            raise ValueError("Input DataFrame cannot be empty")
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

    def score_samples(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of df annotated with predicted_anomaly and anomaly_score."""
        out = df.copy()
        out["predicted_anomaly"] = self.predict(df)
        out["anomaly_score"] = np.round(self.score_samples(df), 4)
        return out


class ZScoreAnomalyDetector(BaseAnomalyDetector):
    """Univariate baseline detector flagging extreme rolling cost Z-scores."""

    def __init__(
        self,
        z_threshold: float = 3.0,
        feature_col: str = "cost_zscore_24h",
    ) -> None:
        if z_threshold <= 0.0:
            raise ValueError("z_threshold must be positive")
        self.z_threshold = z_threshold
        self.feature_col = feature_col

    def fit(self, df: pd.DataFrame) -> ZScoreAnomalyDetector:
        self._require_columns(df, (self.feature_col,))
        return self

    def score_samples(self, df: pd.DataFrame) -> np.ndarray:
        self._require_columns(df, (self.feature_col,))
        return np.abs(df[self.feature_col].to_numpy(dtype=float))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.score_samples(df) >= self.z_threshold


class IsolationForestDetector(BaseAnomalyDetector):
    """Unsupervised Isolation Forest detector over engineered FinOps features."""

    def __init__(
        self,
        contamination: float = 0.03,
        n_estimators: int = 200,
        random_state: int = DEFAULT_SEED,
        feature_cols: tuple[str, ...] = ANOMALY_FEATURE_COLUMNS,
    ) -> None:
        if not (0.0 < contamination <= 0.5):
            raise ValueError("contamination must be in (0.0, 0.5]")
        if n_estimators < 10:
            raise ValueError("n_estimators must be >= 10")

        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.feature_cols = feature_cols
        self._pipeline: Pipeline | None = None

    def fit(self, df: pd.DataFrame) -> IsolationForestDetector:
        self._require_columns(df, self.feature_cols)
        X = df[list(self.feature_cols)]

        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=self.n_estimators,
                        contamination=self.contamination,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self._pipeline.fit(X)
        return self

    def score_samples(self, df: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("Detector must be fitted before calling score_samples()")
        self._require_columns(df, self.feature_cols)
        return -self._pipeline.decision_function(df[list(self.feature_cols)])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("Detector must be fitted before calling predict()")
        self._require_columns(df, self.feature_cols)
        raw_preds = self._pipeline.predict(df[list(self.feature_cols)])
        return raw_preds == -1


class HybridCostGuardDetector(BaseAnomalyDetector):
    """Combines Isolation Forest scoring with sustained-idle and recovery-drop FinOps rules."""

    def __init__(
        self,
        contamination: float = 0.025,
        idle_cpu_threshold: float = 5.0,
        idle_min_hours: int = 6,
        score_offset: float = 0.04,
        random_state: int = DEFAULT_SEED,
        feature_cols: tuple[str, ...] = ANOMALY_FEATURE_COLUMNS,
    ) -> None:
        if idle_min_hours < 1:
            raise ValueError("idle_min_hours must be >= 1")
        self.idle_cpu_threshold = idle_cpu_threshold
        self.idle_min_hours = idle_min_hours
        self.score_offset = score_offset
        self.iforest = IsolationForestDetector(
            contamination=contamination,
            random_state=random_state,
            feature_cols=feature_cols,
        )

    def fit(self, df: pd.DataFrame) -> HybridCostGuardDetector:
        self.iforest.fit(df)
        return self

    def _idle_mask(self, df: pd.DataFrame) -> np.ndarray:
        has_cpu = df["has_cpu_metric"].to_numpy() == 1
        cpu_vals = df["cpu_utilization_pct"].to_numpy(dtype=float)
        paying_cost = df["cost_usd"].to_numpy(dtype=float) > 0.0
        point_idle = has_cpu & (cpu_vals <= self.idle_cpu_threshold) & paying_cost

        if (
            self.idle_min_hours > 1
            and {"timestamp", "resource_id"}.issubset(df.columns)
            and int(df.groupby("resource_id").size().max()) >= self.idle_min_hours
        ):
            work = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(df["timestamp"], utc=True),
                    "resource_id": df["resource_id"],
                    "_point_idle": point_idle.astype(int),
                },
                index=df.index,
            ).sort_values(["resource_id", "timestamp"])

            sustained = (
                work.groupby("resource_id", sort=False)["_point_idle"]
                .transform(
                    lambda s: s.rolling(
                        window=self.idle_min_hours,
                        min_periods=self.idle_min_hours,
                    ).min()
                )
                .fillna(0)
                .astype(bool)
            )
            return sustained.reindex(df.index).to_numpy(dtype=bool)

        return point_idle

    def _recovery_drop_mask(self, df: pd.DataFrame) -> np.ndarray:
        return (df["cost_zscore_24h"].to_numpy(dtype=float) < -1.2) & (
            df["usage_ratio_24h"].to_numpy(dtype=float) < 0.8
        )

    def score_samples(self, df: pd.DataFrame) -> np.ndarray:
        ml_scores = self.iforest.score_samples(df)
        is_recovery = self._recovery_drop_mask(df)
        is_idle = self._idle_mask(df)

        adjusted = np.where(is_recovery, np.minimum(ml_scores, -0.5), ml_scores)
        return np.where(is_idle, np.maximum(adjusted, 0.25), adjusted)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        ml_scores = self.iforest.score_samples(df)
        is_idle = self._idle_mask(df)
        is_recovery = self._recovery_drop_mask(df)
        return is_idle | ((ml_scores > self.score_offset) & ~is_recovery)

    def classify_incident(self, df: pd.DataFrame) -> np.ndarray:
        """Assign an AnomalyType label to each predicted anomaly row."""
        flagged = self.predict(df)
        is_idle = self._idle_mask(df)
        has_cpu = df["has_cpu_metric"].to_numpy() == 1
        cpu = df["cpu_utilization_pct"].to_numpy(dtype=float)
        service = (
            df["service"].astype(str).to_numpy()
            if "service" in df.columns
            else np.full(len(df), "", dtype=object)
        )

        labels = np.full(len(df), AnomalyType.NONE.value, dtype=object)
        labels[flagged & is_idle] = AnomalyType.IDLE_RESOURCE.value

        crypto_mask = flagged & ~is_idle & has_cpu & (cpu >= 90.0)
        labels[crypto_mask] = AnomalyType.CRYPTO_MINING_SPIKE.value

        s3_mask = flagged & (labels == AnomalyType.NONE.value) & (service == "S3")
        labels[s3_mask] = AnomalyType.STORAGE_RUNAWAY.value

        burst_mask = flagged & (labels == AnomalyType.NONE.value)
        labels[burst_mask] = AnomalyType.AUTOSCALING_BURST.value
        return labels

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        out = super().detect(df)
        out["predicted_type"] = self.classify_incident(df)
        return out


def save_detector(detector: BaseAnomalyDetector, output_path: Path | str) -> Path:
    """Persist a fitted anomaly detector artifact to disk using joblib."""
    if type(detector).__module__ == "__main__":
        raise ValueError(
            "Cannot serialize a detector created from '__main__'. "
            "Import the class from 'cloud_cost_guard.models.anomaly_detector' first."
        )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, target)
    return target


def load_detector(model_path: Path | str) -> BaseAnomalyDetector:
    """Load a persisted anomaly detector artifact from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Detector model not found at {path}")
    return joblib.load(path)


if __name__ == "__main__":
    from cloud_cost_guard.data.preprocess import chronological_split
    from cloud_cost_guard.models.anomaly_detector import (
        HybridCostGuardDetector as PackageHybridDetector,
        IsolationForestDetector as PackageIsolationDetector,
        ZScoreAnomalyDetector as PackageZScoreDetector,
        evaluate_anomaly_predictions as eval_predictions,
        save_detector as persist_detector,
    )

    hourly_df = pd.read_csv("data/processed/features_hourly.csv")
    hourly_df["timestamp"] = pd.to_datetime(hourly_df["timestamp"], utc=True)

    train_df, test_df = chronological_split(hourly_df, train_ratio=0.5, time_col="timestamp")
    y_test = test_df["is_anomaly"]

    detectors = [
        ("Z-Score (z>=3.0)", PackageZScoreDetector(z_threshold=3.0).fit(train_df)),
        ("Isolation Forest", PackageIsolationDetector(contamination=0.03).fit(train_df)),
        ("Hybrid Cost Guard", PackageHybridDetector(contamination=0.025).fit(train_df)),
    ]

    for name, det in detectors:
        preds = det.predict(test_df)
        print(f"{name:18s} -> {eval_predictions(y_test, preds)}")

    hybrid = detectors[-1][1]
    persist_detector(hybrid, "models/artifacts/hybrid_detector.joblib")
    print("\nPredicted incident breakdown on holdout test set:")
    annotated = hybrid.detect(test_df)
    print(annotated.loc[annotated["predicted_anomaly"], "predicted_type"].value_counts())