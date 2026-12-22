"""End-to-end training, evaluation, and artifact persistence pipeline (Sprint 11).

Usage (from repository root):
    python -m ml.pipelines.training_pipeline --version v1
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ml.anomaly_detection.anomaly_pipeline import run_anomaly_detection
from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.config.settings import ensure_directories, load_settings
from ml.data_generation.schema import USAGE_BILLING_FEATURE_COLUMNS
from ml.explainability.anomaly_explainer import explain_flagged_anomalies
from ml.explainability.forecast_explainer import explain_account_cost_forecasts
from ml.explainability.recommendation_explainer import explain_recommendations
from ml.feature_engineering.feature_pipeline import (
    build_daily_account_cost_features,
    build_usage_billing_features,
)
from ml.forecasting.cost_forecasting import run_cost_forecasting_benchmark
from ml.forecasting.limit_exhaustion import build_free_tier_predictions
from ml.forecasting.usage_forecasting import run_usage_forecasting
from ml.preprocessing.data_loader import load_entitlements
from ml.preprocessing.preprocessing_pipeline import run_preprocessing
from ml.recommendations.recommendation_engine import generate_recommendations
from ml.risk_scoring.risk_calculator import build_risk_scores
from ml.utils.logger import get_logger
from ml.utils.model_utils import save_model_bundle


def run_training_pipeline(
    input_dir: Path,
    models_dir: Path,
    version: str = "v1",
    test_size: int = 30,
    forecast_horizon: int = 30,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Train/benchmark all Cloud Cost Guard intelligence modules and persist bundle."""
    usage_proc, daily_cost_proc, prep_report = run_preprocessing(
        input_dir=input_dir, include_labels=True
    )
    ent_df = load_entitlements(input_dir / "free_tier_entitlements.csv")

    usage_feat = build_usage_billing_features(usage_proc)
    daily_cost_feat = build_daily_account_cost_features(daily_cost_proc)

    cost_report, cost_fc_df, _ = run_cost_forecasting_benchmark(
        daily_cost_feat, test_size=test_size, forecast_horizon=forecast_horizon
    )
    usage_report, usage_fc_df = run_usage_forecasting(
        usage_proc, test_size=test_size, forecast_horizon=forecast_horizon
    )
    limit_preds_df = build_free_tier_predictions(usage_proc, usage_fc_df, ent_df)
    det_df, anomaly_report = run_anomaly_detection(usage_feat, random_state=random_seed)
    risk_df = build_risk_scores(det_df, limit_preds_df, usage_fc_df)
    recs = generate_recommendations(risk_df, limit_preds_df, det_df)

    # Generate XAI outputs for auditability
    fc_exps = explain_account_cost_forecasts(daily_cost_proc, cost_report)
    anom_exps = explain_flagged_anomalies(det_df, max_items=15)
    rec_exps = explain_recommendations([r.to_dict() for r in recs], risk_df)

    cost_winners = {
        acct: info["selected_model"] for acct, info in cost_report["accounts"].items()
    }
    usage_winners = {
        key: info["selected_model"] for key, info in usage_report["series"].items()
    }

    bundle: dict[str, Any] = {
        "version": version,
        "random_seed": random_seed,
        "forecast_horizon_days": forecast_horizon,
        "required_usage_columns": list(USAGE_BILLING_FEATURE_COLUMNS),
        "selected_cost_models": cost_winners,
        "selected_usage_models": usage_winners,
        "anomaly_detectors": ["usage_zscore_3", "cost_rolling_z_14d", "idle_ec2_cpu_rule"],
        "severity_thresholds": {"Low": "<25", "Medium": "25-49.99", "High": "50-74.99", "Critical": ">=75"},
    }
    metadata: dict[str, Any] = {
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "random_seed": random_seed,
        "test_size_days": test_size,
        "forecast_horizon_days": forecast_horizon,
        "preprocessing_summary": prep_report["outputs"],
        "selected_cost_models": cost_winners,
        "selected_usage_models": usage_winners,
        "cost_metrics_summary": {
            acct: info["best_metrics"] for acct, info in cost_report["accounts"].items()
        },
        "anomaly_metrics_summary": anomaly_report.get("detectors", {}),
        "total_recommendations": len(recs),
        "xai_counts": {
            "forecast_explanations": len(fc_exps),
            "anomaly_explanations": len(anom_exps),
            "recommendation_explanations": len(rec_exps),
        },
    }
    saved_paths = save_model_bundle(bundle, models_dir, version, metadata)

    return {
        "saved_paths": {k: str(v) for k, v in saved_paths.items()},
        "cost_winners": cost_winners,
        "usage_series_count": len(usage_winners),
        "recommendations_count": len(recs),
        "forecast_rows": int(len(cost_fc_df)),
    }


def _parse_args() -> argparse.Namespace:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Run end-to-end ML training & artifact persistence.")
    parser.add_argument("--version", default="v1", help="Model bundle version label (default: v1).")
    parser.add_argument("--test-size", type=int, default=30, help="Chronological holdout days.")
    parser.add_argument(
        "--horizon",
        type=int,
        default=settings.forecast_horizon_days,
        help="Forward forecast horizon in days.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for Sprint 11 training pipeline."""
    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.pipelines.training_pipeline",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )
    args = _parse_args()

    result = run_training_pipeline(
        input_dir=settings.data_synthetic_dir,
        models_dir=settings.trained_models_dir,
        version=args.version,
        test_size=args.test_size,
        forecast_horizon=args.horizon,
        random_seed=settings.random_seed,
    )
    logger.info("Training pipeline complete! Version=%s", args.version)
    logger.info("Selected cost models: %s", result["cost_winners"])
    logger.info("Usage series modeled: %d | Recommendations: %d", result["usage_series_count"], result["recommendations_count"])
    for k, p in result["saved_paths"].items():
        logger.info("Saved %s -> %s", k, p)


if __name__ == "__main__":
    main()