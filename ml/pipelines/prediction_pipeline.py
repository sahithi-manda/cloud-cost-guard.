"""Stateless inference pipeline for unlabeled AWS usage & billing data (Sprint 11).

Designed to be called directly by the Sprint 12 FastAPI ML router.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.anomaly_detection.anomaly_pipeline import run_anomaly_detection
from ml.config.constants import SYNTHETIC_DATA_DISCLAIMER
from ml.data_generation.schema import (
    ENTITLEMENTS_COLUMNS,
    SYNTHETIC_LABEL_COLUMNS,
    USAGE_BILLING_FEATURE_COLUMNS,
)
from ml.explainability.anomaly_explainer import explain_flagged_anomalies
from ml.explainability.recommendation_explainer import explain_recommendations
from ml.feature_engineering.feature_pipeline import build_usage_billing_features
from ml.forecasting.cost_forecasting import _run_model as _run_cost_model
from ml.forecasting.limit_exhaustion import build_free_tier_predictions
from ml.forecasting.usage_forecasting import _run_usage_model
from ml.preprocessing.data_cleaner import clean_entitlements, clean_usage_billing
from ml.preprocessing.data_transformer import (
    aggregate_daily_account_cost,
    aggregate_daily_service_usage,
    merge_entitlements,
)
from ml.preprocessing.missing_values import handle_missing_values
from ml.recommendations.recommendation_engine import generate_recommendations
from ml.risk_scoring.risk_calculator import build_risk_scores
from ml.utils.model_utils import load_latest_bundle


def _sanitize_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe records (timestamps -> ISO, NaN -> None)."""
    safe = df.copy()
    for col in safe.columns:
        if pd.api.types.is_datetime64_any_dtype(safe[col]):
            safe[col] = safe[col].dt.strftime("%Y-%m-%d")
    return safe.where(safe.notna(), None).to_dict(orient="records")


def run_inference_pipeline(
    usage_df: pd.DataFrame,
    entitlements_df: pd.DataFrame,
    models_dir: Path | None = None,
    horizon_days: int = 30,
    account_budgets_usd: dict[str, float] | None = None,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run full Cloud Cost Guard intelligence on unlabeled incoming DataFrames.

    Never reads or requires synthetic ground-truth label columns.
    """
    if horizon_days <= 0:
        raise ValueError(f"horizon_days must be > 0, got {horizon_days}.")

    missing_u = [c for c in USAGE_BILLING_FEATURE_COLUMNS if c not in usage_df.columns]
    if missing_u:
        raise ValueError(f"usage_df is missing required columns: {missing_u}")
    missing_e = [c for c in ENTITLEMENTS_COLUMNS if c not in entitlements_df.columns]
    if missing_e:
        raise ValueError(f"entitlements_df is missing required columns: {missing_e}")

    # Load selected model bundle if available; otherwise use safe defaults
    bundle: dict[str, Any] = {}
    model_version = "default_unpersisted"
    if models_dir is not None and (models_dir / "latest_manifest.json").exists():
        bundle, meta = load_latest_bundle(models_dir)
        model_version = str(meta.get("version", "unknown"))

    selected_cost_models: dict[str, str] = bundle.get("selected_cost_models", {})
    selected_usage_models: dict[str, str] = bundle.get("selected_usage_models", {})

    # Strip any synthetic labels defensively so inference is strictly unlabeled
    drop_labels = [c for c in SYNTHETIC_LABEL_COLUMNS if c in usage_df.columns]
    unlabeled_usage = usage_df.drop(columns=drop_labels).copy()

    # 1. Preprocess & merge entitlements
    u_clean, _ = clean_usage_billing(unlabeled_usage)
    e_clean, _ = clean_entitlements(entitlements_df)
    u_ready, _ = handle_missing_values(u_clean)
    u_merged = merge_entitlements(u_ready, e_clean)
    daily_cost_df = aggregate_daily_account_cost(u_merged)

    # 2. Leak-free features
    u_feat = build_usage_billing_features(u_merged)

    # 3. Cost forecasts using persisted winning model (fallback: seasonal_naive_7d)
    cost_fc_rows: list[dict[str, Any]] = []
    for account_id, acct_df in daily_cost_df.groupby("account_id", sort=True):
        acct_df = acct_df.sort_values("date", ignore_index=True)
        model_name = selected_cost_models.get(str(account_id), "seasonal_naive_7d")
        fc = _run_cost_model(model_name, acct_df, horizon=horizon_days)
        last_date = pd.Timestamp(acct_df["date"].max()).to_pydatetime()
        for step in range(1, horizon_days + 1):
            next_d = last_date + timedelta(days=step)
            idx = step - 1
            cost_fc_rows.append(
                {
                    "date": next_d.strftime("%Y-%m-%d"),
                    "account_id": str(account_id),
                    "selected_model": model_name,
                    "forecast_cost_usd": round(float(fc.point_forecast[idx]), 4),
                    "lower_95_usd": round(float(fc.lower_bound[idx]), 4),
                    "upper_95_usd": round(float(fc.upper_bound[idx]), 4),
                }
            )
    cost_fc_df = pd.DataFrame(cost_fc_rows)

    # 4. Usage forecasts per (account, service)
    svc_daily = aggregate_daily_service_usage(u_ready)
    usage_fc_rows: list[dict[str, Any]] = []
    for (acct, svc, unit, mtype), grp in svc_daily.groupby(
        ["account_id", "service", "usage_unit", "metric_type"], sort=True
    ):
        grp = grp.sort_values("date", ignore_index=True)
        key = f"{acct}:{svc}"
        model_name = selected_usage_models.get(key, "seasonal_naive_7d")
        fc = _run_usage_model(model_name, grp["usage_amount"].to_numpy(dtype=float), horizon_days)
        last_date = pd.Timestamp(grp["date"].max()).to_pydatetime()
        for step in range(1, horizon_days + 1):
            next_d = last_date + timedelta(days=step)
            idx = step - 1
            usage_fc_rows.append(
                {
                    "date": next_d.strftime("%Y-%m-%d"),
                    "billing_period": next_d.strftime("%Y-%m"),
                    "account_id": str(acct),
                    "service": str(svc),
                    "usage_unit": str(unit),
                    "metric_type": str(mtype),
                    "selected_model": model_name,
                    "forecast_usage": round(float(fc.point_forecast[idx]), 4),
                    "lower_95_usage": round(float(fc.lower_bound[idx]), 4),
                    "upper_95_usage": round(float(fc.upper_bound[idx]), 4),
                }
            )
    usage_fc_df = pd.DataFrame(usage_fc_rows)

    # 5. Free-tier predictions, anomaly detection, risk scoring, recommendations & XAI
    limit_preds_df = build_free_tier_predictions(u_ready, usage_fc_df, e_clean)
    det_df, _ = run_anomaly_detection(u_feat, random_state=random_seed)
    risk_df = build_risk_scores(
        det_df, limit_preds_df, usage_fc_df, account_budgets_usd=account_budgets_usd
    )
    recs = generate_recommendations(risk_df, limit_preds_df, det_df)
    rec_dicts = [r.to_dict() for r in recs]

    anom_exps = explain_flagged_anomalies(det_df, max_items=15)
    rec_exps = explain_recommendations(rec_dicts, risk_df)

    # Only return flagged anomaly rows to keep API payloads crisp
    high_prec = (
        det_df["flag_usage_zscore"].astype(bool)
        | det_df["flag_idle_ec2_rule"].astype(bool)
        | det_df["flag_cost_rolling_z"].astype(bool)
    )
    flagged_df = det_df[high_prec].sort_values(["date", "anomaly_score"], ascending=[False, False])

    return {
        "model_version": model_version,
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        "horizon_days": horizon_days,
        "cost_forecasts": _sanitize_records(cost_fc_df),
        "usage_forecasts": _sanitize_records(usage_fc_df),
        "free_tier_predictions": _sanitize_records(limit_preds_df),
        "anomalies": _sanitize_records(flagged_df),
        "anomaly_explanations": anom_exps,
        "risk_scores": _sanitize_records(risk_df),
        "recommendations": rec_dicts,
        "recommendation_explanations": rec_exps,
    }