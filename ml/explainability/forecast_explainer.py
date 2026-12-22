"""Forecast explainability & exact Ridge feature importance (Sprint 10)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.forecasting.regression_models import FEATURE_COLS, _make_feature_row


def compute_ridge_feature_importance(
    account_daily_df: pd.DataFrame,
    target_col: str = "total_cost_usd",
    alpha: float = 1.0,
) -> list[dict[str, Any]]:
    """Compute exact standardized Ridge coefficients (feature attributions).

    Because features are standardized with ``StandardScaler``, larger
    ``|coefficient|`` means stronger marginal influence on predicted daily cost.
    Note: reflects statistical association, not proven causation.
    """
    ordered = account_daily_df[["date", target_col]].copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date").dropna(subset=[target_col]).reset_index(drop=True)
    if len(ordered) < 15:
        return []

    values = ordered[target_col].astype(float).tolist()
    dates = ordered["date"].tolist()

    X_rows = [_make_feature_row(values[:i], dates[i]) for i in range(7, len(values))]
    y = np.asarray(values[7:], dtype=float)
    X = pd.DataFrame(X_rows, columns=FEATURE_COLS)

    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )
    pipe.fit(X, y)
    coefs = pipe.named_steps["ridge"].coef_

    ranked = sorted(
        zip(FEATURE_COLS, coefs),
        key=lambda pair: abs(float(pair[1])),
        reverse=True,
    )
    return [
        {
            "feature": name,
            "standardized_coefficient": round(float(val), 4),
            "direction": "increases_forecast" if val > 0 else "decreases_forecast",
        }
        for name, val in ranked
    ]


def explain_account_cost_forecasts(
    daily_cost_df: pd.DataFrame,
    forecast_metrics_report: dict[str, Any],
) -> list[dict[str, Any]]:
    """Generate human-readable forecast explanations for every account."""
    explanations: list[dict[str, Any]] = []
    for account_id, info in sorted(forecast_metrics_report.get("accounts", {}).items()):
        acct_df = daily_cost_df[daily_cost_df["account_id"] == account_id].sort_values("date")
        recent_30 = acct_df["total_cost_usd"].dropna().tail(30)
        recent_30_sum = float(recent_30.sum()) if not recent_30.empty else 0.0
        proj_30_sum = float(info["forecast_30d_total_usd"])
        delta_pct = (
            round((proj_30_sum - recent_30_sum) / recent_30_sum * 100.0, 1)
            if recent_30_sum > 1e-6
            else None
        )

        feature_imp = compute_ridge_feature_importance(acct_df)
        top_drivers = feature_imp[:3]
        winner = str(info["selected_model"])
        mae = float(info["best_metrics"]["mae"])

        change_phrase = (
            f"{delta_pct:+.1f}% vs. recent 30 observed days (${recent_30_sum:.2f})"
            if delta_pct is not None
            else f"from a near-zero recent 30-day base (${recent_30_sum:.2f})"
        )
        driver_phrase = (
            ", ".join(d["feature"] for d in top_drivers) if top_drivers else "recent historical level"
        )
        narrative = (
            f"{account_id}: {winner} (holdout MAE ${mae:.4f}/day) projects "
            f"${proj_30_sum:.2f} over the next 30 days ({change_phrase}). "
            f"Top associated regression signals: {driver_phrase}. "
            "Synthetic benchmark — statistical association, not causal proof."
        )

        explanations.append(
            {
                "account_id": account_id,
                "selected_model": winner,
                "recent_30d_observed_usd": round(recent_30_sum, 4),
                "forecast_30d_total_usd": round(proj_30_sum, 4),
                "forecast_delta_pct": delta_pct,
                "holdout_mae_usd_per_day": mae,
                "top_feature_attributions": feature_imp,
                "human_explanation": narrative,
            }
        )
    return explanations