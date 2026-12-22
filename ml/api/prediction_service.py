"""Service adapter translating API payloads to the Sprint 11 inference pipeline."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ml.api.schemas import MLRequestPayload
from ml.config.settings import load_settings
from ml.pipelines.prediction_pipeline import run_inference_pipeline
from ml.utils.logger import get_logger
from ml.utils.model_utils import MANIFEST_FILENAME

logger = get_logger("ml.api.prediction_service")


def get_model_status() -> dict[str, str]:
    """Return active ML model version and runtime environment without throwing."""
    settings = load_settings()
    manifest_path = settings.trained_models_dir / MANIFEST_FILENAME
    version = "default_unpersisted"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            version = str(manifest.get("latest_version", "unknown"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read model manifest: %s", exc)
            version = "manifest_unreadable"

    return {
        "status": "ok",
        "model_version": version,
        "environment": settings.environment,
    }


def execute_intelligence_request(payload: MLRequestPayload) -> dict[str, Any]:
    """Convert validated Pydantic request into DataFrames and run inference."""
    settings = load_settings()
    usage_df = pd.DataFrame([r.model_dump() for r in payload.usage_records])
    ent_df = pd.DataFrame([e.model_dump() for e in payload.entitlements])

    logger.info(
        "Running ML inference (usage_rows=%d, entitlements=%d, horizon=%d).",
        len(usage_df),
        len(ent_df),
        payload.horizon_days,
    )
    return run_inference_pipeline(
        usage_df=usage_df,
        entitlements_df=ent_df,
        models_dir=settings.trained_models_dir,
        horizon_days=payload.horizon_days,
        account_budgets_usd=payload.account_budgets_usd,
        random_seed=settings.random_seed,
    )