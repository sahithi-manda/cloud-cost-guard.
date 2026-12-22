"""Interpretable severity classification thresholds (Sprint 8)."""

from __future__ import annotations

from typing import Final

# Documented risk score cutoffs on a 0..100 scale
THRESHOLD_MEDIUM: Final[float] = 25.0
THRESHOLD_HIGH: Final[float] = 50.0
THRESHOLD_CRITICAL: Final[float] = 75.0


def classify_severity(risk_score: float) -> str:
    """Map a normalized ``[0, 100]`` risk score to Low/Medium/High/Critical.

    Raises:
        ValueError: If ``risk_score`` is outside ``[0, 100]``.
    """
    if not (0.0 <= risk_score <= 100.0):
        raise ValueError(f"risk_score must be in [0, 100], got {risk_score}.")

    if risk_score >= THRESHOLD_CRITICAL:
        return "Critical"
    if risk_score >= THRESHOLD_HIGH:
        return "High"
    if risk_score >= THRESHOLD_MEDIUM:
        return "Medium"
    return "Low"