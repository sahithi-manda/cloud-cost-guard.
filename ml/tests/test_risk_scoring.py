"""Sprint 8 tests for risk scoring weights, bounds, and severity thresholds."""

from __future__ import annotations

import pytest

from ml.risk_scoring.risk_calculator import compute_risk_score
from ml.risk_scoring.severity_classifier import classify_severity


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, "Low"),
        (24.99, "Low"),
        (25.0, "Medium"),
        (49.99, "Medium"),
        (50.0, "High"),
        (74.99, "High"),
        (75.0, "Critical"),
        (100.0, "Critical"),
    ],
)
def test_classify_severity_boundaries(score: float, expected: str) -> None:
    assert classify_severity(score) == expected


@pytest.mark.parametrize("bad_score", [-0.1, 100.1])
def test_classify_severity_rejects_out_of_range(bad_score: float) -> None:
    with pytest.raises(ValueError):
        classify_severity(bad_score)


def test_compute_risk_score_renormalizes_when_quota_not_applicable() -> None:
    score, weights = compute_risk_score(
        quota_comp=None,
        anomaly_comp=1.0,
        financial_comp=1.0,
        uncertainty_comp=1.0,
    )
    assert "quota" not in weights
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert score == pytest.approx(100.0, abs=0.1)


def test_compute_risk_score_zero_components_gives_low() -> None:
    score, _ = compute_risk_score(0.0, 0.0, 0.0, 0.0)
    assert score == 0.0
    assert classify_severity(score) == "Low"