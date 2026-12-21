"""Sprint 0 smoke tests for environment, structure, config, constants, and logging."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from ml.config.constants import (
    METRIC_TYPE_ADDITIVE,
    METRIC_TYPE_GAUGE,
    SERVICE_DATA_TRANSFER,
    SERVICE_EC2,
    SERVICE_LAMBDA,
    SERVICE_METADATA,
    SERVICE_S3,
    SEVERITY_LEVELS,
    SUPPORTED_SERVICES,
    VALID_FREE_TIER_TYPES,
    VALID_METRIC_TYPES,
)
from ml.config.settings import ML_ROOT, ensure_directories, load_settings
from ml.utils.logger import get_logger


def test_python_version_is_supported() -> None:
    """Verify Python 3.11+ is active inside the virtual environment."""
    assert sys.version_info >= (3, 11), (
        f"Python 3.11+ is recommended, but found {sys.version}."
    )


def test_required_ml_structure_exists() -> None:
    """Verify core Sprint 0 directories and files exist inside ml/."""
    required_paths = [
        ML_ROOT / "__init__.py",
        ML_ROOT / ".env.example",
        ML_ROOT / ".gitignore",
        ML_ROOT / "requirements.txt",
        ML_ROOT / "README.md",
        ML_ROOT / "config" / "__init__.py",
        ML_ROOT / "config" / "constants.py",
        ML_ROOT / "config" / "settings.py",
        ML_ROOT / "utils" / "__init__.py",
        ML_ROOT / "utils" / "logger.py",
        ML_ROOT / "data" / "raw",
        ML_ROOT / "data" / "synthetic",
        ML_ROOT / "data" / "processed",
        ML_ROOT / "trained_models",
        ML_ROOT / "reports" / "figures",
        ML_ROOT / "reports" / "metrics",
        ML_ROOT / "tests" / "__init__.py",
    ]
    missing = [str(p) for p in required_paths if not p.exists()]
    assert not missing, f"Missing required Sprint 0 paths: {missing}"


def test_load_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default Settings load properly when env vars are unset."""
    for key in (
        "ML_ENV",
        "ML_LOG_LEVEL",
        "ML_LOG_TO_FILE",
        "ML_RANDOM_SEED",
        "ML_FORECAST_HORIZON_DAYS",
        "ML_DEFAULT_CURRENCY",
        "ML_API_HOST",
        "ML_API_PORT",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings(env_file=None)
    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.log_to_file is False
    assert settings.random_seed == 42
    assert settings.forecast_horizon_days == 30
    assert settings.default_currency == "USD"
    assert settings.api_port == 8001
    assert settings.ml_root == ML_ROOT
    assert settings.log_file_path is None


def test_load_settings_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify environment variables override values inside an .env file."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "ML_ENV=testing\nML_LOG_LEVEL=WARNING\nML_RANDOM_SEED=7\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ML_LOG_LEVEL", "debug")
    monkeypatch.setenv("ML_LOG_TO_FILE", "true")

    settings = load_settings(env_file=env_file, base_ml_dir=tmp_path / "ml")
    expected_log = (tmp_path / "ml" / "logs" / "cloud_cost_guard_ml.log").resolve()

    assert settings.environment == "testing"
    assert settings.log_level == "DEBUG"  # OS env beats .env file
    assert settings.log_to_file is True
    assert settings.random_seed == 7
    assert settings.log_file_path is not None
    assert settings.log_file_path.resolve() == expected_log


@pytest.mark.parametrize(
    ("env_key", "bad_value"),
    [
        ("ML_ENV", "staging_unknown"),
        ("ML_LOG_LEVEL", "LOUD"),
        ("ML_LOG_TO_FILE", "maybe"),
        ("ML_RANDOM_SEED", "-1"),
        ("ML_RANDOM_SEED", "abc"),
        ("ML_FORECAST_HORIZON_DAYS", "0"),
        ("ML_DEFAULT_CURRENCY", "US"),
        ("ML_API_PORT", "70000"),
    ],
)
def test_load_settings_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
    env_key: str,
    bad_value: str,
) -> None:
    """Verify invalid configuration values raise ValueError immediately."""
    monkeypatch.setenv(env_key, bad_value)
    with pytest.raises(ValueError):
        load_settings(env_file=None)


def test_ensure_directories_creates_expected_folders(tmp_path: Path) -> None:
    """Verify ensure_directories creates every configured directory safely."""
    settings = load_settings(env_file=None, base_ml_dir=tmp_path / "ml")
    ensure_directories(settings)
    ensure_directories(settings)  # idempotent second call

    assert settings.data_raw_dir.is_dir()
    assert settings.data_synthetic_dir.is_dir()
    assert settings.data_processed_dir.is_dir()
    assert settings.trained_models_dir.is_dir()
    assert settings.reports_figures_dir.is_dir()
    assert settings.reports_metrics_dir.is_dir()


def test_domain_constants_integrity() -> None:
    """Verify supported services, units, metric types, and severity tiers."""
    assert set(SUPPORTED_SERVICES) == {
        SERVICE_EC2,
        SERVICE_S3,
        SERVICE_LAMBDA,
        SERVICE_DATA_TRANSFER,
    }
    for service, meta in SERVICE_METADATA.items():
        assert meta["usage_unit"].strip(), f"{service} is missing usage_unit"
        assert meta["metric_type"] in VALID_METRIC_TYPES

    assert SERVICE_METADATA[SERVICE_S3]["metric_type"] == METRIC_TYPE_GAUGE
    assert SERVICE_METADATA[SERVICE_EC2]["metric_type"] == METRIC_TYPE_ADDITIVE
    assert SEVERITY_LEVELS == ("Low", "Medium", "High", "Critical")
    assert "none" in VALID_FREE_TIER_TYPES


def test_logger_avoids_duplicate_handlers_and_writes_file(tmp_path: Path) -> None:
    """Verify get_logger prevents duplicate handlers and writes UTF-8 log files."""
    logger_name = "test.cloud_cost_guard.sprint0"
    log_file = tmp_path / "logs" / "smoke.log"

    logger_a = get_logger(logger_name, level="INFO", log_file=log_file)
    logger_b = get_logger(logger_name, level="INFO", log_file=log_file)

    try:
        assert logger_a is logger_b
        assert len(logger_b.handlers) == 2  # 1 console + 1 file handler

        logger_b.info("Sprint 0 logger smoke message")
        for handler in logger_b.handlers:
            handler.flush()

        content = log_file.read_text(encoding="utf-8")
        assert "Sprint 0 logger smoke message" in content
    finally:
        # Close handlers cleanly so Windows releases the temp file lock
        for handler in list(logger_b.handlers):
            handler.close()
            logger_b.removeHandler(handler)


@pytest.mark.parametrize(
    ("name", "level"),
    [
        ("", "INFO"),
        ("   ", "INFO"),
        ("valid.name", "TRACE"),
    ],
)
def test_logger_rejects_invalid_arguments(name: str, level: str) -> None:
    """Verify get_logger raises ValueError on blank names or invalid levels."""
    with pytest.raises(ValueError):
        get_logger(name=name, level=level)