"""Centralized configuration management for the Cloud Cost Guard AI/ML division.

Loads optional local overrides from ``ml/.env`` without overriding existing OS or
CI/CD environment variables. Validates every setting strictly on load so bad
configuration fails fast rather than producing silent errors mid-pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from ml.config.constants import VALID_ENVIRONMENTS, VALID_LOG_LEVELS

# Resolve key project paths relative to this file:
# ml/config/settings.py -> parents[0]=ml/config, parents[1]=ml, parents[2]=repo root
ML_ROOT: Path = Path(__file__).resolve().parents[1]
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE: Path = ML_ROOT / ".env"


def _parse_bool(raw_value: str, var_name: str) -> bool:
    """Parse a boolean environment variable strictly."""
    normalized = raw_value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ValueError(
        f"Invalid boolean for {var_name}: '{raw_value}'. Use true/false."
    )


def _parse_int(raw_value: str, var_name: str) -> int:
    """Parse an integer environment variable with a clear error message."""
    try:
        return int(raw_value.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid integer for {var_name}: '{raw_value}'."
        ) from exc


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the AI/ML division."""

    environment: str
    log_level: str
    log_to_file: bool
    random_seed: int
    forecast_horizon_days: int
    default_currency: str
    api_host: str
    api_port: int

    # Resolved filesystem paths
    repo_root: Path
    ml_root: Path
    data_raw_dir: Path
    data_synthetic_dir: Path
    data_processed_dir: Path
    trained_models_dir: Path
    reports_figures_dir: Path
    reports_metrics_dir: Path
    logs_dir: Path

    @property
    def log_file_path(self) -> Path | None:
        """Return the log file path when file logging is enabled."""
        if not self.log_to_file:
            return None
        return self.logs_dir / "cloud_cost_guard_ml.log"


def validate_settings(settings: Settings) -> None:
    """Validate configuration invariants and raise ValueError on invalid values."""
    if settings.environment not in VALID_ENVIRONMENTS:
        raise ValueError(
            f"Invalid ML_ENV '{settings.environment}'. "
            f"Expected one of {VALID_ENVIRONMENTS}."
        )
    if settings.log_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"Invalid ML_LOG_LEVEL '{settings.log_level}'. "
            f"Expected one of {VALID_LOG_LEVELS}."
        )
    if settings.random_seed < 0:
        raise ValueError(
            f"ML_RANDOM_SEED must be >= 0, got {settings.random_seed}."
        )
    if settings.forecast_horizon_days <= 0:
        raise ValueError(
            "ML_FORECAST_HORIZON_DAYS must be > 0, "
            f"got {settings.forecast_horizon_days}."
        )
    if not settings.default_currency or len(settings.default_currency) != 3:
        raise ValueError(
            "ML_DEFAULT_CURRENCY must be a 3-letter ISO currency code "
            f"(e.g., 'USD'), got '{settings.default_currency}'."
        )
    if not (1 <= settings.api_port <= 65535):
        raise ValueError(
            f"ML_API_PORT must be between 1 and 65535, got {settings.api_port}."
        )


def load_settings(
    env_file: Path | None = DEFAULT_ENV_FILE,
    base_ml_dir: Path | None = None,
) -> Settings:
    """Load, build, and validate a Settings object.

    Args:
        env_file: Optional path to a ``.env`` file. Real environment variables
            always take precedence over values in the file (``override=False``).
        base_ml_dir: Optional override for the ``ml/`` root path (useful in tests).

    Returns:
        Validated immutable ``Settings`` instance.
    """
    if env_file is not None and env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)

    ml_root = Path(base_ml_dir).resolve() if base_ml_dir is not None else ML_ROOT
    repo_root = ml_root.parent

    settings = Settings(
        environment=os.getenv("ML_ENV", "development").strip().lower(),
        log_level=os.getenv("ML_LOG_LEVEL", "INFO").strip().upper(),
        log_to_file=_parse_bool(os.getenv("ML_LOG_TO_FILE", "false"), "ML_LOG_TO_FILE"),
        random_seed=_parse_int(os.getenv("ML_RANDOM_SEED", "42"), "ML_RANDOM_SEED"),
        forecast_horizon_days=_parse_int(
            os.getenv("ML_FORECAST_HORIZON_DAYS", "30"),
            "ML_FORECAST_HORIZON_DAYS",
        ),
        default_currency=os.getenv("ML_DEFAULT_CURRENCY", "USD").strip().upper(),
        api_host=os.getenv("ML_API_HOST", "127.0.0.1").strip(),
        api_port=_parse_int(os.getenv("ML_API_PORT", "8001"), "ML_API_PORT"),
        repo_root=repo_root,
        ml_root=ml_root,
        data_raw_dir=ml_root / "data" / "raw",
        data_synthetic_dir=ml_root / "data" / "synthetic",
        data_processed_dir=ml_root / "data" / "processed",
        trained_models_dir=ml_root / "trained_models",
        reports_figures_dir=ml_root / "reports" / "figures",
        reports_metrics_dir=ml_root / "reports" / "metrics",
        logs_dir=ml_root / "logs",
    )

    validate_settings(settings)
    return settings


def ensure_directories(settings: Settings) -> None:
    """Create all standard ML directories if they do not already exist."""
    directories = (
        settings.data_raw_dir,
        settings.data_synthetic_dir,
        settings.data_processed_dir,
        settings.trained_models_dir,
        settings.reports_figures_dir,
        settings.reports_metrics_dir,
    )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    if settings.log_to_file:
        settings.logs_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    """Run a Sprint 0 configuration & logging smoke check."""
    from ml.utils.logger import get_logger

    settings = load_settings()
    ensure_directories(settings)
    logger = get_logger(
        name="ml.config.settings",
        level=settings.log_level,
        log_file=settings.log_file_path,
    )
    logger.info("Cloud Cost Guard AI/ML configuration loaded successfully.")
    logger.info("Environment: %s | Log level: %s", settings.environment, settings.log_level)
    logger.info(
        "Random seed: %d | Forecast horizon: %d days",
        settings.random_seed,
        settings.forecast_horizon_days,
    )
    logger.info(
        "Currency: %s | API bind: %s:%d",
        settings.default_currency,
        settings.api_host,
        settings.api_port,
    )
    logger.info("ML root: %s", settings.ml_root)
    logger.info("Synthetic data dir: %s", settings.data_synthetic_dir)


if __name__ == "__main__":
    main()