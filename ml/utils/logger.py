"""Centralized logging utility for the Cloud Cost Guard AI/ML division."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from ml.config.constants import VALID_LOG_LEVELS

LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: str = "INFO",
    log_file: Path | None = None,
) -> logging.Logger:
    """Create or retrieve a configured logger without adding duplicate handlers.

    Args:
        name: Logical logger name (typically ``__name__``).
        level: Logging level name (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Optional file path to also write log records to. Parent
            directories are created automatically when specified.

    Returns:
        Configured ``logging.Logger`` instance.

    Raises:
        ValueError: If ``name`` is blank or ``level`` is unsupported.
    """
    if not name or not name.strip():
        raise ValueError("Logger name must be a non-empty string.")

    normalized_level = level.strip().upper()
    if normalized_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"Unsupported log level '{level}'. Expected one of {VALID_LOG_LEVELS}."
        )

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, normalized_level))
    logger.propagate = False

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    # FileHandler is a subclass of StreamHandler, so exclude it explicitly
    has_console_handler = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    )
    if not has_console_handler:
        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        resolved_path = Path(log_file).resolve()
        has_file_handler = any(
            isinstance(h, logging.FileHandler)
            and Path(h.baseFilename).resolve() == resolved_path
            for h in logger.handlers
        )
        if not has_file_handler:
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(resolved_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger