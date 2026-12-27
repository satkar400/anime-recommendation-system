"""Logging configuration for the AniRec service.

Configures structured console logging by default and optional file logging.
`LOG_LEVEL` controls verbosity (default: INFO).
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

_LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | %(name)s | %(module)s:%(funcName)s:%(lineno)d | %(message)s"
)
_CONFIGURED = False


def _resolve_log_level(level_name: str | None) -> int:
    """Return a valid logging level, falling back to INFO for unknown values."""
    name = (level_name or "INFO").upper().strip()
    return getattr(logging, name, logging.INFO)


def configure_logging() -> logging.Logger:
    """Configure root/app logging once.

    Environment variables:
    - LOG_LEVEL: DEBUG/INFO/WARNING/ERROR (default INFO)
    - LOG_TO_FILE: true/false to also write logs under logs/ (default false)
    - LOG_DIR: optional base directory for file logs
    """
    global _CONFIGURED
    logger = logging.getLogger("anirec")
    if _CONFIGURED:
        return logger

    level = _resolve_log_level(os.getenv("LOG_LEVEL"))
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if os.getenv("LOG_TO_FILE", "false").lower() in {"1", "true", "yes", "on"}:
        log_dir = Path(os.getenv("LOG_DIR", Path.cwd() / "logs"))
        day_dir = log_dir / datetime.now().strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        log_file = day_dir / f"{datetime.now().strftime('%H-%M-%S')}.log"
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(level=level, format=_LOG_FORMAT, handlers=handlers, force=True)
    logger.setLevel(level)
    logging.getLogger("uvicorn").setLevel(level)
    logging.getLogger("uvicorn.error").setLevel(level)
    logging.getLogger("uvicorn.access").setLevel(level)

    _CONFIGURED = True
    logger.debug("logging_configured level=%s handlers=%s", logging.getLevelName(level), len(handlers))
    return logger


# Backward-compatible module-level logger used across the codebase.
logger = configure_logging()
