"""
Centralised logging for FinSight.

Usage:
    from utils.logger import get_logger
    logger = get_logger(__name__)

Security contract:
    - Never log API keys or bearer tokens.
    - Never log raw user queries that may contain PII.
    - Never log full filing text content.
"""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOGS_DIR = Path(__file__).parent.parent / "logs"
_LOGS_DIR.mkdir(parents=True, exist_ok=True)

_LOG_FILE = _LOGS_DIR / "finsight.log"
_LOG_FORMAT = "[%(asctime)s] [%(levelname)-8s] [%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Resolve log level from environment (config.py may not be initialised yet)
_LOG_LEVEL_STR = os.environ.get("LOG_LEVEL", "INFO").upper()
_LOG_LEVEL = getattr(logging, _LOG_LEVEL_STR, logging.INFO)

_root_configured = False


def _configure_root() -> None:
    """Configure the root logger exactly once."""
    global _root_configured
    if _root_configured:
        return

    root = logging.getLogger("finsight")
    root.setLevel(logging.DEBUG)  # handlers filter individually

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # --- File handler: DEBUG+ with rotation ---
    file_handler = RotatingFileHandler(
        _LOG_FILE,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # --- Console handler: WARNING+ (production default) ---
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING if _LOG_LEVEL >= logging.WARNING else _LOG_LEVEL)
    console_handler.setFormatter(formatter)

    root.addHandler(file_handler)
    root.addHandler(console_handler)
    root.propagate = False

    _root_configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'finsight' namespace.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A configured :class:`logging.Logger` instance.
    """
    _configure_root()
    # Namespace all loggers under 'finsight' for easy filtering
    if not name.startswith("finsight"):
        name = f"finsight.{name}"
    return logging.getLogger(name)
