"""
Centralised configuration for FinSight.

ALL secret and environment loading is done here.
No other module should import os.environ directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env file from project root (silently succeeds if absent in production)
_PROJECT_ROOT = Path(__file__).parent
load_dotenv(_PROJECT_ROOT / ".env")


def _require(key: str) -> str:
    """Return env var *key* or raise a clear ConfigurationError."""
    value = os.environ.get(key, "").strip()
    if not value:
        raise EnvironmentError(
            f"[FinSight] Required environment variable '{key}' is missing or empty.\n"
            f"Copy .env.example → .env and fill in the value."
        )
    return value


def _optional(key: str, default: str) -> str:
    """Return env var *key* with a fallback *default*."""
    return os.environ.get(key, "").strip() or default


@dataclass(frozen=True)
class Config:
    """Typed, immutable application configuration.

    Attributes are read-only after initialisation to prevent accidental
    mutation across modules.
    """

    # --- Required ---
    openai_api_key: str
    sec_user_agent: str  # "FirstName LastName email@example.com" — EDGAR ToS

    # --- Optional (with defaults) ---
    log_level: str = field(default="INFO")
    max_filings_per_session: int = field(default=10)
    cache_ttl_hours: int = field(default=24)

    # --- Derived paths (not from env) ---
    project_root: Path = field(default_factory=lambda: Path(__file__).parent)

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"


def _build_config() -> Config:
    """Construct and return the validated Config singleton."""
    openai_api_key = _require("OPENAI_API_KEY")
    sec_user_agent = _require("SEC_USER_AGENT")

    log_level = _optional("LOG_LEVEL", "INFO").upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError(
            f"[FinSight] LOG_LEVEL must be one of DEBUG/INFO/WARNING/ERROR/CRITICAL, "
            f"got: '{log_level}'"
        )

    try:
        max_filings = int(_optional("MAX_FILINGS_PER_SESSION", "10"))
    except ValueError as exc:  # CR-FIX: antipattern-config-92 raise-missing-from
        raise ValueError("[FinSight] MAX_FILINGS_PER_SESSION must be an integer.") from exc

    try:
        cache_ttl = int(_optional("CACHE_TTL_HOURS", "24"))
    except ValueError as exc:  # CR-FIX: antipattern-config-97 raise-missing-from
        raise ValueError("[FinSight] CACHE_TTL_HOURS must be an integer.") from exc

    config = Config(
        openai_api_key=openai_api_key,
        sec_user_agent=sec_user_agent,
        log_level=log_level,
        max_filings_per_session=max_filings,
        cache_ttl_hours=cache_ttl,
    )

    # Ensure data directories exist at startup
    for d in (config.indexes_dir, config.cache_dir, config.exports_dir, config.logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    return config


# Module-level singleton — import as `from config import cfg`
try:
    cfg: Config = _build_config()
except EnvironmentError:
    # Allow importing config in test/scaffold contexts without a .env file.
    # Modules that actually USE cfg will fail at runtime if keys are missing.
    import warnings
    warnings.warn(
        "[FinSight] config.cfg is not fully initialised — required env vars missing. "
        "Create a .env file from .env.example before running the application.",
        stacklevel=2,
    )
    cfg = None  # type: ignore[assignment]
