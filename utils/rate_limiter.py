"""
SEC EDGAR rate-limited HTTP session for FinSight.

EDGAR ToS: max 10 requests/second per IP.
This wrapper caps at 8/sec to maintain a safety margin.

Usage::

    from utils.rate_limiter import RateLimitedSession
    session = RateLimitedSession()
    response = session.get("https://data.sec.gov/submissions/CIK0000320193.json")
"""
from __future__ import annotations

import time
from typing import Any

import requests
from ratelimit import limits, sleep_and_retry
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from utils.logger import get_logger

logger = get_logger(__name__)

_CALLS_PER_SECOND = 8   # EDGAR limit is 10; stay 20% under
_PERIOD_SECONDS = 1
_MAX_RETRIES = 3
_RETRY_WAIT_MIN = 2     # seconds (2^1)
_RETRY_WAIT_MAX = 8     # seconds (2^3)


class RateLimitedSession:
    """A requests.Session wrapper that enforces EDGAR rate limits and retries.

    Features:
        - Rate-limits outbound requests to ``_CALLS_PER_SECOND`` per second.
        - Retries on transient HTTP errors (5xx, connection errors) with
          exponential back-off.
        - Injects the required ``User-Agent`` header on every request.
        - Logs every request at DEBUG level (URL + status, no secrets).

    Args:
        user_agent: SEC EDGAR User-Agent string from config. Falls back to
                    the ``SEC_USER_AGENT`` env var if not provided.
    """

    def __init__(self, user_agent: str | None = None) -> None:
        if user_agent is None:
            # Lazy import to avoid circular dependency at module level
            try:
                from config import cfg
                user_agent = cfg.sec_user_agent if cfg else "FinSight user@example.com"
            except Exception:
                user_agent = "FinSight user@example.com"

        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json",
            }
        )
        self._user_agent = user_agent

    # ------------------------------------------------------------------
    # Internal — rate-limited + retried fetch
    # ------------------------------------------------------------------

    @sleep_and_retry
    @limits(calls=_CALLS_PER_SECOND, period=_PERIOD_SECONDS)
    def _rate_limited_get(self, url: str, **kwargs: Any) -> requests.Response:
        """GET with rate-limiting applied by the ``ratelimit`` decorator."""
        return self._session.get(url, **kwargs)

    @retry(
        retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
        stop=stop_after_attempt(_MAX_RETRIES),
        wait=wait_exponential(multiplier=1, min=_RETRY_WAIT_MIN, max=_RETRY_WAIT_MAX),
        before_sleep=before_sleep_log(logger, 20),  # 20 = logging.DEBUG
        reraise=True,
    )
    def _get_with_retry(self, url: str, **kwargs: Any) -> requests.Response:
        """Retry wrapper around the rate-limited GET."""
        response = self._rate_limited_get(url, **kwargs)

        # Raise on 5xx so tenacity can retry; 4xx are caller's problem
        if response.status_code >= 500:
            logger.warning(
                "EDGAR server error %d for %s — will retry.", response.status_code, url
            )
            response.raise_for_status()

        logger.debug("GET %s → %d", url, response.status_code)
        return response

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        """Perform a rate-limited, retried GET request.

        Args:
            url:    Target URL.
            **kwargs: Passed through to ``requests.Session.get``.

        Returns:
            :class:`requests.Response` object.

        Raises:
            requests.HTTPError: On non-retryable HTTP errors.
            requests.ConnectionError: After all retries exhausted.
        """
        return self._get_with_retry(url, **kwargs)

    def close(self) -> None:
        """Release underlying session resources."""
        self._session.close()

    def __enter__(self) -> "RateLimitedSession":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
