"""
utils/edgar_client.py — SEC EDGAR REST API wrapper for FinSight.

All HTTP requests are rate-limited to 8 req/sec via RateLimitedSession.
Only official SEC.gov domains are contacted; redirects to other domains
are rejected.

Security rules enforced here:
- Tickers validated via validators.validate_ticker() before any network call.
- Filing downloads capped at 50 MB.
- Cache files written with mode 0o600 (owner read/write only).
- No filing text is ever logged — only metadata.
"""
from __future__ import annotations

import json
import os
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests

from utils.logger import get_logger
from utils.rate_limiter import RateLimitedSession
from utils.validators import validate_ticker, validate_filing_type, validate_year_range

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SEC_BASE = "https://data.sec.gov"
_SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_ALLOWED_DOMAINS = {"sec.gov", "www.sec.gov", "data.sec.gov", "efts.sec.gov"}
_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB hard cap


def _assert_sec_domain(url: str) -> None:
    """Raise ValueError if *url* does not point to an official SEC domain."""
    host = urlparse(url).hostname or ""
    if host not in _ALLOWED_DOMAINS:
        raise ValueError(
            f"Security: refusing request to non-SEC domain '{host}'. "
            f"Only {_ALLOWED_DOMAINS} are permitted."
        )


class EDGARClient:
    """Wrapper around the SEC EDGAR data APIs.

    Args:
        session: Optional pre-built :class:`RateLimitedSession`.
        cache_dir: Directory for local caches. Defaults to ``data/cache``.
        cache_ttl_hours: How long cached files are considered fresh.
        max_filings: Maximum filings returned per session.
    """

    def __init__(
        self,
        session: Optional[RateLimitedSession] = None,
        cache_dir: Optional[Path] = None,
        cache_ttl_hours: int = 24,
        max_filings: int = 10,
    ) -> None:
        # Pull defaults from config when available
        try:
            from config import cfg
            if cfg is not None:
                cache_ttl_hours = cfg.cache_ttl_hours
                max_filings = cfg.max_filings_per_session
                _cache_root = cfg.cache_dir
            else:
                _cache_root = Path("data/cache")
        except Exception:
            _cache_root = Path("data/cache")

        self._session = session or RateLimitedSession()
        self._cache_dir: Path = cache_dir or _cache_root
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_ttl_seconds = cache_ttl_hours * 3600
        self._max_filings = max_filings

        # In-memory ticker→CIK map (populated lazily)
        self._ticker_map: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cache_path(self, filename: str) -> Path:
        return self._cache_dir / filename

    def _is_fresh(self, path: Path) -> bool:
        """Return True if *path* exists and is younger than the TTL."""
        if not path.exists():
            return False
        age = time.time() - path.stat().st_mtime
        return age < self._cache_ttl_seconds

    def _write_cache(self, path: Path, content: bytes | str) -> None:
        """Write *content* to *path* with restrictive permissions (0o600)."""
        data = content if isinstance(content, bytes) else content.encode()
        path.write_bytes(data)
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)  # 0o600
        except Exception:
            pass  # Windows may not support POSIX chmod — non-fatal

    def _get(self, url: str, **kwargs) -> requests.Response:
        """GET *url* after asserting it targets an allowed SEC domain."""
        _assert_sec_domain(url)
        return self._session.get(url, **kwargs)

    # ------------------------------------------------------------------
    # Ticker → CIK resolution
    # ------------------------------------------------------------------

    def _load_ticker_map(self) -> dict[str, str]:
        """Return ticker→CIK mapping, using a local cache when fresh."""
        tickers_file = self._cache_path("tickers.json")

        if self._is_fresh(tickers_file):
            logger.debug("Loading ticker map from cache: %s", tickers_file)
            raw = json.loads(tickers_file.read_text(encoding="utf-8"))
        else:
            logger.debug("Fetching fresh ticker map from SEC: %s", _TICKERS_URL)
            resp = self._get(_TICKERS_URL, timeout=30)
            resp.raise_for_status()
            raw = resp.json()
            self._write_cache(tickers_file, resp.text)
            logger.debug(
                "Ticker map cached: %s (%d bytes)", tickers_file, len(resp.content)
            )

        # SEC format: {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "..."}, ...}
        mapping: dict[str, str] = {}
        for entry in raw.values():
            t = str(entry.get("ticker", "")).upper().strip()
            c = str(entry.get("cik_str", "")).strip()
            if t and c:
                mapping[t] = c.zfill(10)
        return mapping

    def resolve_cik(self, ticker: str) -> str:
        """Resolve a stock ticker to a zero-padded 10-digit CIK.

        Uses the SEC company_tickers.json file (cached locally for TTL hours).

        Args:
            ticker: Stock ticker (e.g. ``'AAPL'``). Validated before use.

        Returns:
            10-digit zero-padded CIK string (e.g. ``'0000320193'``).

        Raises:
            ValueError: If the ticker is invalid or not found in EDGAR.
        """
        ticker = validate_ticker(ticker)

        if not self._ticker_map:
            self._ticker_map = self._load_ticker_map()

        cik = self._ticker_map.get(ticker)
        if not cik:
            raise ValueError(
                f"Ticker '{ticker}' not found in SEC EDGAR. "
                "Verify the ticker symbol and that the company files with the SEC."
            )

        logger.debug("Resolved %s → CIK %s", ticker, cik)
        return cik

    # ------------------------------------------------------------------
    # Filing index
    # ------------------------------------------------------------------

    def get_filing_index(
        self,
        cik: str,
        filing_type: str,
        start_year: int,
        end_year: int,
    ) -> list[dict]:
        """Return metadata for filings of *filing_type* within the year range.

        Args:
            cik: 10-digit zero-padded CIK.
            filing_type: ``'10-K'`` or ``'10-Q'``.
            start_year: Inclusive start year (1993–2024).
            end_year:   Inclusive end year (1993–2024).

        Returns:
            List of filing dicts, each with keys:
            ``accession_number, filing_date, form_type,
            primary_doc_url, year, quarter``.
            Capped at ``MAX_FILINGS_PER_SESSION``.
        """
        filing_type = validate_filing_type(filing_type)
        start_year, end_year = validate_year_range(start_year, end_year)

        url = f"{_SEC_BASE}/submissions/CIK{cik}.json"
        logger.debug("Fetching submission index for CIK %s", cik)

        resp = self._get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        filings_raw = data.get("filings", {}).get("recent", {})
        if not filings_raw:
            logger.warning("No recent filings data for CIK %s", cik)
            return []

        # Zip parallel arrays into records
        forms = filings_raw.get("form", [])
        dates = filings_raw.get("filingDate", [])
        accessions = filings_raw.get("accessionNumber", [])
        primary_docs = filings_raw.get("primaryDocument", [])

        results: list[dict] = []
        for form, date_str, accession, primary_doc in zip(
            forms, dates, accessions, primary_docs
        ):
            if form != filing_type:
                continue
            try:
                filing_date = datetime.strptime(date_str, "%Y-%m-%d").replace(
                    tzinfo=timezone.utc
                )
            except ValueError:
                continue

            year = filing_date.year
            if not (start_year <= year <= end_year):
                continue

            # Normalise accession number: strip dashes for URL building
            acc_nodash = accession.replace("-", "")
            # Primary document URL
            primary_url = (
                f"{_SEC_ARCHIVES}/{cik.lstrip('0')}/{acc_nodash}/{primary_doc}"
            )

            quarter = (filing_date.month - 1) // 3 + 1
            results.append(
                {
                    "accession_number": accession,
                    "filing_date": date_str,
                    "form_type": form,
                    "primary_doc_url": primary_url,
                    "primary_doc": primary_doc,
                    "year": year,
                    "quarter": quarter,
                    "cik": cik,
                }
            )

            if len(results) >= self._max_filings:
                logger.info(
                    "Reached MAX_FILINGS_PER_SESSION cap (%d). "
                    "Remaining filings skipped.",
                    self._max_filings,
                )
                break

        logger.info(
            "Found %d %s filing(s) for CIK %s between %d–%d.",
            len(results),
            filing_type,
            cik,
            start_year,
            end_year,
        )
        return results

    # ------------------------------------------------------------------
    # Filing download
    # ------------------------------------------------------------------

    def download_filing(
        self,
        accession_number: str,
        primary_doc_url: str,
        ticker: str,
        year: int,
        cik: str = "",
    ) -> str:
        """Download a filing document, using the local cache when available.

        Args:
            accession_number: Full accession number (e.g. ``'0000320193-23-000077'``).
            primary_doc_url: Direct URL to the primary document.
            ticker: Company ticker (for cache filename).
            year: Filing year (for cache filename).
            cik: Company CIK (for URL verification — optional).

        Returns:
            Absolute path to the cached local file.

        Raises:
            ValueError: If the URL targets a non-SEC domain or file > 50 MB.
            requests.HTTPError: On non-2xx responses.
        """
        ticker = validate_ticker(ticker)
        _assert_sec_domain(primary_doc_url)

        # Determine file extension from URL
        ext = Path(primary_doc_url).suffix.lower() or ".txt"
        safe_acc = accession_number.replace("-", "_")
        cache_filename = f"{ticker}_{year}_{safe_acc}{ext}"
        cache_path = self._cache_path(cache_filename)

        if self._is_fresh(cache_path):
            logger.debug(
                "Cache hit for %s %s (%s)", ticker, year, accession_number
            )
            return str(cache_path)

        logger.info(
            "Downloading filing: ticker=%s year=%d accession=%s",
            ticker,
            year,
            accession_number,
        )

        # Stream download with size guard
        resp = self._get(primary_doc_url, timeout=60, stream=True)
        resp.raise_for_status()

        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > _MAX_DOWNLOAD_BYTES:
                raise ValueError(
                    f"Filing {accession_number} exceeds the 50 MB size limit "
                    f"({total / 1024 / 1024:.1f} MB downloaded so far). "
                    "Download aborted."
                )
            chunks.append(chunk)

        content = b"".join(chunks)
        self._write_cache(cache_path, content)

        logger.info(
            "Filing cached: ticker=%s year=%d size=%.1f KB path=%s",
            ticker,
            year,
            len(content) / 1024,
            cache_path.name,  # filename only — never log full paths with user data
        )
        return str(cache_path)

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "EDGARClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
