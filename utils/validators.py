"""
Input validation for FinSight.

All user-supplied inputs MUST pass through these validators before use.
Raises ValueError with descriptive messages on failure.
"""
from __future__ import annotations

import re
from typing import Tuple

from pydantic import BaseModel, field_validator, model_validator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_FILING_TYPES = frozenset(["10-K", "10-Q"])
_TICKER_RE = re.compile(r"^[A-Z]{1,5}$")
_MIN_YEAR = 1993  # EDGAR electronic filings start year
_MAX_YEAR = 2024
_MAX_YEAR_RANGE = 10
_MAX_QUERY_LEN = 500

# Basic SQL-injection / prompt-injection patterns to reject
_INJECTION_PATTERNS = re.compile(
    r"(;|--|\bDROP\b|\bINSERT\b|\bDELETE\b|\bUPDATE\b|\bEXEC\b|\bUNION\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Standalone validator functions (public API)
# ---------------------------------------------------------------------------


def validate_ticker(ticker: str) -> str:
    """Validate and normalise a stock ticker symbol.

    Args:
        ticker: Raw ticker string supplied by the user.

    Returns:
        Uppercase, stripped ticker string.

    Raises:
        ValueError: If the ticker does not match 1–5 uppercase alpha characters.
    """
    if not isinstance(ticker, str):
        raise ValueError(f"Ticker must be a string, got {type(ticker).__name__}.")
    cleaned = ticker.strip().upper()
    if not _TICKER_RE.match(cleaned):
        raise ValueError(
            f"Invalid ticker '{cleaned}'. "
            "Must be 1–5 uppercase alphabetic characters (e.g. 'AAPL', 'MSFT')."
        )
    return cleaned


def validate_year_range(start: int, end: int) -> Tuple[int, int]:
    """Validate a year range for EDGAR filing queries.

    Args:
        start: Start year (inclusive).
        end:   End year (inclusive).

    Returns:
        ``(start, end)`` tuple if valid.

    Raises:
        ValueError: On out-of-bounds years, inverted range, or range > 10 years.
    """
    for label, yr in (("start", start), ("end", end)):
        if not isinstance(yr, int):
            raise ValueError(f"{label} year must be an integer, got {type(yr).__name__}.")
        if yr < _MIN_YEAR or yr > _MAX_YEAR:
            raise ValueError(
                f"{label.capitalize()} year {yr} is out of the supported range "
                f"{_MIN_YEAR}–{_MAX_YEAR}."
            )
    if start > end:
        raise ValueError(
            f"start year ({start}) must be ≤ end year ({end})."
        )
    if end - start > _MAX_YEAR_RANGE:
        raise ValueError(
            f"Year range ({end - start} years) exceeds the maximum of {_MAX_YEAR_RANGE} years."
        )
    return start, end


def validate_query(query: str) -> str:
    """Sanitise a free-text user query.

    Args:
        query: Raw query string.

    Returns:
        Stripped query string.

    Raises:
        ValueError: If empty, too long, or containing injection patterns.
    """
    if not isinstance(query, str):
        raise ValueError(f"Query must be a string, got {type(query).__name__}.")
    stripped = query.strip()
    if not stripped:
        raise ValueError("Query must not be empty.")
    if len(stripped) > _MAX_QUERY_LEN:
        raise ValueError(
            f"Query length ({len(stripped)} chars) exceeds the maximum of {_MAX_QUERY_LEN} characters."
        )
    if _INJECTION_PATTERNS.search(stripped):
        raise ValueError(
            "Query contains disallowed patterns (SQL/injection keywords or special characters)."
        )
    return stripped


def validate_filing_type(ftype: str) -> str:
    """Validate SEC filing type.

    Args:
        ftype: Filing type string (e.g. '10-K').

    Returns:
        Validated filing type string.

    Raises:
        ValueError: If not one of the supported types.
    """
    if not isinstance(ftype, str):
        raise ValueError(f"Filing type must be a string, got {type(ftype).__name__}.")
    normalised = ftype.strip().upper()
    if normalised not in _VALID_FILING_TYPES:
        raise ValueError(
            f"Unsupported filing type '{ftype}'. "
            f"Must be one of: {sorted(_VALID_FILING_TYPES)}."
        )
    return normalised


# ---------------------------------------------------------------------------
# Pydantic v2 model for composite query validation
# ---------------------------------------------------------------------------


class FilingQueryParams(BaseModel):
    """Validated parameters for a single filing query.

    Example::

        params = FilingQueryParams(
            ticker="AAPL",
            start_year=2020,
            end_year=2023,
            query="revenue growth",
            filing_type="10-K",
        )
    """

    ticker: str
    start_year: int
    end_year: int
    query: str
    filing_type: str

    @field_validator("ticker")
    @classmethod
    def _v_ticker(cls, v: str) -> str:
        return validate_ticker(v)

    @field_validator("query")
    @classmethod
    def _v_query(cls, v: str) -> str:
        return validate_query(v)

    @field_validator("filing_type")
    @classmethod
    def _v_filing_type(cls, v: str) -> str:
        return validate_filing_type(v)

    @model_validator(mode="after")
    def _v_year_range(self) -> "FilingQueryParams":
        validate_year_range(self.start_year, self.end_year)
        return self
