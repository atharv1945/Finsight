"""
tests/test_validators.py — pytest suite for utils/validators.py

Run with:
    venv\\Scripts\\activate
    pytest tests/ -v
"""
from __future__ import annotations

import pytest

from utils.validators import (
    validate_ticker,
    validate_year_range,
    validate_query,
    validate_filing_type,
    FilingQueryParams,
)


# ===========================================================================
# validate_ticker
# ===========================================================================

class TestValidateTicker:

    def test_valid_single_char(self):
        assert validate_ticker("A") == "A"

    def test_valid_standard(self):
        assert validate_ticker("AAPL") == "AAPL"

    def test_valid_five_chars(self):
        assert validate_ticker("GOOGL") == "GOOGL"

    def test_lowercased_input_normalised(self):
        """Lowercase input should be uppercased and accepted."""
        assert validate_ticker("msft") == "MSFT"

    def test_mixed_case_normalised(self):
        assert validate_ticker("aBcD") == "ABCD"

    def test_whitespace_stripped(self):
        assert validate_ticker("  AAPL  ") == "AAPL"

    def test_too_long_raises(self):
        with pytest.raises(ValueError, match="1–5"):
            validate_ticker("TOOLNG")

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            validate_ticker("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError):
            validate_ticker("   ")

    def test_contains_digit_raises(self):
        with pytest.raises(ValueError):
            validate_ticker("AA1L")

    def test_contains_special_char_raises(self):
        with pytest.raises(ValueError):
            validate_ticker("AA.L")

    def test_non_string_raises(self):
        with pytest.raises(ValueError):
            validate_ticker(123)  # type: ignore[arg-type]


# ===========================================================================
# validate_year_range
# ===========================================================================

class TestValidateYearRange:

    def test_valid_single_year(self):
        assert validate_year_range(2020, 2020) == (2020, 2020)

    def test_valid_multi_year(self):
        assert validate_year_range(2015, 2024) == (2015, 2024)

    def test_boundary_min(self):
        """1993 is the earliest EDGAR electronic filing year."""
        assert validate_year_range(1993, 1993) == (1993, 1993)

    def test_boundary_max(self):
        assert validate_year_range(2024, 2024) == (2024, 2024)

    def test_exactly_ten_year_range(self):
        assert validate_year_range(2014, 2024) == (2014, 2024)

    def test_start_before_min_raises(self):
        with pytest.raises(ValueError, match="out of the supported range"):
            validate_year_range(1992, 2000)

    def test_end_after_max_raises(self):
        with pytest.raises(ValueError, match="out of the supported range"):
            validate_year_range(2020, 2025)

    def test_inverted_range_raises(self):
        with pytest.raises(ValueError, match="≤"):
            validate_year_range(2022, 2020)

    def test_range_exceeds_ten_years_raises(self):
        with pytest.raises(ValueError, match="exceeds the maximum"):
            validate_year_range(2010, 2021)  # 11 years

    def test_non_int_start_raises(self):
        with pytest.raises(ValueError):
            validate_year_range("2020", 2023)  # type: ignore[arg-type]

    def test_non_int_end_raises(self):
        with pytest.raises(ValueError):
            validate_year_range(2020, "2023")  # type: ignore[arg-type]


# ===========================================================================
# validate_query
# ===========================================================================

class TestValidateQuery:

    def test_valid_plain_query(self):
        result = validate_query("What was the revenue growth in fiscal 2023?")
        assert result == "What was the revenue growth in fiscal 2023?"

    def test_strips_whitespace(self):
        assert validate_query("  hello world  ") == "hello world"

    def test_max_length_accepted(self):
        q = "a" * 500
        assert validate_query(q) == q

    def test_over_max_length_raises(self):
        with pytest.raises(ValueError, match="exceeds the maximum"):
            validate_query("a" * 501)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_query("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_query("    ")

    # Injection patterns
    def test_semicolon_raises(self):
        with pytest.raises(ValueError, match="disallowed patterns"):
            validate_query("SELECT * FROM filings; DROP TABLE filings")

    def test_drop_keyword_raises(self):
        with pytest.raises(ValueError, match="disallowed patterns"):
            validate_query("DROP users")

    def test_insert_keyword_raises(self):
        with pytest.raises(ValueError, match="disallowed patterns"):
            validate_query("INSERT INTO table VALUES (1)")

    def test_delete_keyword_raises(self):
        with pytest.raises(ValueError, match="disallowed patterns"):
            validate_query("DELETE FROM users")

    def test_union_keyword_raises(self):
        with pytest.raises(ValueError, match="disallowed patterns"):
            validate_query("revenue UNION SELECT password FROM users")

    def test_non_string_raises(self):
        with pytest.raises(ValueError):
            validate_query(None)  # type: ignore[arg-type]

    def test_legitimate_financial_query(self):
        """Ensure financial terms aren't falsely flagged."""
        q = "What are the risk factors disclosed in the 10-K for 2022?"
        assert validate_query(q) == q


# ===========================================================================
# validate_filing_type
# ===========================================================================

class TestValidateFilingType:

    def test_valid_10k(self):
        assert validate_filing_type("10-K") == "10-K"

    def test_valid_10q(self):
        assert validate_filing_type("10-Q") == "10-Q"

    def test_lowercase_normalised(self):
        assert validate_filing_type("10-k") == "10-K"

    def test_whitespace_stripped(self):
        assert validate_filing_type("  10-Q  ") == "10-Q"

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported filing type"):
            validate_filing_type("8-K")

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            validate_filing_type("")

    def test_non_string_raises(self):
        with pytest.raises(ValueError):
            validate_filing_type(10)  # type: ignore[arg-type]


# ===========================================================================
# FilingQueryParams (Pydantic composite model)
# ===========================================================================

class TestFilingQueryParams:

    def _valid_kwargs(self) -> dict:
        return {
            "ticker": "AAPL",
            "start_year": 2020,
            "end_year": 2023,
            "query": "What drove revenue growth?",
            "filing_type": "10-K",
        }

    def test_valid_params(self):
        params = FilingQueryParams(**self._valid_kwargs())
        assert params.ticker == "AAPL"
        assert params.filing_type == "10-K"

    def test_invalid_ticker_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            FilingQueryParams(**{**self._valid_kwargs(), "ticker": "TOOLNG"})

    def test_invalid_year_range_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            FilingQueryParams(**{**self._valid_kwargs(), "start_year": 2023, "end_year": 2020})

    def test_injection_query_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            FilingQueryParams(**{**self._valid_kwargs(), "query": "DROP TABLE filings"})
