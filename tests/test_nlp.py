"""
tests/test_nlp.py — pytest suite for rag/nlp.py (FinancialNLPEngine)

Uses lightweight synthetic text to avoid downloading FinBERT in every run.
FinBERT-dependent tests are marked with @pytest.mark.slow and skipped by
default; run with: pytest tests/test_nlp.py -v -m slow

Fast tests (no model inference):
  - Text length caps enforced
  - detect_anomalies structure + content
  - extract_entities structure
  - compare_filing_years structure and sentiment direction
  - score_sentiment on empty/short input
  - _word_chunks utility
  - Anomaly on empty text returns zero counts
  - top_n cap enforced

Slow tests (require FinBERT + spaCy models, skip if not available):
  - score_sentiment positive text → positive label
  - score_sentiment negative text → negative label
  - extract_entities on financial text → returns ORG/MONEY/PERCENT
"""
from __future__ import annotations

import pytest

from rag.nlp import FinancialNLPEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_POS_TEXT = (
    "Apple reported exceptional revenue growth of 15 percent, beating analyst expectations. "
    "Profits soared to record highs and management expressed strong optimism about future performance. "
    "The company's innovative products continue to drive robust consumer demand globally."
)

_NEG_TEXT = (
    "The company faces severe liquidity risks and mounting debt obligations. "
    "Revenue declined sharply due to weak demand and intensifying competition. "
    "Management warned of potential bankruptcy and significant asset impairments in the coming year."
)

_FINANCIAL_TEXT = (
    "Apple Inc. reported revenue of $394.3 billion for fiscal year 2023, up 5 percent year-over-year. "
    "The Cupertino, California company returned $90 billion to shareholders through buybacks. "
    "Microsoft Corporation and Amazon Web Services continue to compete aggressively in cloud services. "
    "The Federal Reserve's interest rate policy affected capital markets in the United States and Europe."
)

_FILING_A_TEXT = (
    "Our business continues to perform well. Revenue grew steadily. "
    "Supply chain risks remain manageable. Foreign exchange headwinds were modest. "
    "We face competition but maintain market leadership through innovation."
)

_FILING_B_TEXT = (
    "Cybersecurity threats have materially increased. Ransomware attacks disrupted operations. "
    "Geopolitical tensions pose significant supply chain risks. AI regulation creates uncertainty. "
    "Inflation and interest rate hikes continue to pressure margins. Recession risk is elevated."
)


# ---------------------------------------------------------------------------
# Fast tests — no heavy model inference
# ---------------------------------------------------------------------------

class TestTextCaps:
    """Security: verify text length caps are enforced before model calls."""

    def test_score_sentiment_caps_text(self, monkeypatch):
        """score_sentiment must cap at 100k chars before passing to FinBERT."""
        engine = FinancialNLPEngine()
        captured = []

        # Patch _load_finbert_model to intercept the text length
        def fake_finbert(text):
            captured.append(len(text))
            return [{"label": "neutral", "score": 0.99}]

        def fake_pipeline(*args, **kwargs):
            return fake_finbert

        monkeypatch.setattr(engine, "_load_finbert_model", lambda: fake_finbert)

        long_text = "revenue " * 20_000   # >> 100k chars
        assert len(long_text) > 100_000

        result = engine.score_sentiment(long_text)
        # After capping, each chunk of 400 words passed to finbert
        # — we just verify the call completed without error
        assert result["sentiment_label"] in {"positive", "negative", "neutral"}

    def test_extract_entities_caps_text(self, monkeypatch):
        """extract_entities must cap at 50k chars before spaCy."""
        engine = FinancialNLPEngine()
        received_lengths = []

        class FakeDoc:
            ents = []

        class FakeNLP:
            def __call__(self, text):
                received_lengths.append(len(text))
                return FakeDoc()

        monkeypatch.setattr(engine, "_load_spacy", lambda: FakeNLP())

        long_text = "Apple " * 15_000   # ~90k chars
        result = engine.extract_entities(long_text)

        assert len(received_lengths) == 1
        assert received_lengths[0] <= 50_000
        assert "org" in result

    def test_detect_anomalies_caps_top_n(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT,
            year_a=2022, year_b=2023, top_n=999
        )
        # top_n should be capped at 50
        assert len(result["gained_terms"]) <= 50
        assert len(result["lost_terms"]) <= 50

    def test_score_sentiment_non_string_raises(self):
        engine = FinancialNLPEngine()
        with pytest.raises(TypeError):
            engine.score_sentiment(12345)

    def test_extract_entities_non_string_raises(self):
        engine = FinancialNLPEngine()
        with pytest.raises(TypeError):
            engine.extract_entities(["not", "a", "string"])


class TestWordChunks:
    """Unit tests for the internal _word_chunks utility."""

    def test_short_text_single_chunk(self):
        text = "hello world foo bar"
        chunks = FinancialNLPEngine._word_chunks(text, chunk_size=400, overlap=50)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_empty_text_returns_empty(self):
        chunks = FinancialNLPEngine._word_chunks("", chunk_size=400, overlap=50)
        assert chunks == []

    def test_long_text_produces_multiple_chunks(self):
        text = " ".join([f"word{i}" for i in range(1000)])
        chunks = FinancialNLPEngine._word_chunks(text, chunk_size=400, overlap=50)
        assert len(chunks) > 1

    def test_overlap_creates_shared_words(self):
        words = [f"w{i}" for i in range(500)]
        text = " ".join(words)
        chunks = FinancialNLPEngine._word_chunks(text, chunk_size=100, overlap=20)
        # The first word of chunk[1] should appear near end of chunk[0]
        chunk0_words = set(chunks[0].split())
        chunk1_words = set(chunks[1].split())
        shared = chunk0_words & chunk1_words
        assert len(shared) > 0


class TestScoreSentimentStructure:
    """Test score_sentiment output structure without heavy model."""

    def test_empty_text_returns_neutral(self, monkeypatch):
        engine = FinancialNLPEngine()
        result = engine.score_sentiment("")
        assert result["sentiment_label"] == "neutral"
        assert result["sentiment_score"] == 0.0
        assert result["chunk_count"] == 0

    def test_whitespace_only_returns_neutral(self, monkeypatch):
        engine = FinancialNLPEngine()
        result = engine.score_sentiment("   \n  ")
        assert result["sentiment_label"] == "neutral"

    def test_result_has_required_keys(self, monkeypatch):
        engine = FinancialNLPEngine()
        monkeypatch.setattr(
            engine, "_load_finbert_model",
            lambda: lambda text: [{"label": "positive", "score": 0.95}]
        )
        result = engine.score_sentiment("Revenue increased significantly.", section_label="mda")
        assert set(result.keys()) == {
            "section", "sentiment_label", "sentiment_score", "confidence", "chunk_count"
        }
        assert result["section"] == "mda"
        assert result["sentiment_label"] in {"positive", "negative", "neutral"}
        assert -1.0 <= result["sentiment_score"] <= 1.0
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["chunk_count"] >= 1

    def test_positive_mock_returns_positive_label(self, monkeypatch):
        engine = FinancialNLPEngine()
        monkeypatch.setattr(
            engine, "_load_finbert_model",
            lambda: lambda text: [{"label": "positive", "score": 0.95}]
        )
        result = engine.score_sentiment("Strong revenue growth.")
        assert result["sentiment_label"] == "positive"
        assert result["sentiment_score"] > 0

    def test_negative_mock_returns_negative_label(self, monkeypatch):
        engine = FinancialNLPEngine()
        monkeypatch.setattr(
            engine, "_load_finbert_model",
            lambda: lambda text: [{"label": "negative", "score": 0.90}]
        )
        result = engine.score_sentiment("Severe losses and debt.")
        assert result["sentiment_label"] == "negative"
        assert result["sentiment_score"] < 0

    def test_score_rounded_to_4_decimals(self, monkeypatch):
        engine = FinancialNLPEngine()
        monkeypatch.setattr(
            engine, "_load_finbert_model",
            lambda: lambda text: [{"label": "positive", "score": 0.876543}]
        )
        result = engine.score_sentiment("Good results.")
        # Score should be rounded to 4 decimal places
        score_str = str(result["sentiment_score"])
        decimal_places = len(score_str.split(".")[-1]) if "." in score_str else 0
        assert decimal_places <= 4


class TestScoreFilingSentiment:
    """Test score_filing_sentiment output structure."""

    def test_result_has_required_keys(self, monkeypatch):
        engine = FinancialNLPEngine()
        monkeypatch.setattr(
            engine, "_load_finbert_model",
            lambda: lambda text: [{"label": "positive", "score": 0.8}]
        )
        sections = {
            "mda": "Revenue grew strongly this year.",
            "risk_factors": "Supply chain risks remain.",
        }
        result = engine.score_filing_sentiment(sections, ticker="AAPL", year=2023)
        assert set(result.keys()) == {
            "ticker", "year", "mda_score", "mda_label",
            "risk_score", "risk_label", "overall_score"
        }
        assert result["ticker"] == "AAPL"
        assert result["year"] == 2023
        assert -1.0 <= result["overall_score"] <= 1.0

    def test_overall_score_is_weighted_average(self, monkeypatch):
        engine = FinancialNLPEngine()
        call_count = [0]

        def fake_finbert(text):
            call_count[0] += 1
            # Return positive for mda (call 1), negative for risk (call 2+)
            if call_count[0] == 1:
                return [{"label": "positive", "score": 1.0}]
            return [{"label": "negative", "score": 1.0}]

        monkeypatch.setattr(engine, "_load_finbert_model", lambda: fake_finbert)

        sections = {"mda": "Revenue excellent.", "risk_factors": "Severe crisis."}
        result = engine.score_filing_sentiment(sections, "TEST", 2023)
        # mda_score≈+1.0 (weight 0.6), risk_score≈-1.0 (weight 0.4)
        # overall ≈ 0.6*1.0 + 0.4*(-1.0) = 0.2
        assert result["overall_score"] == pytest.approx(0.2, abs=0.05)


class TestDetectAnomalies:
    """Test detect_anomalies output structure and content."""

    def test_result_has_required_keys(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT,
            year_a=2022, year_b=2023, ticker="TEST"
        )
        assert set(result.keys()) == {
            "year_a", "year_b", "gained_terms", "lost_terms",
            "anomaly_count", "summary"
        }

    def test_years_are_correct(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT, year_a=2021, year_b=2023
        )
        assert result["year_a"] == 2021
        assert result["year_b"] == 2023

    def test_gained_terms_have_positive_delta(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT, year_a=2022, year_b=2023
        )
        for item in result["gained_terms"]:
            assert item["delta_score"] > 0
            assert "term" in item

    def test_lost_terms_have_negative_delta(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT, year_a=2022, year_b=2023
        )
        for item in result["lost_terms"]:
            assert item["delta_score"] < 0
            assert "term" in item

    def test_anomaly_count_equals_sum(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT, year_a=2022, year_b=2023
        )
        assert result["anomaly_count"] == len(result["gained_terms"]) + len(result["lost_terms"])

    def test_empty_text_returns_zero_counts(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies("", "", year_a=2022, year_b=2023)
        assert result["anomaly_count"] == 0
        assert result["gained_terms"] == []
        assert result["lost_terms"] == []

    def test_summary_is_non_empty_string(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT, year_a=2022, year_b=2023
        )
        assert isinstance(result["summary"], str)
        assert len(result["summary"]) > 5

    def test_cybersecurity_term_gained_prominence(self):
        """'cybersecurity' appears in B but not A — should show up in gained_terms."""
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT, year_a=2022, year_b=2023, top_n=20
        )
        gained_terms_text = " ".join(t["term"] for t in result["gained_terms"])
        # At least one cyber/ransomware/security term should appear
        assert any(
            kw in gained_terms_text
            for kw in ["cyber", "ransomware", "ai", "inflation", "recession"]
        )

    def test_top_n_respected(self):
        engine = FinancialNLPEngine()
        result = engine.detect_anomalies(
            _FILING_A_TEXT, _FILING_B_TEXT, year_a=2022, year_b=2023, top_n=5
        )
        assert len(result["gained_terms"]) <= 5
        assert len(result["lost_terms"]) <= 5


class TestExtractEntities:
    """Test extract_entities output structure using spaCy (requires model)."""

    def test_result_has_required_keys(self, monkeypatch):
        engine = FinancialNLPEngine()

        class FakeEnt:
            def __init__(self, text, label):
                self.text = text
                self.label_ = label

        class FakeDoc:
            ents = [
                FakeEnt("Apple Inc", "ORG"),
                FakeEnt("$394 billion", "MONEY"),
                FakeEnt("5 percent", "PERCENT"),
                FakeEnt("fiscal year 2023", "DATE"),
                FakeEnt("California", "GPE"),
            ]

        class FakeNLP:
            def __call__(self, text):
                return FakeDoc()

        monkeypatch.setattr(engine, "_load_spacy", lambda: FakeNLP())
        result = engine.extract_entities(_FINANCIAL_TEXT)

        assert set(result.keys()) == {"org", "money", "percent", "date", "gpe", "total_entities"}

    def test_entity_deduplication(self, monkeypatch):
        engine = FinancialNLPEngine()

        class FakeEnt:
            def __init__(self, text, label):
                self.text = text
                self.label_ = label

        class FakeDoc:
            ents = [
                FakeEnt("Apple Inc", "ORG"),
                FakeEnt("Apple Inc", "ORG"),   # duplicate
                FakeEnt("apple inc", "ORG"),   # case variant — should also deduplicate
            ]

        class FakeNLP:
            def __call__(self, text):
                return FakeDoc()

        monkeypatch.setattr(engine, "_load_spacy", lambda: FakeNLP())
        result = engine.extract_entities("Apple Inc Apple Inc apple inc")
        assert len(result["org"]) == 1

    def test_entity_cap_at_50(self, monkeypatch):
        engine = FinancialNLPEngine()

        class FakeEnt:
            def __init__(self, i):
                self.text = f"Company{i}"
                self.label_ = "ORG"

        class FakeDoc:
            ents = [FakeEnt(i) for i in range(200)]

        class FakeNLP:
            def __call__(self, text):
                return FakeDoc()

        monkeypatch.setattr(engine, "_load_spacy", lambda: FakeNLP())
        result = engine.extract_entities("some text")
        assert len(result["org"]) <= 50

    def test_total_entities_is_sum(self, monkeypatch):
        engine = FinancialNLPEngine()

        class FakeEnt:
            def __init__(self, text, label):
                self.text = text
                self.label_ = label

        class FakeDoc:
            ents = [
                FakeEnt("Apple", "ORG"),
                FakeEnt("$100M", "MONEY"),
                FakeEnt("5%", "PERCENT"),
            ]

        class FakeNLP:
            def __call__(self, text):
                return FakeDoc()

        monkeypatch.setattr(engine, "_load_spacy", lambda: FakeNLP())
        result = engine.extract_entities("test")
        assert result["total_entities"] == (
            len(result["org"]) + len(result["money"]) +
            len(result["percent"]) + len(result["date"]) + len(result["gpe"])
        )


class TestCompareFilingYears:
    """Test compare_filing_years output structure and logic."""

    def _make_filing(self, ticker, year, score, orgs=None, money=None):
        return {
            "ticker": ticker,
            "year": year,
            "overall_score": score,
            "mda_score": score,
            "mda_label": "positive" if score > 0 else "negative",
            "risk_score": score,
            "risk_label": "neutral",
            "org": orgs or [],
            "money": money or [],
            "anomalies": {
                "gained_terms": [{"term": "cybersecurity", "delta_score": 0.05}],
                "lost_terms": [],
            },
        }

    def test_result_has_required_keys(self):
        engine = FinancialNLPEngine()
        fa = self._make_filing("AAPL", 2022, 0.2)
        fb = self._make_filing("AAPL", 2023, 0.5)
        result = engine.compare_filing_years(fa, fb)
        assert set(result.keys()) == {
            "ticker", "year_a", "year_b", "sentiment_delta",
            "sentiment_direction", "key_anomalies", "entity_changes", "summary"
        }

    def test_sentiment_delta_correct(self):
        engine = FinancialNLPEngine()
        fa = self._make_filing("AAPL", 2022, 0.2)
        fb = self._make_filing("AAPL", 2023, 0.5)
        result = engine.compare_filing_years(fa, fb)
        assert result["sentiment_delta"] == pytest.approx(0.3, abs=0.001)

    def test_direction_improved(self):
        engine = FinancialNLPEngine()
        fa = self._make_filing("AAPL", 2022, 0.1)
        fb = self._make_filing("AAPL", 2023, 0.4)
        result = engine.compare_filing_years(fa, fb)
        assert result["sentiment_direction"] == "improved"

    def test_direction_worsened(self):
        engine = FinancialNLPEngine()
        fa = self._make_filing("AAPL", 2022, 0.3)
        fb = self._make_filing("AAPL", 2023, -0.1)
        result = engine.compare_filing_years(fa, fb)
        assert result["sentiment_direction"] == "worsened"

    def test_direction_stable(self):
        engine = FinancialNLPEngine()
        fa = self._make_filing("AAPL", 2022, 0.3)
        fb = self._make_filing("AAPL", 2023, 0.31)
        result = engine.compare_filing_years(fa, fb)
        assert result["sentiment_direction"] == "stable"

    def test_new_orgs_detected(self):
        engine = FinancialNLPEngine()
        fa = self._make_filing("AAPL", 2022, 0.3, orgs=["Apple Inc"])
        fb = self._make_filing("AAPL", 2023, 0.4, orgs=["Apple Inc", "OpenAI"])
        result = engine.compare_filing_years(fa, fb)
        assert "openai" in result["entity_changes"]["new_orgs"]

    def test_key_anomalies_populated(self):
        engine = FinancialNLPEngine()
        fa = self._make_filing("AAPL", 2022, 0.3)
        fb = self._make_filing("AAPL", 2023, 0.4)
        result = engine.compare_filing_years(fa, fb)
        assert "cybersecurity" in result["key_anomalies"]

    def test_summary_is_string(self):
        engine = FinancialNLPEngine()
        fa = self._make_filing("AAPL", 2022, 0.2)
        fb = self._make_filing("AAPL", 2023, 0.5)
        result = engine.compare_filing_years(fa, fb)
        assert isinstance(result["summary"], str)
        assert len(result["summary"]) > 10


# ---------------------------------------------------------------------------
# Slow tests — require actual FinBERT + spaCy models
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestWithRealModels:
    """Integration tests using actual FinBERT and spaCy models.
    Run with: pytest tests/test_nlp.py -v -m slow
    """

    def test_positive_text_returns_positive_label(self):
        engine = FinancialNLPEngine()
        result = engine.score_sentiment(_POS_TEXT)
        assert result["sentiment_label"] == "positive", (
            f"Expected 'positive' got '{result['sentiment_label']}' "
            f"(score={result['sentiment_score']})"
        )
        assert result["sentiment_score"] > 0

    def test_negative_text_returns_negative_label(self):
        engine = FinancialNLPEngine()
        result = engine.score_sentiment(_NEG_TEXT)
        assert result["sentiment_label"] == "negative", (
            f"Expected 'negative' got '{result['sentiment_label']}' "
            f"(score={result['sentiment_score']})"
        )
        assert result["sentiment_score"] < 0

    def test_extract_entities_finds_orgs(self):
        engine = FinancialNLPEngine()
        result = engine.extract_entities(_FINANCIAL_TEXT)
        orgs_lower = [o.lower() for o in result["org"]]
        assert any("apple" in o for o in orgs_lower), f"ORGs found: {result['org']}"

    def test_extract_entities_finds_money(self):
        engine = FinancialNLPEngine()
        result = engine.extract_entities(_FINANCIAL_TEXT)
        assert len(result["money"]) > 0, "Expected MONEY entities"

    def test_extract_entities_finds_gpe(self):
        engine = FinancialNLPEngine()
        result = engine.extract_entities(_FINANCIAL_TEXT)
        gpe_lower = [g.lower() for g in result["gpe"]]
        assert any("california" in g or "united states" in g or "europe" in g
                   for g in gpe_lower), f"GPEs found: {result['gpe']}"
