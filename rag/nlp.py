"""
rag/nlp.py — Financial NLP intelligence layer for FinSight.

Provides:
  - FinBERT sentiment scoring per section and whole filing
  - spaCy NER: ORG, MONEY, PERCENT, DATE, GPE entities
  - TF-IDF anomaly detection: risk-language shifts between filing years
  - Year-over-year comparison with GPT-3.5-turbo narrative summarisation

All models are lazy-loaded on first use; constructor is fast.

Security rules:
  - Text inputs capped before any model inference (100k / 50k / 200k chars).
  - OpenAI calls wrapped in try/except — falls back to rule-based summary.
  - No filing text is logged — only metadata (section, char count, ticker, year).
"""
from __future__ import annotations

import re
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_SENTIMENT_CHARS = 100_000
_MAX_ENTITY_CHARS = 50_000
_MAX_ANOMALY_CHARS = 200_000
_MAX_ANOMALY_TOPN = 50

_FINBERT_MODEL = "ProsusAI/finbert"
_SPACY_MODEL = "en_core_web_sm"

# FinBERT chunk size (tokens). FinBERT max is 512; we use 400 with 50 overlap.
_CHUNK_TOKENS = 400
_OVERLAP_TOKENS = 50

# TF-IDF config
_TFIDF_MAX_FEATURES = 5000
_TFIDF_NGRAM_RANGE = (1, 2)
_ENTITY_CAP = 50

# Section weights for overall sentiment
_SENTIMENT_WEIGHTS = {"mda": 0.6, "risk_factors": 0.4}


class FinancialNLPEngine:
    """Financial NLP engine: sentiment, NER, anomaly detection, comparison.

    All heavy models are lazy-loaded on first use — the constructor is
    instantaneous and never touches the network or disk.

    Example::

        engine = FinancialNLPEngine()
        result = engine.score_sentiment("Revenue grew 12 percent.", section_label="mda")
        entities = engine.extract_entities("Apple reported $394B revenue.")
    """

    def __init__(self) -> None:
        self._finbert = None        # transformers pipeline (lazy)
        self._spacy_nlp = None      # spaCy Language model (lazy)
        self._tfidf = None          # TfidfVectorizer instance (lazy)

    # ------------------------------------------------------------------
    # Lazy model loaders
    # ------------------------------------------------------------------

    def _load_finbert_model(self):
        """Load FinBERT sentiment pipeline (once per instance)."""
        if self._finbert is None:
            from transformers import pipeline
            logger.info("Loading FinBERT model: %s", _FINBERT_MODEL)
            self._finbert = pipeline(
                "sentiment-analysis",
                model=_FINBERT_MODEL,
                device=-1,            # CPU
                truncation=True,
                max_length=512,
            )
            logger.info("FinBERT model loaded.")
        return self._finbert

    def _load_spacy(self):
        """Load spaCy en_core_web_sm (once per instance)."""
        if self._spacy_nlp is None:
            import spacy
            logger.info("Loading spaCy model: %s", _SPACY_MODEL)
            try:
                self._spacy_nlp = spacy.load(_SPACY_MODEL)
            except OSError as exc:  # CR-FIX: antipattern-nlp-96 raise-missing-from
                raise RuntimeError(
                    f"spaCy model '{_SPACY_MODEL}' not found. "
                    f"Run: python -m spacy download {_SPACY_MODEL}"
                ) from exc

            logger.info("spaCy model loaded.")
        return self._spacy_nlp

    def _load_tfidf(self):
        """Return a fresh TfidfVectorizer (stateless — not cached)."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        return TfidfVectorizer(
            max_features=_TFIDF_MAX_FEATURES,
            ngram_range=_TFIDF_NGRAM_RANGE,
            stop_words="english",
            min_df=1,
        )

    # ------------------------------------------------------------------
    # Tokenisation helper for chunking
    # ------------------------------------------------------------------

    @staticmethod
    def _word_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
        """Split *text* into overlapping word-level chunks.

        Args:
            text:       Input text.
            chunk_size: Target words per chunk.
            overlap:    Number of words to repeat at start of each chunk.

        Returns:
            List of text chunks.
        """
        words = text.split()
        if not words:
            return []
        step = max(1, chunk_size - overlap)
        chunks = []
        for start in range(0, len(words), step):
            chunk = " ".join(words[start : start + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
            if start + chunk_size >= len(words):
                break
        return chunks

    # ------------------------------------------------------------------
    # 1. Sentiment scoring
    # ------------------------------------------------------------------

    def score_sentiment(self, text: str, section_label: str = "") -> dict:
        """Score financial sentiment of *text* using FinBERT.

        Args:
            text:          Input text (capped at 100k chars).
            section_label: Optional label for the source section (for output).

        Returns:
            Dict with keys:
            ``section, sentiment_label, sentiment_score, confidence, chunk_count``.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")

        # Security: cap input
        if len(text) > _MAX_SENTIMENT_CHARS:
            logger.warning(
                "score_sentiment: text capped at %d chars (was %d).",
                _MAX_SENTIMENT_CHARS, len(text),
            )
            text = text[:_MAX_SENTIMENT_CHARS]

        text = text.strip()
        if not text:
            return {
                "section": section_label,
                "sentiment_label": "neutral",
                "sentiment_score": 0.0,
                "confidence": 0.0,
                "chunk_count": 0,
            }

        finbert = self._load_finbert_model()
        chunks = self._word_chunks(text, _CHUNK_TOKENS, _OVERLAP_TOKENS)

        if not chunks:
            chunks = [text[:1000]]  # bare minimum fallback

        logger.debug(
            "Scoring sentiment: section=%s chars=%d chunks=%d",
            section_label or "n/a", len(text), len(chunks),
        )

        # Label → numeric score mapping
        _LABEL_SCORE = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}

        weighted_score = 0.0
        total_confidence = 0.0
        processed_chunks = 0

        for chunk in chunks:
            try:
                result = finbert(chunk)[0]
            except Exception as exc:
                logger.warning("FinBERT chunk failed: %s", exc)
                continue

            label = result["label"].lower()
            conf = float(result["score"])
            numeric = _LABEL_SCORE.get(label, 0.0)

            weighted_score += numeric * conf
            total_confidence += conf
            processed_chunks += 1

        if processed_chunks == 0:
            return {
                "section": section_label,
                "sentiment_label": "neutral",
                "sentiment_score": 0.0,
                "confidence": 0.0,
                "chunk_count": 0,
            }

        avg_score = weighted_score / processed_chunks
        avg_confidence = total_confidence / processed_chunks

        if avg_score > 0.05:
            label = "positive"
        elif avg_score < -0.05:
            label = "negative"
        else:
            label = "neutral"

        return {
            "section": section_label,
            "sentiment_label": label,
            "sentiment_score": round(avg_score, 4),
            "confidence": round(avg_confidence, 4),
            "chunk_count": processed_chunks,
        }

    def score_filing_sentiment(
        self,
        sections: dict,
        ticker: str,
        year: int,
    ) -> dict:
        """Score MDA and risk-factors sections and compute a weighted overall score.

        Args:
            sections: Dict output of :meth:`FilingIngestionPipeline.classify_sections`.
            ticker:   Company ticker (for logging).
            year:     Filing year (for logging).

        Returns:
            Dict with keys:
            ``ticker, year, mda_score, mda_label, risk_score, risk_label, overall_score``.
        """
        logger.info(
            "Scoring filing sentiment: ticker=%s year=%d", ticker, year
        )

        mda_text = sections.get("mda", "")
        risk_text = sections.get("risk_factors", "")

        mda_result = self.score_sentiment(mda_text, section_label="mda")
        risk_result = self.score_sentiment(risk_text, section_label="risk_factors")

        mda_score = mda_result["sentiment_score"]
        risk_score = risk_result["sentiment_score"]

        # Weighted average
        overall = round(
            mda_score * _SENTIMENT_WEIGHTS["mda"]
            + risk_score * _SENTIMENT_WEIGHTS["risk_factors"],
            4,
        )

        logger.info(
            "Filing sentiment: ticker=%s year=%d mda=%.4f risk=%.4f overall=%.4f",
            ticker, year, mda_score, risk_score, overall,
        )

        return {
            "ticker": ticker,
            "year": year,
            "mda_score": mda_score,
            "mda_label": mda_result["sentiment_label"],
            "risk_score": risk_score,
            "risk_label": risk_result["sentiment_label"],
            "overall_score": overall,
        }

    # ------------------------------------------------------------------
    # 2. Named Entity Recognition
    # ------------------------------------------------------------------

    def extract_entities(self, text: str) -> dict:
        """Extract named entities from *text* using spaCy en_core_web_sm.

        Args:
            text: Input text (capped at 50k chars).

        Returns:
            Dict with keys: ``org, money, percent, date, gpe, total_entities``.
            Each list contains at most 50 unique, deduplicated strings.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")

        # Security: cap input
        if len(text) > _MAX_ENTITY_CHARS:
            logger.warning(
                "extract_entities: text capped at %d chars (was %d).",
                _MAX_ENTITY_CHARS, len(text),
            )
            text = text[:_MAX_ENTITY_CHARS]

        nlp = self._load_spacy()
        doc = nlp(text)

        # Collect and deduplicate (case-insensitive) per label
        _LABEL_MAP = {
            "ORG": "org",
            "MONEY": "money",
            "PERCENT": "percent",
            "DATE": "date",
            "GPE": "gpe",
        }
        seen: dict[str, set[str]] = {k: set() for k in _LABEL_MAP.values()}
        result: dict[str, list[str]] = {k: [] for k in _LABEL_MAP.values()}

        for ent in doc.ents:
            key = _LABEL_MAP.get(ent.label_)
            if key is None:
                continue
            normalised = ent.text.strip()
            lower = normalised.lower()
            if lower and lower not in seen[key] and len(result[key]) < _ENTITY_CAP:
                seen[key].add(lower)
                result[key].append(normalised)

        total = sum(len(v) for v in result.values())
        result["total_entities"] = total  # type: ignore[assignment]

        logger.debug(
            "Entities extracted: %d total (org=%d money=%d percent=%d date=%d gpe=%d)",
            total,
            len(result["org"]),
            len(result["money"]),
            len(result["percent"]),
            len(result["date"]),
            len(result["gpe"]),
        )
        return result

    # ------------------------------------------------------------------
    # 3. Anomaly / risk-language shift detection
    # ------------------------------------------------------------------

    def detect_anomalies(
        self,
        text_year_a: str,
        text_year_b: str,
        year_a: int,
        year_b: int,
        ticker: str = "",
        top_n: int = 20,
    ) -> dict:
        """Detect risk-language shifts between two filing years using TF-IDF delta.

        Args:
            text_year_a: Full text of the earlier filing.
            text_year_b: Full text of the later filing.
            year_a:      Earlier year.
            year_b:      Later year.
            ticker:      Company ticker (for GPT prompt).
            top_n:       Number of top gained/lost terms to return (max 50).

        Returns:
            Dict with keys:
            ``year_a, year_b, gained_terms, lost_terms, anomaly_count, summary``.
        """
        import numpy as np

        # Security: cap inputs
        top_n = min(top_n, _MAX_ANOMALY_TOPN)
        if len(text_year_a) > _MAX_ANOMALY_CHARS:
            logger.warning(
                "detect_anomalies: year_a text capped at %d chars.", _MAX_ANOMALY_CHARS
            )
            text_year_a = text_year_a[:_MAX_ANOMALY_CHARS]
        if len(text_year_b) > _MAX_ANOMALY_CHARS:
            logger.warning(
                "detect_anomalies: year_b text capped at %d chars.", _MAX_ANOMALY_CHARS
            )
            text_year_b = text_year_b[:_MAX_ANOMALY_CHARS]

        if not text_year_a.strip() or not text_year_b.strip():
            return self._empty_anomaly_result(year_a, year_b)

        tfidf = self._load_tfidf()

        try:
            matrix = tfidf.fit_transform([text_year_a, text_year_b])
        except Exception as exc:
            logger.error("TF-IDF failed: %s", exc)
            return self._empty_anomaly_result(year_a, year_b)

        feature_names: list[str] = tfidf.get_feature_names_out().tolist()
        vec_a = matrix[0].toarray()[0]
        vec_b = matrix[1].toarray()[0]
        delta = vec_b - vec_a

        # Top gained (positive delta) and lost (negative delta)
        gained_idx = np.argsort(delta)[::-1][:top_n]
        lost_idx = np.argsort(delta)[:top_n]

        gained_terms = [
            {"term": feature_names[i], "delta_score": round(float(delta[i]), 6)}
            for i in gained_idx if delta[i] > 0
        ]
        lost_terms = [
            {"term": feature_names[i], "delta_score": round(float(delta[i]), 6)}
            for i in lost_idx if delta[i] < 0
        ]

        anomaly_count = len(gained_terms) + len(lost_terms)

        # Generate narrative summary
        summary = self._anomaly_summary(
            gained_terms, lost_terms, ticker, year_a, year_b
        )

        logger.info(
            "Anomaly detection: ticker=%s %d→%d gained=%d lost=%d",
            ticker or "n/a", year_a, year_b, len(gained_terms), len(lost_terms),
        )

        return {
            "year_a": year_a,
            "year_b": year_b,
            "gained_terms": gained_terms,
            "lost_terms": lost_terms,
            "anomaly_count": anomaly_count,
            "summary": summary,
        }

    @staticmethod
    def _empty_anomaly_result(year_a: int, year_b: int) -> dict:
        return {
            "year_a": year_a,
            "year_b": year_b,
            "gained_terms": [],
            "lost_terms": [],
            "anomaly_count": 0,
            "summary": "Insufficient text to perform anomaly analysis.",
        }

    def _anomaly_summary(
        self,
        gained_terms: list[dict],
        lost_terms: list[dict],
        ticker: str,
        year_a: int,
        year_b: int,
    ) -> str:
        """Generate a 2-sentence narrative summary of risk-language shifts.

        Tries OpenAI gpt-3.5-turbo first; falls back to a rule-based string.
        """
        top5_gained = [t["term"] for t in gained_terms[:5]]
        top5_lost = [t["term"] for t in lost_terms[:5]]

        # --- Try OpenAI ---
        try:
            from config import cfg
            if cfg is None:
                raise RuntimeError("Config not initialised.")

            from openai import OpenAI
            client = OpenAI(api_key=cfg.openai_api_key)

            name = ticker if ticker else "the company"
            prompt = (
                f"These terms gained prominence in {name}'s {year_b} 10-K vs {year_a}: "
                f"{', '.join(top5_gained) if top5_gained else 'none'}. "
                f"These terms declined: {', '.join(top5_lost) if top5_lost else 'none'}. "
                "Write a 2-sentence plain English summary of what risk narrative changed. "
                "Be specific and factual. Max 80 words."
            )

            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=120,
                temperature=0.3,
            )
            return response.choices[0].message.content.strip()

        except Exception as exc:
            logger.warning(
                "OpenAI summary failed (%s) — using rule-based fallback.", exc
            )

        # --- Rule-based fallback ---
        parts = []
        if top5_gained:
            parts.append(
                f"In {year_b}, language around "
                f"{', '.join(top5_gained[:3])} became more prominent."
            )
        if top5_lost:
            parts.append(
                f"References to {', '.join(top5_lost[:3])} decreased compared to {year_a}."
            )
        return " ".join(parts) if parts else "No significant language shifts detected."

    # ------------------------------------------------------------------
    # 4. Year-over-year comparison
    # ------------------------------------------------------------------

    def compare_filing_years(
        self,
        filing_a: dict,
        filing_b: dict,
    ) -> dict:
        """Produce a structured year-over-year comparison from two filing analysis dicts.

        Args:
            filing_a: Output of ``score_filing_sentiment`` + ``extract_entities``
                      for the earlier year.
            filing_b: Same structure for the later year.

        Returns:
            Dict with keys:
            ``ticker, year_a, year_b, sentiment_delta, sentiment_direction,
            key_anomalies, entity_changes, summary``.
        """
        ticker = filing_b.get("ticker", filing_a.get("ticker", ""))
        year_a = filing_a.get("year", 0)
        year_b = filing_b.get("year", 0)

        score_a = filing_a.get("overall_score", 0.0)
        score_b = filing_b.get("overall_score", 0.0)
        delta = round(score_b - score_a, 4)

        if delta > 0.05:
            direction = "improved"
        elif delta < -0.05:
            direction = "worsened"
        else:
            direction = "stable"

        # Key anomalies from detect_anomalies output embedded in filing_b
        anomalies_b = filing_b.get("anomalies", {})
        key_anomalies = [
            t["term"] for t in anomalies_b.get("gained_terms", [])[:5]
        ]

        # Entity changes: new ORGs and MONEY figures in year_b vs year_a
        orgs_a = set(e.lower() for e in filing_a.get("org", []))
        orgs_b = set(e.lower() for e in filing_b.get("org", []))
        money_a = set(e.lower() for e in filing_a.get("money", []))
        money_b = set(e.lower() for e in filing_b.get("money", []))

        entity_changes = {
            "new_orgs": sorted(orgs_b - orgs_a)[:10],
            "dropped_orgs": sorted(orgs_a - orgs_b)[:10],
            "new_money_figures": sorted(money_b - money_a)[:10],
        }

        # Narrative summary
        direction_word = {
            "improved": "more positive",
            "worsened": "more negative",
            "stable": "relatively stable",
        }[direction]
        summary_parts = [
            f"{ticker}'s sentiment {direction_word} from {year_a} to {year_b} "
            f"(delta: {delta:+.4f})."
        ]
        if key_anomalies:
            summary_parts.append(
                f"Key emerging themes: {', '.join(key_anomalies)}."
            )
        summary = " ".join(summary_parts)

        logger.info(
            "Year comparison: ticker=%s %d→%d delta=%.4f direction=%s",
            ticker, year_a, year_b, delta, direction,
        )

        return {
            "ticker": ticker,
            "year_a": year_a,
            "year_b": year_b,
            "sentiment_delta": delta,
            "sentiment_direction": direction,
            "key_anomalies": key_anomalies,
            "entity_changes": entity_changes,
            "summary": summary,
        }
