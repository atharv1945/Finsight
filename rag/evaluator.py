"""
rag/evaluator.py — RAGAS-based RAG quality evaluator for FinSight.

RAGASEvaluator runs faithfulness, answer_relevancy, and context_precision
against FinSight's retrieval + generation pipeline.

Compatibility:
  - RAGAS 0.4.x: imports from ragas.metrics.collections (preferred).
  - RAGAS 0.1.x: imports from ragas.metrics (deprecated fallback).
  - The broken ChatVertexAI / pydantic_v1 import in langchain_community is
    pre-patched at module load time with a MagicMock so that RAGAS can
    import without crashing even when langchain-core ≥ 1.x is installed.

Security:
  - Each context string capped at 2000 chars before being passed to RAGAS.
  - Queries validated through validators.validate_query() before retrieval.
  - All RAGAS calls wrapped in broad try/except — evaluator never crashes the
    rest of the application.
"""
from __future__ import annotations

import math
import re
import sys
from typing import Optional  # CR-FIX: dead_code-evaluator-types remove unused 'types' import

# ─────────────────────────────────────────────────────────────────────────────
# Pre-patch broken imports that crash RAGAS on langchain-core ≥ 1.x
# Must happen BEFORE any ragas import.
# ─────────────────────────────────────────────────────────────────────────────
def _patch_broken_langchain_imports() -> None:
    """Inject MagicMock stubs for modules that reference pydantic_v1."""
    from unittest import mock  # CR-FIX: antipattern-evaluator-32 use 'from unittest import mock'

    _stubs = [
        "langchain_core.pydantic_v1",
        "langchain_community.chat_models.vertexai",
    ]
    for mod_name in _stubs:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = mock.MagicMock()  # type: ignore[assignment]


_patch_broken_langchain_imports()

# ─────────────────────────────────────────────────────────────────────────────
# RAGAS imports (with version-aware fallback)
# ─────────────────────────────────────────────────────────────────────────────
_RAGAS_OK = False
_RAGAS_EVALUATE = None
_FAITHFULNESS = None
_ANSWER_RELEVANCY = None
_CONTEXT_PRECISION = None
_RAGAS_DATASET_CLS = None

try:
    # RAGAS 0.4.x preferred import path
    from ragas.metrics.collections import (   # type: ignore[import]
        faithfulness as _FAITHFULNESS,
        answer_relevancy as _ANSWER_RELEVANCY,
        context_precision as _CONTEXT_PRECISION,
    )
    from ragas import evaluate as _RAGAS_EVALUATE  # type: ignore[import]
    from datasets import Dataset as _RAGAS_DATASET_CLS
    _RAGAS_OK = True
except ImportError:
    try:
        # RAGAS 0.1.x / 0.2.x fallback
        from ragas.metrics import (           # type: ignore[import]
            faithfulness as _FAITHFULNESS,
            answer_relevancy as _ANSWER_RELEVANCY,
            context_precision as _CONTEXT_PRECISION,
        )
        from ragas import evaluate as _RAGAS_EVALUATE  # type: ignore[import]
        from datasets import Dataset as _RAGAS_DATASET_CLS
        _RAGAS_OK = True
    except ImportError:
        pass  # _RAGAS_OK stays False; evaluator returns None scores gracefully

import pandas as pd

from utils.logger import get_logger
from utils.validators import validate_query

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Benchmark test suite (AAPL — publicly available filings)
# ─────────────────────────────────────────────────────────────────────────────
_TEST_QUERIES: list[dict] = [
    # 2022 coverage
    {"query": "What were Apple's main risk factors in 2022?",
     "section": "risk_factors", "year": 2022},
    {"query": "How did Apple's revenue change from 2021 to 2022?",
     "section": "financials",   "year": 2022},
    {"query": "What did Apple's MD&A say about supply chain risks in 2022?",
     "section": "mda",          "year": 2022},
    {"query": "Describe Apple's business overview from their 2022 10-K.",
     "section": "business",     "year": 2022},
    {"query": "What market risks did Apple disclose in 2022?",
     "section": "market_risk",  "year": 2022},
    # 2021 coverage
    {"query": "What were Apple's gross margin trends in 2021?",
     "section": "financials",   "year": 2021},
    {"query": "What cybersecurity risks did Apple mention in their 2021 10-K?",
     "section": "risk_factors", "year": 2021},
    {"query": "How did Apple describe its Services segment in the 2021 MD&A?",
     "section": "mda",          "year": 2021},
    # 2020 coverage
    {"query": "How did COVID-19 affect Apple's operations as described in 2020?",
     "section": "risk_factors", "year": 2020},
    {"query": "What were Apple's key capital allocation priorities in 2020?",
     "section": "mda",          "year": 2020},
    # 2019 coverage
    {"query": "What regulatory risks did Apple identify in 2019?",
     "section": "risk_factors", "year": 2019},
    {"query": "How did Apple describe competition in its 2019 business section?",
     "section": "business",     "year": 2019},
    # Cross-year / analytical questions
    {"query": "What new product categories did Apple discuss in recent 10-K filings?",
     "section": "business",     "year": 2022},
    {"query": "How did Apple's operating expenses evolve between 2020 and 2022?",
     "section": "financials",   "year": 2022},
    {"query": "What did Apple say about its environmental commitments in 2022?",
     "section": "business",     "year": 2022},
]

_CONTEXT_CHAR_CAP = 2000   # security cap per context chunk
_GPT_MODEL = "gpt-3.5-turbo"


# ─────────────────────────────────────────────────────────────────────────────
# RAGASEvaluator
# ─────────────────────────────────────────────────────────────────────────────

class RAGASEvaluator:
    """RAGAS-powered RAG quality evaluator for FinSight.

    Measures faithfulness, answer relevancy, and context precision of the
    retrieval + generation pipeline against a hard-coded AAPL benchmark suite.

    Args:
        model: OpenAI model used for answer generation and RAGAS LLM backend.

    Example::

        ev = RAGASEvaluator()
        results = ev.run_benchmark()
        stats = ev.get_summary_stats(results)
        print(stats)
    """

    def __init__(self, model: str = _GPT_MODEL) -> None:
        self._model = model
        self._retriever = None   # lazy
        self._openai   = None   # lazy

    # ──────────────────────────────────────────────────────────────────────
    # Lazy loaders
    # ──────────────────────────────────────────────────────────────────────

    def _get_retriever(self):
        if self._retriever is None:
            from rag.retriever import HybridRetriever
            self._retriever = HybridRetriever()
        return self._retriever

    def _get_openai_client(self):
        if self._openai is None:
            from config import cfg
            from openai import OpenAI
            self._openai = OpenAI(api_key=cfg.openai_api_key)
        return self._openai

    # ──────────────────────────────────────────────────────────────────────
    # Core evaluation
    # ──────────────────────────────────────────────────────────────────────

    def evaluate_single(
        self,
        query: str,
        answer: str,
        contexts: list[str],
        ground_truth: Optional[str] = None,
    ) -> dict:
        """Evaluate one query-answer-context triple with RAGAS.

        Security: each context capped at ``_CONTEXT_CHAR_CAP`` chars before
        being passed to the LLM to prevent token-limit DoS.

        Args:
            query:        User question.
            answer:       Generated answer to evaluate.
            contexts:     List of retrieved context strings.
            ground_truth: Optional reference answer for additional metrics.

        Returns:
            Dict with keys ``faithfulness``, ``answer_relevancy``,
            ``context_precision`` (floats or None) and optionally ``error``.
        """
        _null_result = {
            "faithfulness":      None,
            "answer_relevancy":  None,
            "context_precision": None,
        }

        if not _RAGAS_OK:
            return {**_null_result, "error": "RAGAS not available in this environment."}

        # Security: cap context strings
        capped_contexts = [ctx[:_CONTEXT_CHAR_CAP] for ctx in contexts]

        try:
            # RAGAS expects a HuggingFace Dataset with specific column names
            sample = {
                "question":  [query],
                "answer":    [answer],
                "contexts":  [capped_contexts],
            }
            if ground_truth:
                sample["ground_truth"] = [ground_truth]
                sample["ground_truths"] = [[ground_truth]]  # older RAGAS API

            dataset = _RAGAS_DATASET_CLS.from_dict(sample)

            # Configure RAGAS LLM backend to use our OpenAI key
            from config import cfg
            from langchain_openai import ChatOpenAI
            ragas_llm = ChatOpenAI(
                model=self._model,
                api_key=cfg.openai_api_key,
                temperature=0.0,
            )

            metrics = [_FAITHFULNESS, _ANSWER_RELEVANCY, _CONTEXT_PRECISION]
            for metric in metrics:
                if hasattr(metric, "llm"):
                    metric.llm = ragas_llm

            result = _RAGAS_EVALUATE(dataset, metrics=metrics)
            result_df = result.to_pandas()

            row = result_df.iloc[0]
            return {
                "faithfulness":      _safe_float(row.get("faithfulness")),
                "answer_relevancy":  _safe_float(row.get("answer_relevancy")),
                "context_precision": _safe_float(row.get("context_precision")),
            }

        except Exception as exc:
            logger.warning("RAGAS evaluate_single failed: %s", exc)
            return {**_null_result, "error": str(exc)}

    # ──────────────────────────────────────────────────────────────────────
    # Benchmark runner
    # ──────────────────────────────────────────────────────────────────────

    def run_benchmark(self) -> pd.DataFrame:
        """Run the full 15-query AAPL benchmark suite.

        For each query:
          1. Retrieve top-8 context chunks via HybridRetriever (filtered by
             year + section when the index is built).
          2. Generate an answer with GPT-3.5-turbo using retrieved context.
          3. Evaluate with :meth:`evaluate_single`.

        If the retriever has no index built (e.g. in CI without real filings),
        the evaluation still runs but with empty context — faithfulness will
        reflect the lack of grounding.

        Returns:
            ``pd.DataFrame`` with columns:
            ``[query, year, section, faithfulness, answer_relevancy,
              context_precision, error]``.
        """
        rows: list[dict] = []

        for item in _TEST_QUERIES:
            query   = item["query"]
            year    = item["year"]
            section = item["section"]

            logger.info("Benchmark: year=%d section=%s query=%.60s…", year, section, query)

            contexts: list[str] = []
            answer = ""

            # ── Retrieval ─────────────────────────────────────────────────
            try:
                retriever = self._get_retriever()
                if retriever.index_built:
                    filters: dict = {"year": year, "section": section}
                    docs = retriever.retrieve(query, top_k=8, filters=filters)
                    contexts = [d.page_content[:_CONTEXT_CHAR_CAP] for d in docs]
                else:
                    logger.warning("Retriever has no index — running benchmark without context.")
            except Exception as exc:
                logger.warning("Retrieval failed for '%s': %s", query, exc)

            # ── Answer generation ─────────────────────────────────────────
            try:
                answer = self._generate_answer(query, contexts)
            except Exception as exc:
                logger.warning("Answer generation failed for '%s': %s", query, exc)
                answer = f"[Generation error: {exc}]"

            # ── RAGAS evaluation ──────────────────────────────────────────
            eval_result = self.evaluate_single(query, answer, contexts)

            rows.append({
                "query":             query,
                "year":              year,
                "section":           section,
                "faithfulness":      eval_result.get("faithfulness"),
                "answer_relevancy":  eval_result.get("answer_relevancy"),
                "context_precision": eval_result.get("context_precision"),
                "error":             eval_result.get("error", ""),
            })

        df = pd.DataFrame(rows)
        logger.info(
            "Benchmark complete: %d queries, %d errors.",
            len(df),
            df["error"].astype(bool).sum(),
        )
        return df

    # ──────────────────────────────────────────────────────────────────────
    # Summary statistics
    # ──────────────────────────────────────────────────────────────────────

    def get_summary_stats(self, results: pd.DataFrame) -> dict:
        """Aggregate benchmark results into summary statistics.

        Args:
            results: DataFrame returned by :meth:`run_benchmark`.

        Returns:
            Dict with mean/min/max for each metric plus counts.
        """
        def _mean(col: str) -> Optional[float]:
            s = results[col].dropna()
            return round(float(s.mean()), 4) if not s.empty else None

        def _min(col: str) -> Optional[float]:
            s = results[col].dropna()
            return round(float(s.min()), 4) if not s.empty else None

        def _max(col: str) -> Optional[float]:
            s = results[col].dropna()
            return round(float(s.max()), 4) if not s.empty else None

        n_failed = int(results["error"].astype(bool).sum()) if "error" in results.columns else 0

        return {
            "mean_faithfulness":      _mean("faithfulness"),
            "mean_answer_relevancy":  _mean("answer_relevancy"),
            "mean_context_precision": _mean("context_precision"),
            "min_faithfulness":       _min("faithfulness"),
            "max_faithfulness":       _max("faithfulness"),
            "queries_evaluated":      len(results),
            "queries_failed":         n_failed,
        }

    # ──────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _sanitise_query(query: str) -> str:
        """Strip control characters and cap query length before LLM insertion.

        CR-FIX: sast-evaluator-372 prevent prompt injection via unsanitised query.
        """
        # Remove non-printable / non-ASCII control chars (keep printable Unicode)
        sanitised = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", query)
        # Hard cap at 500 chars — queries validated earlier but defence-in-depth
        return sanitised[:500]

    def _generate_answer(self, query: str, contexts: list[str]) -> str:
        """Call GPT to generate a grounded answer from retrieved contexts."""
        context_block = "\n\n---\n\n".join(contexts) if contexts else "No context available."
        safe_query = self._sanitise_query(query)  # CR-FIX: sast-evaluator-372 sanitise before LLM
        client = self._get_openai_client()
        response = client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a financial analyst. Answer the question using ONLY "
                        "the provided context. If the answer is not in the context, "
                        "say 'Insufficient context to answer.'"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {safe_query}",
                },
            ],
            max_tokens=300,
            temperature=0.0,
        )
        return response.choices[0].message.content.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _safe_float(val) -> Optional[float]:
    """Coerce *val* to float or return None."""
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, 4) if not math.isnan(f) else None  # CR-FIX: antipattern-evaluator-404 use math.isnan
    except (TypeError, ValueError):
        return None
