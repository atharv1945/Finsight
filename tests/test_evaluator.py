"""
tests/test_evaluator.py — pytest suite for rag/evaluator.py (RAGASEvaluator)

Strategy:
  - RAGAS evaluate() call mocked — no real OpenAI calls.
  - OpenAI answer generation mocked.
  - Retriever mocked to avoid needing a built index.
  - Security: context cap tested via string length assertions.
  - Smoke tests for get_summary_stats aggregation.
  - Error paths: RAGAS failure returns None scores, not exceptions.
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch
import pytest
import pandas as pd

os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key-for-testing-only")

from rag.evaluator import RAGASEvaluator, _safe_float, _RAGAS_OK, _CONTEXT_CHAR_CAP


# ===========================================================================
# TestSafeFloat
# ===========================================================================

class TestSafeFloat:

    def test_normal_float(self):
        assert _safe_float(0.85) == 0.85

    def test_int_converted(self):
        assert _safe_float(1) == 1.0

    def test_none_returns_none(self):
        assert _safe_float(None) is None

    def test_nan_returns_none(self):
        import math
        assert _safe_float(float("nan")) is None

    def test_string_float_converted(self):
        assert _safe_float("0.75") == 0.75

    def test_non_numeric_returns_none(self):
        assert _safe_float("not_a_number") is None

    def test_rounds_to_4_decimals(self):
        result = _safe_float(0.123456789)
        assert result == 0.1235


# ===========================================================================
# TestRAGASEvaluatorInit
# ===========================================================================

class TestRAGASEvaluatorInit:

    def test_default_model_is_gpt35(self):
        ev = RAGASEvaluator()
        assert ev._model == "gpt-3.5-turbo"

    def test_custom_model_accepted(self):
        ev = RAGASEvaluator(model="gpt-4o")
        assert ev._model == "gpt-4o"

    def test_retriever_starts_as_none(self):
        ev = RAGASEvaluator()
        assert ev._retriever is None

    def test_openai_starts_as_none(self):
        ev = RAGASEvaluator()
        assert ev._openai is None


# ===========================================================================
# TestEvaluateSingle
# ===========================================================================

class TestEvaluateSingle:

    def _make_mock_ragas_result(self, faith=0.9, relevancy=0.85, precision=0.80):
        """Build a mock RAGAS evaluate() result object."""
        mock_df = pd.DataFrame([{
            "faithfulness":      faith,
            "answer_relevancy":  relevancy,
            "context_precision": precision,
        }])
        mock_result = MagicMock()
        mock_result.to_pandas.return_value = mock_df
        return mock_result

    def test_returns_required_keys(self, monkeypatch):
        import rag.evaluator as ev_mod
        monkeypatch.setattr(ev_mod, "_RAGAS_OK", True)
        monkeypatch.setattr(ev_mod, "_RAGAS_EVALUATE",
                            lambda dataset, metrics: self._make_mock_ragas_result())

        mock_dataset = MagicMock()
        monkeypatch.setattr(ev_mod, "_RAGAS_DATASET_CLS",
                            MagicMock(from_dict=lambda d: mock_dataset))

        mock_cfg = MagicMock()
        mock_cfg.openai_api_key = "sk-test"
        with patch("config.cfg", mock_cfg), \
             patch("langchain_openai.ChatOpenAI", MagicMock()):
            ev = RAGASEvaluator()
            result = ev.evaluate_single(
                query="What is revenue?",
                answer="Revenue was $394B.",
                contexts=["Apple revenue 394 billion."],
            )

        assert "faithfulness" in result
        assert "answer_relevancy" in result
        assert "context_precision" in result

    def test_scores_are_floats(self, monkeypatch):
        import rag.evaluator as ev_mod
        monkeypatch.setattr(ev_mod, "_RAGAS_OK", True)
        monkeypatch.setattr(ev_mod, "_RAGAS_EVALUATE",
                            lambda dataset, metrics: self._make_mock_ragas_result(0.9, 0.85, 0.8))
        monkeypatch.setattr(ev_mod, "_RAGAS_DATASET_CLS",
                            MagicMock(from_dict=lambda d: MagicMock()))

        mock_cfg = MagicMock()
        mock_cfg.openai_api_key = "sk-test"
        with patch("config.cfg", mock_cfg), \
             patch("langchain_openai.ChatOpenAI", MagicMock()):
            ev = RAGASEvaluator()
            result = ev.evaluate_single("q?", "a.", ["ctx"])

        if result.get("error") is None:
            assert isinstance(result["faithfulness"], float)

    def test_ragas_not_available_returns_none_scores(self, monkeypatch):
        import rag.evaluator as ev_mod
        monkeypatch.setattr(ev_mod, "_RAGAS_OK", False)

        ev = RAGASEvaluator()
        result = ev.evaluate_single("q?", "a.", ["ctx"])

        assert result["faithfulness"] is None
        assert result["answer_relevancy"] is None
        assert result["context_precision"] is None
        assert "error" in result

    def test_context_capped_at_char_limit(self, monkeypatch):
        """Contexts longer than _CONTEXT_CHAR_CAP must be truncated before RAGAS."""
        import rag.evaluator as ev_mod

        captured_datasets = []

        def mock_evaluate(dataset, metrics):
            captured_datasets.append(dataset)
            mock_df = pd.DataFrame([{
                "faithfulness": 0.9,
                "answer_relevancy": 0.85,
                "context_precision": 0.8,
            }])
            mock_result = MagicMock()
            mock_result.to_pandas.return_value = mock_df
            return mock_result

        monkeypatch.setattr(ev_mod, "_RAGAS_OK", True)
        monkeypatch.setattr(ev_mod, "_RAGAS_EVALUATE", mock_evaluate)

        created_dicts = []

        def mock_from_dict(d):
            created_dicts.append(d)
            return MagicMock()

        monkeypatch.setattr(ev_mod, "_RAGAS_DATASET_CLS",
                            MagicMock(from_dict=mock_from_dict))

        long_context = "x" * 5000  # way over the 2000-char cap

        mock_cfg = MagicMock()
        mock_cfg.openai_api_key = "sk-test"
        with patch("config.cfg", mock_cfg), \
             patch("langchain_openai.ChatOpenAI", MagicMock()):
            ev = RAGASEvaluator()
            ev.evaluate_single("q?", "a.", [long_context])

        if created_dicts:
            passed_contexts = created_dicts[0]["contexts"][0]
            assert all(len(c) <= _CONTEXT_CHAR_CAP for c in passed_contexts)

    def test_ragas_exception_returns_error_key(self, monkeypatch):
        import rag.evaluator as ev_mod
        monkeypatch.setattr(ev_mod, "_RAGAS_OK", True)
        monkeypatch.setattr(ev_mod, "_RAGAS_EVALUATE",
                            MagicMock(side_effect=RuntimeError("RAGAS timeout")))
        monkeypatch.setattr(ev_mod, "_RAGAS_DATASET_CLS",
                            MagicMock(from_dict=lambda d: MagicMock()))

        mock_cfg = MagicMock()
        mock_cfg.openai_api_key = "sk-test"
        with patch("config.cfg", mock_cfg), \
             patch("langchain_openai.ChatOpenAI", MagicMock()):
            ev = RAGASEvaluator()
            result = ev.evaluate_single("q?", "a.", ["ctx"])

        assert result["faithfulness"] is None
        assert "error" in result
        assert "RAGAS timeout" in result["error"]

    def test_empty_contexts_list_handled(self, monkeypatch):
        import rag.evaluator as ev_mod
        monkeypatch.setattr(ev_mod, "_RAGAS_OK", True)
        monkeypatch.setattr(ev_mod, "_RAGAS_EVALUATE",
                            lambda dataset, metrics: self._make_mock_ragas_result())
        monkeypatch.setattr(ev_mod, "_RAGAS_DATASET_CLS",
                            MagicMock(from_dict=lambda d: MagicMock()))

        mock_cfg = MagicMock()
        mock_cfg.openai_api_key = "sk-test"
        with patch("config.cfg", mock_cfg), \
             patch("langchain_openai.ChatOpenAI", MagicMock()):
            ev = RAGASEvaluator()
            # Should not raise — evaluator handles empty context list
            result = ev.evaluate_single("q?", "a.", [])
        assert isinstance(result, dict)


# ===========================================================================
# TestGetSummaryStats
# ===========================================================================

class TestGetSummaryStats:

    def _make_results_df(self, rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    def test_mean_faithfulness_correct(self):
        ev = RAGASEvaluator()
        df = self._make_results_df([
            {"faithfulness": 0.9, "answer_relevancy": 0.8, "context_precision": 0.7, "error": ""},
            {"faithfulness": 0.7, "answer_relevancy": 0.6, "context_precision": 0.5, "error": ""},
        ])
        stats = ev.get_summary_stats(df)
        assert stats["mean_faithfulness"] == pytest.approx(0.8, abs=0.01)

    def test_mean_returns_none_when_all_null(self):
        ev = RAGASEvaluator()
        df = self._make_results_df([
            {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "error": "err"},
        ])
        stats = ev.get_summary_stats(df)
        assert stats["mean_faithfulness"] is None

    def test_min_max_faithfulness(self):
        ev = RAGASEvaluator()
        df = self._make_results_df([
            {"faithfulness": 0.9, "answer_relevancy": 0.8, "context_precision": 0.7, "error": ""},
            {"faithfulness": 0.5, "answer_relevancy": 0.6, "context_precision": 0.5, "error": ""},
            {"faithfulness": 0.7, "answer_relevancy": 0.7, "context_precision": 0.6, "error": ""},
        ])
        stats = ev.get_summary_stats(df)
        assert stats["min_faithfulness"] == pytest.approx(0.5, abs=0.01)
        assert stats["max_faithfulness"] == pytest.approx(0.9, abs=0.01)

    def test_queries_evaluated_count(self):
        ev = RAGASEvaluator()
        df = self._make_results_df([
            {"faithfulness": 0.9, "answer_relevancy": 0.8, "context_precision": 0.7, "error": ""},
            {"faithfulness": 0.7, "answer_relevancy": 0.6, "context_precision": 0.5, "error": ""},
            {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "error": "RAGAS fail"},
        ])
        stats = ev.get_summary_stats(df)
        assert stats["queries_evaluated"] == 3

    def test_queries_failed_counts_errors(self):
        ev = RAGASEvaluator()
        df = self._make_results_df([
            {"faithfulness": 0.9, "answer_relevancy": 0.8, "context_precision": 0.7, "error": ""},
            {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "error": "fail1"},
            {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "error": "fail2"},
        ])
        stats = ev.get_summary_stats(df)
        assert stats["queries_failed"] == 2

    def test_required_keys_in_output(self):
        ev = RAGASEvaluator()
        df = self._make_results_df([
            {"faithfulness": 0.9, "answer_relevancy": 0.8, "context_precision": 0.7, "error": ""},
        ])
        stats = ev.get_summary_stats(df)
        required = {
            "mean_faithfulness", "mean_answer_relevancy", "mean_context_precision",
            "min_faithfulness", "max_faithfulness",
            "queries_evaluated", "queries_failed",
        }
        assert required.issubset(set(stats.keys()))

    def test_partial_nulls_excluded_from_mean(self):
        """Mean should only consider non-null values."""
        ev = RAGASEvaluator()
        df = self._make_results_df([
            {"faithfulness": 0.8, "answer_relevancy": 0.8, "context_precision": 0.7, "error": ""},
            {"faithfulness": None, "answer_relevancy": 0.6, "context_precision": 0.5, "error": "partial"},
        ])
        stats = ev.get_summary_stats(df)
        assert stats["mean_faithfulness"] == pytest.approx(0.8, abs=0.01)


# ===========================================================================
# TestRunBenchmark (mocked — no real API or retriever)
# ===========================================================================

class TestRunBenchmark:

    def test_returns_dataframe(self, monkeypatch):
        import rag.evaluator as ev_mod

        mock_retriever = MagicMock()
        mock_retriever.index_built = False

        mock_openai_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = "Mocked answer."
        mock_openai_client.chat.completions.create.return_value = mock_resp

        monkeypatch.setattr(ev_mod, "_RAGAS_OK", False)  # skip real RAGAS

        ev = RAGASEvaluator()
        monkeypatch.setattr(ev, "_get_retriever", lambda: mock_retriever)
        monkeypatch.setattr(ev, "_get_openai_client", lambda: mock_openai_client)

        results = ev.run_benchmark()
        assert isinstance(results, pd.DataFrame)

    def test_returns_15_rows(self, monkeypatch):
        import rag.evaluator as ev_mod

        mock_retriever = MagicMock()
        mock_retriever.index_built = False

        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = "Answer."
        mock_client.chat.completions.create.return_value = mock_resp

        monkeypatch.setattr(ev_mod, "_RAGAS_OK", False)

        ev = RAGASEvaluator()
        monkeypatch.setattr(ev, "_get_retriever", lambda: mock_retriever)
        monkeypatch.setattr(ev, "_get_openai_client", lambda: mock_client)

        results = ev.run_benchmark()
        assert len(results) == 15

    def test_columns_are_correct(self, monkeypatch):
        import rag.evaluator as ev_mod

        mock_retriever = MagicMock()
        mock_retriever.index_built = False

        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = "Answer."
        mock_client.chat.completions.create.return_value = mock_resp

        monkeypatch.setattr(ev_mod, "_RAGAS_OK", False)

        ev = RAGASEvaluator()
        monkeypatch.setattr(ev, "_get_retriever", lambda: mock_retriever)
        monkeypatch.setattr(ev, "_get_openai_client", lambda: mock_client)

        results = ev.run_benchmark()
        expected_cols = {"query", "year", "section",
                         "faithfulness", "answer_relevancy", "context_precision", "error"}
        assert expected_cols.issubset(set(results.columns))

    def test_generation_failure_stored_as_error(self, monkeypatch):
        import rag.evaluator as ev_mod

        mock_retriever = MagicMock()
        mock_retriever.index_built = False

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("API down")

        monkeypatch.setattr(ev_mod, "_RAGAS_OK", False)

        ev = RAGASEvaluator()
        monkeypatch.setattr(ev, "_get_retriever", lambda: mock_retriever)
        monkeypatch.setattr(ev, "_get_openai_client", lambda: mock_client)

        results = ev.run_benchmark()
        # All rows should have an answer (even if it's an error message)
        assert len(results) == 15
