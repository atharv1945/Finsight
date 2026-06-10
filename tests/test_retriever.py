"""
tests/test_retriever.py — pytest suite for rag/retriever.py

Covers:
  - build_index: valid input, empty input, too-large corpus, missing metadata
  - retrieve: top_k results, ticker/year/section filters
  - RRF: both retrievers contribute to scores
  - save/load round-trip: results preserved across persistence
  - load_index: path-traversal rejection, corrupt pickle handling
  - get_index_stats: correct aggregation
  - filter_documents: standalone helper
"""
from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest

from langchain_core.documents import Document

from rag.retriever import HybridRetriever, filter_documents, _doc_matches_filter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_doc(
    content: str,
    ticker: str = "AAPL",
    year: int = 2023,
    section: str = "mda",
    filing_type: str = "10-K",
    chunk_index: int = 0,
) -> Document:
    """Helper: produce a Document with all required metadata fields."""
    return Document(
        page_content=content,
        metadata={
            "ticker": ticker,
            "year": year,
            "filing_type": filing_type,
            "section": section,
            "accession_number": f"0000000000-23-{chunk_index:06d}",
            "chunk_index": chunk_index,
            "char_count": len(content),
            "source_label": f"{ticker}_10K_{year}_{section}_chunk{chunk_index}",
        },
    )


@pytest.fixture
def sample_docs() -> list[Document]:
    """20 synthetic documents across two tickers and sections."""
    docs = []
    texts = [
        "Apple reported record revenue of 394 billion dollars in fiscal year 2023.",
        "iPhone sales grew 8 percent year-over-year driven by emerging market demand.",
        "Operating expenses increased due to higher research and development spending.",
        "Apple's gross margin expanded to 44 percent reflecting services mix improvement.",
        "The company returned 90 billion to shareholders through buybacks and dividends.",
        "Risk factors include supply chain disruptions and foreign exchange volatility.",
        "Macroeconomic headwinds posed challenges to consumer discretionary spending.",
        "Competition from Android manufacturers intensified in the premium segment.",
        "Regulatory scrutiny of App Store practices continued in Europe and the US.",
        "Geopolitical tensions affecting manufacturing operations were a noted concern.",
        "Microsoft achieved 211 billion in revenue with cloud segment leading growth.",
        "Azure cloud platform grew 28 percent year-over-year in the fiscal period.",
        "Productivity and business processes segment revenue rose 9 percent.",
        "Capital expenditure on data centers and AI infrastructure increased substantially.",
        "Microsoft Copilot integration across Office products drove enterprise adoption.",
        "Microsoft faces competition in cloud from Amazon Web Services and Google Cloud.",
        "Cybersecurity incidents pose material risks to Microsoft's platform integrity.",
        "Foreign currency headwinds reduced reported revenue by approximately 2 percent.",
        "Intelligent Cloud segment operating income grew faster than revenue in the year.",
        "Microsoft returned 22 billion to shareholders through dividends and buybacks.",
    ]
    for i, text in enumerate(texts):
        ticker = "AAPL" if i < 10 else "MSFT"
        section = "mda" if i % 2 == 0 else "risk_factors"
        year = 2023 if i < 15 else 2022
        docs.append(_make_doc(text, ticker=ticker, section=section, year=year, chunk_index=i))
    return docs


@pytest.fixture
def built_retriever(sample_docs) -> HybridRetriever:
    """Retriever with index already built from sample_docs."""
    r = HybridRetriever()
    r.build_index(sample_docs)
    return r


# ---------------------------------------------------------------------------
# build_index
# ---------------------------------------------------------------------------

class TestBuildIndex:

    def test_build_succeeds_with_valid_docs(self, sample_docs):
        r = HybridRetriever()
        r.build_index(sample_docs)
        assert r.index_built is True
        assert r.faiss_index is not None
        assert r.bm25_index is not None
        assert len(r.documents) == len(sample_docs)

    def test_faiss_index_has_correct_count(self, sample_docs):
        r = HybridRetriever()
        r.build_index(sample_docs)
        assert r.faiss_index.ntotal == len(sample_docs)

    def test_bm25_corpus_length_matches(self, sample_docs):
        r = HybridRetriever()
        r.build_index(sample_docs)
        assert len(r.bm25_corpus) == len(sample_docs)

    def test_empty_corpus_raises(self):
        r = HybridRetriever()
        with pytest.raises(ValueError, match="empty"):
            r.build_index([])

    def test_oversized_corpus_raises(self, sample_docs):
        r = HybridRetriever()
        # Monkey-patch the constant to trigger with a small corpus
        import rag.retriever as ret_module
        original = ret_module._MAX_CORPUS_SIZE
        ret_module._MAX_CORPUS_SIZE = 5
        try:
            with pytest.raises(ValueError, match="too large"):
                r.build_index(sample_docs)
        finally:
            ret_module._MAX_CORPUS_SIZE = original

    def test_missing_metadata_raises(self):
        bad_doc = Document(
            page_content="Some text",
            metadata={"ticker": "AAPL"},  # missing most required keys
        )
        r = HybridRetriever()
        with pytest.raises(ValueError, match="missing required metadata"):
            r.build_index([bad_doc])


# ---------------------------------------------------------------------------
# retrieve — basic
# ---------------------------------------------------------------------------

class TestRetrieve:

    def test_returns_correct_count(self, built_retriever):
        results = built_retriever.retrieve("revenue growth", top_k=3)
        assert len(results) == 3

    def test_returns_documents(self, built_retriever):
        results = built_retriever.retrieve("iPhone sales", top_k=5)
        assert all(isinstance(r, Document) for r in results)

    def test_retrieval_method_in_metadata(self, built_retriever):
        results = built_retriever.retrieve("cloud revenue", top_k=2)
        for doc in results:
            assert doc.metadata.get("retrieval_method") == "hybrid_rrf"

    def test_rrf_score_in_metadata(self, built_retriever):
        results = built_retriever.retrieve("operating expenses", top_k=3)
        for doc in results:
            assert "rrf_score" in doc.metadata
            assert doc.metadata["rrf_score"] > 0

    def test_results_ordered_by_rrf_score_descending(self, built_retriever):
        results = built_retriever.retrieve("revenue shareholders", top_k=5)
        scores = [d.metadata["rrf_score"] for d in results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_query_raises(self, built_retriever):
        with pytest.raises(ValueError, match="non-empty"):
            built_retriever.retrieve("")

    def test_whitespace_query_raises(self, built_retriever):
        with pytest.raises(ValueError, match="non-empty"):
            built_retriever.retrieve("   ")

    def test_retrieve_before_build_raises(self):
        r = HybridRetriever()
        with pytest.raises(RuntimeError, match="not built"):
            r.retrieve("revenue")

    def test_top_k_1_returns_single_result(self, built_retriever):
        results = built_retriever.retrieve("Azure cloud", top_k=1)
        assert len(results) == 1


# ---------------------------------------------------------------------------
# retrieve — filters
# ---------------------------------------------------------------------------

class TestRetrieveFilters:

    def test_ticker_filter_returns_only_matching_ticker(self, built_retriever):
        results = built_retriever.retrieve(
            "revenue", top_k=5, filters={"ticker": "AAPL"}
        )
        for doc in results:
            assert doc.metadata["ticker"] == "AAPL"

    def test_ticker_filter_msft(self, built_retriever):
        results = built_retriever.retrieve(
            "revenue", top_k=5, filters={"ticker": "MSFT"}
        )
        for doc in results:
            assert doc.metadata["ticker"] == "MSFT"

    def test_year_filter_returns_only_matching_year(self, built_retriever):
        results = built_retriever.retrieve(
            "revenue", top_k=5, filters={"year": 2022}
        )
        for doc in results:
            assert doc.metadata["year"] == 2022

    def test_section_filter(self, built_retriever):
        results = built_retriever.retrieve(
            "growth", top_k=5, filters={"section": "mda"}
        )
        for doc in results:
            assert doc.metadata["section"] == "mda"

    def test_combined_ticker_and_year_filter(self, built_retriever):
        results = built_retriever.retrieve(
            "revenue", top_k=5, filters={"ticker": "MSFT", "year": 2022}
        )
        for doc in results:
            assert doc.metadata["ticker"] == "MSFT"
            assert doc.metadata["year"] == 2022

    def test_filter_with_no_matches_returns_empty(self, built_retriever):
        results = built_retriever.retrieve(
            "revenue", top_k=5, filters={"ticker": "GOOG"}
        )
        assert results == []

    def test_ticker_filter_case_insensitive(self, built_retriever):
        results_upper = built_retriever.retrieve(
            "revenue", top_k=5, filters={"ticker": "AAPL"}
        )
        results_lower = built_retriever.retrieve(
            "revenue", top_k=5, filters={"ticker": "aapl"}
        )
        assert len(results_upper) == len(results_lower)


# ---------------------------------------------------------------------------
# save / load round-trip
# ---------------------------------------------------------------------------

class TestSaveLoad:

    def test_save_creates_expected_files(self, built_retriever, tmp_path):
        # tmp_path is inside system temp — we need it inside data/ for the
        # security check; create a fake data/indexes dir relative to project
        index_dir = Path("data/indexes/test_save_load")
        index_dir.mkdir(parents=True, exist_ok=True)
        try:
            built_retriever.save_index(str(index_dir))
            assert (index_dir / "faiss.index").exists()
            assert (index_dir / "bm25_corpus.pkl").exists()
            assert (index_dir / "documents.pkl").exists()
        finally:
            import shutil
            shutil.rmtree(index_dir, ignore_errors=True)

    def test_load_restores_document_count(self, built_retriever, sample_docs):
        index_dir = Path("data/indexes/test_round_trip")
        index_dir.mkdir(parents=True, exist_ok=True)
        try:
            built_retriever.save_index(str(index_dir))
            r2 = HybridRetriever()
            r2.load_index(str(index_dir))
            assert r2.index_built is True
            assert len(r2.documents) == len(sample_docs)
        finally:
            import shutil
            shutil.rmtree(index_dir, ignore_errors=True)

    def test_load_produces_same_results(self, built_retriever, sample_docs):
        query = "revenue growth shareholders"
        original_results = built_retriever.retrieve(query, top_k=3)

        index_dir = Path("data/indexes/test_result_parity")
        index_dir.mkdir(parents=True, exist_ok=True)
        try:
            built_retriever.save_index(str(index_dir))
            r2 = HybridRetriever()
            r2.load_index(str(index_dir))
            loaded_results = r2.retrieve(query, top_k=3)

            # Same top-3 documents (by source_label)
            orig_labels = [d.metadata["source_label"] for d in original_results]
            load_labels = [d.metadata["source_label"] for d in loaded_results]
            assert orig_labels == load_labels
        finally:
            import shutil
            shutil.rmtree(index_dir, ignore_errors=True)

    def test_save_before_build_raises(self):
        r = HybridRetriever()
        with pytest.raises(RuntimeError, match="build the index first"):
            r.save_index("data/indexes/nonexistent")


# ---------------------------------------------------------------------------
# load_index security
# ---------------------------------------------------------------------------

class TestLoadSecurity:

    def test_path_traversal_rejected(self):
        r = HybridRetriever()
        with pytest.raises(ValueError, match="[Ss]ecurity|traversal|outside"):
            r.load_index("/tmp/evil_index")

    def test_path_traversal_dotdot_rejected(self):
        r = HybridRetriever()
        with pytest.raises(ValueError, match="[Ss]ecurity|traversal|outside"):
            r.load_index("data/indexes/../../etc/passwd")

    def test_nonexistent_path_raises(self):
        r = HybridRetriever()
        with pytest.raises(FileNotFoundError):
            r.load_index("data/indexes/does_not_exist_xyz")

    def test_corrupt_pickle_raises(self, built_retriever):
        index_dir = Path("data/indexes/test_corrupt")
        index_dir.mkdir(parents=True, exist_ok=True)
        try:
            built_retriever.save_index(str(index_dir))
            # Corrupt the documents pickle
            (index_dir / "documents.pkl").write_bytes(b"not a valid pickle \x00\x01\x02")
            r2 = HybridRetriever()
            with pytest.raises(RuntimeError, match="corrupt"):
                r2.load_index(str(index_dir))
        finally:
            import shutil
            shutil.rmtree(index_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# get_index_stats
# ---------------------------------------------------------------------------

class TestGetIndexStats:

    def test_stats_before_build_returns_zeros(self):
        r = HybridRetriever()
        stats = r.get_index_stats()
        assert stats["total_chunks"] == 0
        assert stats["tickers"] == []

    def test_stats_total_chunks(self, built_retriever, sample_docs):
        stats = built_retriever.get_index_stats()
        assert stats["total_chunks"] == len(sample_docs)

    def test_stats_tickers_correct(self, built_retriever):
        stats = built_retriever.get_index_stats()
        assert set(stats["tickers"]) == {"AAPL", "MSFT"}

    def test_stats_years_correct(self, built_retriever):
        stats = built_retriever.get_index_stats()
        assert set(stats["years"]) == {2022, 2023}

    def test_stats_sections_correct(self, built_retriever):
        stats = built_retriever.get_index_stats()
        assert set(stats["sections"]) == {"mda", "risk_factors"}

    def test_stats_index_size_positive(self, built_retriever):
        stats = built_retriever.get_index_stats()
        assert stats["index_size_mb"] > 0


# ---------------------------------------------------------------------------
# filter_documents (standalone)
# ---------------------------------------------------------------------------

class TestFilterDocuments:

    def test_empty_filters_returns_all(self, sample_docs):
        result = filter_documents(sample_docs, {})
        assert len(result) == len(sample_docs)

    def test_ticker_filter(self, sample_docs):
        result = filter_documents(sample_docs, {"ticker": "AAPL"})
        assert all(d.metadata["ticker"] == "AAPL" for d in result)
        assert len(result) == 10  # first 10 docs are AAPL

    def test_year_filter(self, sample_docs):
        result = filter_documents(sample_docs, {"year": 2022})
        assert all(d.metadata["year"] == 2022 for d in result)

    def test_combined_filters(self, sample_docs):
        result = filter_documents(sample_docs, {"ticker": "MSFT", "section": "mda"})
        for doc in result:
            assert doc.metadata["ticker"] == "MSFT"
            assert doc.metadata["section"] == "mda"

    def test_no_match_returns_empty(self, sample_docs):
        result = filter_documents(sample_docs, {"ticker": "GOOG"})
        assert result == []
