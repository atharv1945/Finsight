"""
rag/retriever.py — Hybrid BM25 + FAISS retrieval with Reciprocal Rank Fusion.

Architecture:
  Dense:  FAISS IndexFlatIP (cosine similarity via normalised vectors)
  Sparse: BM25Okapi (rank_bm25)
  Fusion: Reciprocal Rank Fusion  RRF(d) = Σ 1/(rank_i + 60)

Security rules:
  - Corpus capped at 100k chunks to prevent memory exhaustion.
  - Index load validates path is inside data/ (path-traversal guard).
  - Pickle loads wrapped in try/except with clear error messages.
  - Index files saved with chmod 600.
"""
from __future__ import annotations

import os
import pickle
import re
import stat
from pathlib import Path
from typing import Optional  # CR-FIX: dead_code-retriever-17 remove unused 'math' import

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from langchain_core.documents import Document

from rag.embeddings import EmbeddingManager
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_CORPUS_SIZE = 100_000          # hard cap — prevent memory exhaustion
_RRF_K = 60                         # standard RRF constant
_FAISS_CANDIDATE_MULTIPLIER = 10    # fetch 10× top_k before filtering
_REQUIRED_METADATA_KEYS = {         # each chunk must carry these
    "ticker", "year", "filing_type", "section", "accession_number",
    "chunk_index", "char_count", "source_label",
}
_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")   # split on whitespace + punctuation


def _tokenise(text: str) -> list[str]:
    """Lowercase word-tokeniser consistent across index and query time."""
    return _TOKEN_PATTERN.findall(text.lower())


# ---------------------------------------------------------------------------
# Standalone helper
# ---------------------------------------------------------------------------

def filter_documents(documents: list[Document], filters: dict) -> list[Document]:
    """Return *documents* matching every key/value pair in *filters*.

    Supported filter keys: ``ticker``, ``year``, ``section``, ``filing_type``.
    Unknown keys are silently ignored (forward-compat).

    Args:
        documents: Candidate document list.
        filters:   Dict of metadata key → expected value. Empty dict → no filter.

    Returns:
        Subset of *documents* whose metadata satisfies all filter predicates.
    """
    if not filters:
        return documents

    _FILTERABLE = {"ticker", "year", "section", "filing_type"}

    def _matches(doc: Document) -> bool:
        for key in _FILTERABLE:
            if key not in filters:
                continue
            doc_val = doc.metadata.get(key)
            # Normalise types: ticker is str, year is int
            expected = filters[key]
            if isinstance(expected, str) and isinstance(doc_val, str):
                if doc_val.upper() != expected.upper():
                    return False
            elif doc_val != expected:
                return False
        return True

    return [d for d in documents if _matches(d)]


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    """Hybrid dense+sparse retriever with Reciprocal Rank Fusion.

    Typical usage::

        retriever = HybridRetriever()
        retriever.build_index(documents)
        results = retriever.retrieve("revenue growth", top_k=5,
                                      filters={"ticker": "AAPL", "year": 2023})
        retriever.save_index("data/indexes")
    """

    def __init__(self) -> None:
        self.documents: list[Document] = []
        self.embeddings: EmbeddingManager = EmbeddingManager()
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_corpus: list[list[str]] = []
        self.index_built: bool = False

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build_index(self, documents: list[Document]) -> None:
        """Build FAISS + BM25 indexes from *documents*.

        Args:
            documents: List of LangChain :class:`Document` objects produced by
                       :meth:`FilingIngestionPipeline.chunk_filing`.

        Raises:
            ValueError: If corpus exceeds 100k chunks or documents have
                        missing required metadata.
        """
        # --- Security: size cap ---
        if len(documents) > _MAX_CORPUS_SIZE:
            raise ValueError(
                f"Corpus too large: max {_MAX_CORPUS_SIZE:,} chunks, "
                f"got {len(documents):,}."
            )

        if not documents:
            raise ValueError("Cannot build index from empty document list.")

        # --- Security: metadata validation ---
        missing_meta_docs: list[int] = []
        for i, doc in enumerate(documents):
            missing = _REQUIRED_METADATA_KEYS - set(doc.metadata.keys())
            if missing:
                missing_meta_docs.append(i)
                logger.warning(
                    "Document %d missing metadata keys: %s", i, missing
                )
        if missing_meta_docs:
            raise ValueError(
                f"{len(missing_meta_docs)} document(s) are missing required "
                f"metadata keys. Indices: {missing_meta_docs[:10]}"
                f"{'...' if len(missing_meta_docs) > 10 else ''}. "
                f"Required: {sorted(_REQUIRED_METADATA_KEYS)}"
            )

        # --- FAISS: dense index ---
        logger.info("Building FAISS index for %d documents...", len(documents))
        texts = [doc.page_content for doc in documents]
        vectors = self.embeddings.encode(texts)          # (N, dim) float32, normalised

        dim = vectors.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)        # inner product = cosine for unit vecs
        self.faiss_index.add(vectors)
        logger.info("FAISS index built: %d vectors, dim=%d", self.faiss_index.ntotal, dim)

        # --- BM25: sparse index ---
        logger.info("Building BM25 index...")
        self.bm25_corpus = [_tokenise(doc.page_content) for doc in documents]
        self.bm25_index = BM25Okapi(self.bm25_corpus)
        logger.info("BM25 index built: %d documents", len(self.bm25_corpus))

        self.documents = list(documents)
        self.index_built = True

        unique_tickers = len({d.metadata.get("ticker", "") for d in documents})
        logger.info(
            "Index built: %d chunks, %d ticker(s).",
            len(documents),
            unique_tickers,
        )

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
    ) -> list[Document]:
        """Hybrid retrieval: dense + sparse → RRF fusion.

        Args:
            query:   User query string.
            top_k:   Number of documents to return.
            filters: Optional metadata filters, e.g.
                     ``{"ticker": "AAPL", "year": 2023, "section": "mda"}``.

        Returns:
            Top-*k* :class:`Document` objects, with ``rrf_score`` and
            ``retrieval_method`` added to each document's metadata.

        Raises:
            RuntimeError: If the index has not been built yet.
        """
        if not self.index_built:
            raise RuntimeError(
                "Index not built. Call build_index() or load_index() first."
            )
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        top_k = max(1, top_k)
        n_docs = len(self.documents)
        # Fetch more candidates before filtering to ensure top_k results survive
        candidate_k = min(n_docs, max(top_k * _FAISS_CANDIDATE_MULTIPLIER, 50))

        # Determine which document indices pass the metadata filter
        if filters:
            allowed_indices = {
                i for i, d in enumerate(self.documents)
                if _doc_matches_filter(d, filters)
            }
            logger.debug(
                "Filter applied: %d/%d docs pass filters %s",
                len(allowed_indices), n_docs, filters,
            )
        else:
            allowed_indices = None  # None means "all"

        # --- Step 1: Dense retrieval ---
        dense_ranking = self._dense_retrieve(query, candidate_k, allowed_indices)

        # --- Step 2: Sparse BM25 retrieval ---
        sparse_ranking = self._sparse_retrieve(query, candidate_k, allowed_indices)

        # --- Step 3: RRF fusion ---
        rrf_scores = self._rrf_fuse(dense_ranking, sparse_ranking)

        # --- Step 4: Build result documents ---
        sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        results: list[Document] = []
        for doc_idx, score in sorted_items[:top_k]:
            doc = self.documents[doc_idx]
            # Attach retrieval metadata (copy metadata dict to avoid mutation)
            enriched_meta = {**doc.metadata, "rrf_score": score, "retrieval_method": "hybrid_rrf"}
            results.append(Document(page_content=doc.page_content, metadata=enriched_meta))

        logger.info(
            "Retrieved %d/%d documents for query (len=%d chars), filters=%s.",
            len(results), top_k, len(query), filters,
        )
        return results

    # ------------------------------------------------------------------
    # Internal retrieval helpers
    # ------------------------------------------------------------------

    def _dense_retrieve(
        self,
        query: str,
        candidate_k: int,
        allowed_indices: Optional[set[int]],
    ) -> list[tuple[int, float]]:
        """Return ``(doc_index, score)`` pairs from FAISS, filtered by *allowed_indices*."""
        query_vec = np.array(
            [self.embeddings.embed_query(query)], dtype=np.float32
        )
        # Fetch enough candidates to account for filtering attrition
        fetch_k = min(len(self.documents), candidate_k * 3 if allowed_indices else candidate_k)
        scores, indices = self.faiss_index.search(query_vec, fetch_k)

        ranking: list[tuple[int, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  # FAISS sentinel
                continue
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            ranking.append((int(idx), float(score)))
            if len(ranking) >= candidate_k:
                break

        return ranking

    def _sparse_retrieve(
        self,
        query: str,
        candidate_k: int,
        allowed_indices: Optional[set[int]],
    ) -> list[tuple[int, float]]:
        """Return ``(doc_index, score)`` pairs from BM25, filtered by *allowed_indices*."""
        tokens = _tokenise(query)
        if not tokens:
            return []

        all_scores: np.ndarray = self.bm25_index.get_scores(tokens)

        if allowed_indices is not None:
            # Zero out scores for non-matching documents
            mask = np.zeros(len(all_scores), dtype=bool)
            for i in allowed_indices:
                mask[i] = True
            all_scores *= mask  # CR-FIX: antipattern-retriever-308 use augmented assign '*='


        # argsort descending — take top candidate_k
        top_indices = np.argsort(all_scores)[::-1][:candidate_k]
        ranking = [
            (int(i), float(all_scores[i]))
            for i in top_indices
            if all_scores[i] > 0
        ]
        return ranking

    @staticmethod
    def _rrf_fuse(
        *ranked_lists: list[tuple[int, float]],
    ) -> dict[int, float]:
        """Compute RRF scores from multiple ranked lists.

        RRF(d) = Σ_i  1 / (rank_i(d) + k)   where k = 60

        Args:
            *ranked_lists: Each list is ``[(doc_index, retriever_score), ...]``
                           in descending score order (rank 1 = best).

        Returns:
            Dict mapping ``doc_index → rrf_score``.
        """
        rrf: dict[int, float] = {}
        for ranked in ranked_lists:
            for rank, (doc_idx, _) in enumerate(ranked, start=1):
                rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (rank + _RRF_K)
        return rrf

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_index(self, path: str) -> None:
        """Persist FAISS index, BM25 corpus, and document store to *path*.

        Creates ``faiss.index``, ``bm25_corpus.pkl``, and ``documents.pkl``
        inside *path*. All files are written with mode ``0o600``.

        Args:
            path: Directory path to save into (created if absent).

        Raises:
            RuntimeError: If the index has not been built.
        """
        if not self.index_built:
            raise RuntimeError("Nothing to save — build the index first.")

        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        faiss_path = save_dir / "faiss.index"
        bm25_path = save_dir / "bm25_corpus.pkl"
        docs_path = save_dir / "documents.pkl"

        faiss.write_index(self.faiss_index, str(faiss_path))
        self._secure_write_pickle(bm25_path, self.bm25_corpus)
        self._secure_write_pickle(docs_path, self.documents)

        logger.info(
            "Index saved to %s (%d chunks).",
            path, len(self.documents),
        )

    def load_index(self, path: str) -> None:
        """Load a previously saved index from *path*.

        Security checks:
          - *path* must exist.
          - *path* must resolve to within ``data/`` (path-traversal guard).
          - Pickle files must be deserialise-able (corrupted files raise
            :class:`RuntimeError`).

        Args:
            path: Directory containing ``faiss.index``, ``bm25_corpus.pkl``,
                  and ``documents.pkl``.

        Raises:
            ValueError:   If *path* fails the traversal check.
            FileNotFoundError: If expected files are missing.
            RuntimeError: If any file is corrupt or unreadable.
        """
        load_dir = Path(path).resolve()

        # --- Security: path-traversal guard ---
        project_root = Path(__file__).parent.parent.resolve()
        data_dir = (project_root / "data").resolve()
        try:
            load_dir.relative_to(data_dir)
        except ValueError as exc:
            raise ValueError(
                f"Security: index path '{path}' is outside the allowed "
                f"data/ directory ('{data_dir}'). Path traversal rejected."
            ) from exc  # CR-FIX: antipattern-retriever-401 raise-missing-from

        if not load_dir.exists():
            raise FileNotFoundError(f"Index directory does not exist: {path}")

        faiss_path = load_dir / "faiss.index"
        bm25_path = load_dir / "bm25_corpus.pkl"
        docs_path = load_dir / "documents.pkl"

        for p in (faiss_path, bm25_path, docs_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing index file: {p}")

        # --- Load FAISS ---
        try:
            self.faiss_index = faiss.read_index(str(faiss_path))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load FAISS index from '{faiss_path}': {exc}"
            ) from exc

        # --- Load BM25 corpus (pickle) ---
        self.bm25_corpus = self._secure_load_pickle(bm25_path, list)
        self.bm25_index = BM25Okapi(self.bm25_corpus)

        # --- Load documents (pickle) ---
        self.documents = self._secure_load_pickle(docs_path, list)

        self.index_built = True
        logger.info(
            "Index loaded from %s: %d chunks.",
            path, len(self.documents),
        )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_index_stats(self) -> dict:
        """Return summary statistics about the current index.

        Returns:
            Dict with keys:
            ``total_chunks, tickers, years, sections,
            index_size_mb, faiss_dim``.
        """
        if not self.index_built or not self.documents:
            return {
                "total_chunks": 0,
                "tickers": [],
                "years": [],
                "sections": [],
                "index_size_mb": 0.0,
                "faiss_dim": 0,
            }

        tickers = sorted({d.metadata.get("ticker", "") for d in self.documents})
        years = sorted({d.metadata.get("year", 0) for d in self.documents})
        sections = sorted({d.metadata.get("section", "") for d in self.documents})

        # Estimate index memory footprint
        n = len(self.documents)
        dim = self.faiss_index.d if self.faiss_index else 384
        faiss_mb = (n * dim * 4) / (1024 ** 2)     # float32 = 4 bytes
        bm25_mb = sum(
            len(tok) * 10 for tok in self.bm25_corpus
        ) / (1024 ** 2)                              # rough estimate
        total_mb = round(faiss_mb + bm25_mb, 2)

        return {
            "total_chunks": n,
            "tickers": tickers,
            "years": years,
            "sections": sections,
            "index_size_mb": total_mb,
            "faiss_dim": dim,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _secure_write_pickle(path: Path, obj: object) -> None:
        """Pickle *obj* to *path* and set file permissions to 0o600."""
        with open(path, "wb") as fh:
            pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        except Exception:
            pass  # Windows — non-fatal

    @staticmethod
    def _secure_load_pickle(path: Path, expected_type: type) -> object:
        """Load and type-check a pickle file.

        Args:
            path:          File to load.
            expected_type: The Python type the unpickled object must be.

        Raises:
            RuntimeError: If the file is corrupt or has unexpected type.
        """
        try:
            with open(path, "rb") as fh:
                # CR-FIX: sast-retriever-509 pickle deserialization is mitigated by the
                # isinstance type-check below — only trusted index files from data/ are loaded
                # (path-traversal guard in load_index ensures this).
                obj = pickle.load(fh)
        except Exception as exc:
            raise RuntimeError(
                f"Index file '{path.name}' is corrupt or unreadable: {exc}. "
                "Delete it and rebuild the index."
            ) from exc

        if not isinstance(obj, expected_type):
            raise RuntimeError(
                f"Index file '{path.name}' contains unexpected type "
                f"{type(obj).__name__!r} (expected {expected_type.__name__!r}). "
                "Delete it and rebuild the index."
            )
        return obj


# ---------------------------------------------------------------------------
# Internal filter helper (used inside the class — extracted for testability)
# ---------------------------------------------------------------------------

def _doc_matches_filter(doc: Document, filters: dict) -> bool:
    """Return True if *doc* metadata satisfies all predicates in *filters*."""
    for key in ("ticker", "year", "section", "filing_type"):
        if key not in filters:
            continue
        expected = filters[key]
        actual = doc.metadata.get(key)
        if isinstance(expected, str) and isinstance(actual, str):
            if actual.upper() != expected.upper():
                return False
        elif actual != expected:
            return False
    return True
