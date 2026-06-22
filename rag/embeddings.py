"""
rag/embeddings.py — Dense embedding management for FinSight.

Wraps sentence-transformers/all-MiniLM-L6-v2 via SentenceTransformer directly,
bypassing LangChain embedding wrappers entirely.  This avoids the
``langchain_core.pydantic_v1`` import that was removed in langchain-core ≥1.0.

Model is loaded once per process via a class-level singleton to avoid
repeated expensive initialisations.

Public API (unchanged from Phase 1):
    encode(texts)          → np.ndarray  (N, dim), L2-normalised
    embed_documents(docs)  → list[list[float]]   (LangChain Document list)
    embed_query(query)     → list[float]
"""
from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

from utils.logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from langchain_core.documents import Document

_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingManager:
    """Singleton-backed embedding manager using sentence-transformers directly.

    The underlying model is loaded once per Python process and shared across
    all instances of this class.

    Args:
        model_name: HuggingFace model identifier.  Defaults to
                    ``sentence-transformers/all-MiniLM-L6-v2``.
    """

    # Class-level singleton — shared across all instances
    _model_instance: object | None = None
    _model_name_loaded: str | None = None

    def __init__(self, model_name: str = _DEFAULT_MODEL) -> None:
        self._model_name = model_name
        self._st_model = self._get_model(model_name)

    # ------------------------------------------------------------------
    # Singleton loader
    # ------------------------------------------------------------------

    @classmethod
    def _get_model(cls, model_name: str):
        """Return (or create) the shared SentenceTransformer instance."""
        if cls._model_instance is None or cls._model_name_loaded != model_name:
            logger.info("Loading embedding model: %s", model_name)
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
            cls._model_instance = SentenceTransformer(model_name)
            cls._model_name_loaded = model_name
            logger.info("Embedding model loaded: %s", model_name)
        return cls._model_instance

    # ------------------------------------------------------------------
    # Public API — identical contract to the old LangChain wrapper
    # ------------------------------------------------------------------

    def encode(self, texts: list[str]) -> np.ndarray:
        """Batch-encode *texts* into L2-normalised dense vectors.

        Args:
            texts: List of strings to embed.

        Returns:
            ``np.ndarray`` of shape ``(len(texts), embedding_dim)``.
            Vectors are L2-normalised (unit length).

        Raises:
            ValueError: If *texts* is empty.
        """
        if not texts:
            logger.debug("encode() called with empty list — returning empty array.")
            return np.zeros((0, 384), dtype=np.float32)  # MiniLM dim

        logger.debug("Encoding %d texts.", len(texts))
        vectors: np.ndarray = self._st_model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = vectors.astype(np.float32)

        # Belt-and-suspenders normalisation (ST already normalises above)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vectors /= norms  # CR-FIX: antipattern-embeddings-98 use augmented assign '/='


        logger.debug("Encoded %d texts → shape %s", len(texts), vectors.shape)
        return vectors

    def embed_documents(self, docs: "list[Document]") -> list[list[float]]:
        """Extract ``page_content`` from *docs* and return embeddings.

        Args:
            docs: LangChain :class:`Document` objects (or any object with
                  a ``page_content`` attribute).

        Returns:
            List of embedding vectors (as ``list[float]``), one per document.
        """
        if not docs:
            logger.debug("embed_documents() called with empty list.")
            return []

        texts = [doc.page_content for doc in docs]
        vectors = self.encode(texts)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string.

        Args:
            query: User query text.

        Returns:
            Embedding vector as ``list[float]``.

        Raises:
            ValueError: If *query* is empty.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        logger.debug("Embedding query of length %d chars.", len(query))
        vectors = self.encode([query])
        return vectors[0].tolist()

    @property
    def model_name(self) -> str:
        """Name of the loaded embedding model."""
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        """Embedding dimensionality (inferred from a test encode)."""
        test = self.encode(["dim check"])
        return int(test.shape[1])
