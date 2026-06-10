"""
rag/ingestion.py — SEC filing parsing, section classification, and semantic chunking.

Pipeline stages:
  1. parse_filing()   — HTML/PDF → clean text
  2. classify_sections() — regex → section dict
  3. chunk_filing()   — SemanticChunker → LangChain Documents

Security rules:
  - Filing text is never logged (only metadata).
  - Parsed text > 10 MB is truncated with a warning.
  - Input paths are validated to exist before reading.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Optional heavy imports — guard to give clear errors
# ---------------------------------------------------------------------------
try:
    import fitz  # PyMuPDF
    _FITZ_OK = True
except ImportError:
    _FITZ_OK = False
    logger.warning("PyMuPDF (fitz) not installed — PDF parsing unavailable.")

try:
    from bs4 import BeautifulSoup
    _BS4_OK = True
except ImportError:
    _BS4_OK = False
    logger.warning("BeautifulSoup4 not installed — HTML parsing unavailable.")

try:
    from langchain_experimental.text_splitter import SemanticChunker
    _LANGCHAIN_OK = True
except ImportError:
    SemanticChunker = None  # type: ignore[assignment,misc]
    _LANGCHAIN_OK = True

from langchain_core.documents import Document
from rag.embeddings import EmbeddingManager


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_TEXT_BYTES = 10 * 1024 * 1024   # 10 MB hard cap on parsed text
_MIN_CHUNK_CHARS = 100                # skip chunks below this size
_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# SEC 10-K / 10-Q standard section patterns (case-insensitive)
_SECTION_PATTERNS: dict[str, re.Pattern] = {
    "business":    re.compile(r"item\s+1[^a\d].*?business", re.IGNORECASE),
    "risk_factors": re.compile(r"item\s+1\s*a.*?risk\s+factor", re.IGNORECASE),
    "mda":         re.compile(r"item\s+7[^a\d].*?management.{0,30}discussion", re.IGNORECASE),
    "market_risk": re.compile(r"item\s+7\s*a.*?quantitative", re.IGNORECASE),
    "financials":  re.compile(r"item\s+8[^a\d].*?financial\s+statement", re.IGNORECASE),
}

# Ordered section keys for boundary slicing
_SECTION_ORDER = ["business", "risk_factors", "mda", "market_risk", "financials"]


class FilingIngestionPipeline:
    """End-to-end ingestion: parse → classify → chunk SEC filings.

    Args:
        embed_model: HuggingFace model name for semantic chunking.
    """

    def __init__(self, embed_model: str = _EMBED_MODEL) -> None:
        self._embed_model = embed_model
        self._embeddings: Optional[object] = None   # lazy-loaded

    # ------------------------------------------------------------------
    # Stage 1 — Parse
    # ------------------------------------------------------------------

    def parse_filing(
        self,
        file_path: str,
        ticker: str,
        year: int,
        filing_type: str,
    ) -> str:
        """Parse a filing file to clean plain text.

        Supports ``.htm`` / ``.html`` (BeautifulSoup) and ``.pdf`` (PyMuPDF).
        Text files (``.txt``) are read directly.

        Args:
            file_path:   Absolute or relative path to the downloaded filing.
            ticker:      Company ticker (for logging only).
            year:        Filing year (for logging only).
            filing_type: ``'10-K'`` or ``'10-Q'`` (for logging only).

        Returns:
            Cleaned plain-text string (≤ 10 MB).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Filing file not found: {file_path}")

        suffix = path.suffix.lower()
        logger.info(
            "Parsing filing: ticker=%s year=%d type=%s format=%s size=%.1f KB",
            ticker, year, filing_type, suffix, path.stat().st_size / 1024,
        )

        if suffix in {".htm", ".html"}:
            text = self._parse_html(path)
        elif suffix == ".pdf":
            text = self._parse_pdf(path)
        else:
            # Plain text / .txt fallback
            text = path.read_text(encoding="utf-8", errors="replace")

        text = self._normalise_whitespace(text)

        # Security: hard cap at 10 MB
        encoded = text.encode("utf-8")
        if len(encoded) > _MAX_TEXT_BYTES:
            logger.warning(
                "Parsed text for %s %d exceeds 10 MB (%.1f MB). Truncating.",
                ticker, year, len(encoded) / 1024 / 1024,
            )
            text = encoded[:_MAX_TEXT_BYTES].decode("utf-8", errors="ignore")

        logger.debug(
            "Parsed filing: ticker=%s year=%d chars=%d", ticker, year, len(text)
        )
        return text

    def _parse_html(self, path: Path) -> str:
        if not _BS4_OK:
            raise RuntimeError("BeautifulSoup4 is required for HTML parsing.")

        raw = path.read_text(encoding="utf-8", errors="replace")
        # SEC filings are often XHTML — use the xml parser to avoid warnings
        is_xhtml = "<?xml" in raw[:500] or "xhtml" in raw[:500].lower()
        parser = "xml" if is_xhtml else "lxml"
        soup = BeautifulSoup(raw, parser)

        # Remove non-content tags
        for tag in soup.find_all(["script", "style", "head", "meta", "link"]):
            tag.decompose()

        # Extract table text separately so it isn't lost
        table_texts: list[str] = []
        for table in soup.find_all("table"):
            rows = []
            for row in table.find_all("tr"):
                cells = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                table_texts.append("\n".join(rows))
            table.decompose()

        body = soup.find("body")
        main_text = body.get_text(separator="\n") if body else soup.get_text(separator="\n")

        # Append table content at end
        if table_texts:
            main_text = main_text + "\n\n[TABLES]\n\n" + "\n\n".join(table_texts)

        return main_text

    def _parse_pdf(self, path: Path) -> str:
        if not _FITZ_OK:
            raise RuntimeError("PyMuPDF (fitz) is required for PDF parsing.")

        pages: list[str] = []
        with fitz.open(str(path)) as doc:
            for i, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                if page_text.strip():
                    pages.append(f"[Page {i}]\n{page_text}")

        return "\n\n".join(pages)

    @staticmethod
    def _normalise_whitespace(text: str) -> str:
        """Collapse excess blank lines and strip per-line leading/trailing space."""
        lines = [line.rstrip() for line in text.splitlines()]
        # Collapse runs of >2 blank lines into exactly 2
        normalised: list[str] = []
        blank_run = 0
        for line in lines:
            if line == "":
                blank_run += 1
                if blank_run <= 2:
                    normalised.append("")
            else:
                blank_run = 0
                normalised.append(line)
        return "\n".join(normalised).strip()

    # ------------------------------------------------------------------
    # Stage 2 — Section Classification
    # ------------------------------------------------------------------

    def classify_sections(self, text: str) -> dict[str, str]:
        """Split filing text into standard 10-K/10-Q sections using regex anchors.

        Searches for SEC standard item headings and slices the text between
        consecutive matches. Missing sections are returned as empty strings.

        Args:
            text: Full cleaned filing text.

        Returns:
            Dict with keys: ``business, risk_factors, mda, market_risk, financials``.
        """
        # Find match positions for each section header
        positions: dict[str, int] = {}
        for key, pattern in _SECTION_PATTERNS.items():
            match = pattern.search(text)
            if match:
                positions[key] = match.start()
            else:
                logger.debug("Section '%s' not found in filing text.", key)

        # Sort found sections by position
        found_ordered = sorted(positions.items(), key=lambda x: x[1])

        sections: dict[str, str] = {k: "" for k in _SECTION_ORDER}
        for i, (key, start) in enumerate(found_ordered):
            # Section ends at the start of the next found section, or end of text
            if i + 1 < len(found_ordered):
                end = found_ordered[i + 1][1]
            else:
                end = len(text)
            sections[key] = text[start:end].strip()

        found_keys = list(positions.keys())
        logger.debug(
            "Classified sections: found=%s missing=%s",
            found_keys,
            [k for k in _SECTION_ORDER if k not in positions],
        )
        return sections

    # ------------------------------------------------------------------
    # Stage 3 — Semantic Chunking
    # ------------------------------------------------------------------

    def _get_embeddings(self) -> EmbeddingManager:
        """Return the EmbeddingManager singleton (SentenceTransformer-backed)."""
        if self._embeddings is None:
            logger.info("Initialising EmbeddingManager for chunking.")
            self._embeddings = EmbeddingManager(model_name=self._embed_model)
            logger.info("EmbeddingManager ready.")
        return self._embeddings

    def chunk_filing(
        self,
        sections: dict[str, str],
        ticker: str,
        year: int,
        filing_type: str,
        accession: str,
    ) -> list:
        """Semantically chunk each section independently into LangChain Documents.

        Uses ``SemanticChunker`` with percentile-based breakpoints so that
        chunks never cross section boundaries.

        Args:
            sections:     Output of :meth:`classify_sections`.
            ticker:       Company ticker.
            year:         Filing year.
            filing_type:  ``'10-K'`` or ``'10-Q'``.
            accession:    Accession number (for metadata).

        Returns:
            Flat list of :class:`langchain.schema.Document` objects.
        """
        # No LangChain check needed — EmbeddingManager is always available
        embeddings = self._get_embeddings()

        # Initialise SemanticChunker
        if SemanticChunker is None:
            # Fallback: use simple character splitter if experimental not available
            logger.warning(
                "SemanticChunker not available — falling back to fixed-size chunker."
            )
            chunker = self._fallback_chunker()
        else:
            chunker = SemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=90,
            )

        all_docs: list = []
        chunk_global_index = 0

        for section_name, section_text in sections.items():
            if not section_text.strip():
                logger.debug("Skipping empty section '%s'.", section_name)
                continue

            logger.info(
                "Chunking section '%s': ticker=%s year=%d chars=%d",
                section_name, ticker, year, len(section_text),
            )

            try:
                raw_chunks = chunker.create_documents([section_text])
            except Exception as exc:
                logger.error(
                    "Chunking failed for section '%s' (ticker=%s year=%d): %s",
                    section_name, ticker, year, exc,
                )
                continue

            section_chunk_index = 0
            for chunk in raw_chunks:
                content = chunk.page_content.strip()
                char_count = len(content)

                if char_count < _MIN_CHUNK_CHARS:
                    logger.debug(
                        "Skipping tiny chunk (section=%s chars=%d).",
                        section_name, char_count,
                    )
                    continue

                source_label = (
                    f"{ticker}_{filing_type.replace('-', '')}_{year}"
                    f"_{section_name}_chunk{section_chunk_index}"
                )
                metadata = {
                    "ticker": ticker,
                    "year": year,
                    "filing_type": filing_type,
                    "section": section_name,
                    "accession_number": accession,
                    "chunk_index": chunk_global_index,
                    "section_chunk_index": section_chunk_index,
                    "char_count": char_count,
                    "source_label": source_label,
                }
                all_docs.append(Document(page_content=content, metadata=metadata))
                section_chunk_index += 1
                chunk_global_index += 1

        logger.info(
            "Chunking complete: ticker=%s year=%d total_chunks=%d",
            ticker, year, len(all_docs),
        )
        return all_docs

    @staticmethod
    def _fallback_chunker():
        """Simple fixed-size chunker when SemanticChunker is unavailable."""
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        return RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""],
        )
