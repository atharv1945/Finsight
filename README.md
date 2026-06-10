# FinSight — Agentic SEC Filing Intelligence System

> **Phase 0 Scaffold** — Security-first foundations in place. Full functionality arrives in Phases 1–5.

---

## Overview

FinSight is an agentic RAG system for analysing SEC EDGAR filings (10-K / 10-Q).
It combines dense + sparse retrieval, LLM-powered synthesis, and structured output generation.

## Architecture (Phases)

| Phase | Module | Responsibility |
|-------|--------|----------------|
| 0 | scaffold | Project structure, config, security utilities |
| 1 | `rag/ingestion.py`, `rag/embeddings.py` | EDGAR fetching, chunking, embedding |
| 2 | `rag/retriever.py` | Hybrid BM25 + FAISS retrieval |
| 3 | `rag/nlp.py` | Named entity extraction, financial NLP |
| 4 | `rag/agent.py` | LangGraph agentic orchestration |
| 5 | `rag/output.py`, `rag/evaluator.py` | Report generation, RAGAS evaluation |

## Quick Start

```bash
# 1. Clone and enter project
cd finsight

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your OPENAI_API_KEY and SEC_USER_AGENT

# 5. Run application
streamlit run app.py
```

## Security Notes

- **Never** commit `.env` — secrets are loaded exclusively via `config.py`
- SEC EDGAR requires a valid `User-Agent` header (`SEC_USER_AGENT` env var)
- Rate limiter caps requests at 8/sec (EDGAR ToS limit: 10/sec)
- All user input is sanitised through `utils/validators.py` before use

## Running Tests

```bash
venv\Scripts\activate
pytest tests/ -v
```

## Project Structure

```
finsight/
├── app.py              # Streamlit UI entry point
├── config.py           # Centralised config + env loading
├── requirements.txt    # Pinned dependencies
├── .env.example        # Environment variable template
├── rag/                # Core RAG pipeline modules
├── utils/              # Shared utilities (logging, rate limiting, validation)
├── data/               # Indexes, cache, exports (git-ignored)
└── tests/              # pytest test suite
```
