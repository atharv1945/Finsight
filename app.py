"""
FinSight — Phase 6: Streamlit frontend.

Three-tab UI:
  1. 💬 Intelligence Chat  — multi-turn ReAct agent
  2. 📊 KPI Dashboard      — FinBERT sentiment + KPI delta table
  3. 📥 Export Brief       — PDF / JSON analyst brief download

Security:
  - Config validated on startup; app halts with clear error if .env missing.
  - All ticker / year / query inputs validated before any backend call.
  - No API keys or file contents are displayed in the UI.
  - Export filename sanitised to alphanumeric+underscore before disk write.
"""
from __future__ import annotations

import re
import traceback
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page config — MUST be the very first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinSight — SEC Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Security: validate configuration before rendering anything else
# ─────────────────────────────────────────────────────────────────────────────
try:
    from config import cfg  # triggers env-var validation on import
    if cfg is None:
        raise EnvironmentError(
            "Required environment variables OPENAI_API_KEY and/or "
            "SEC_USER_AGENT are missing or empty."
        )
    # Probe the required keys explicitly
    _ = cfg.openai_api_key
    _ = cfg.sec_user_agent
except EnvironmentError as _cfg_err:
    st.error(f"⚠️ **Configuration error:** {_cfg_err}")
    st.info(
        "**Fix:** Copy `.env.example` → `.env` and fill in your "
        "`OPENAI_API_KEY` and `SEC_USER_AGENT` values, then restart the app."
    )
    st.stop()

from utils.logger import get_logger
from utils.validators import validate_ticker, validate_year_range, validate_query

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — premium dark theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global typography ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1117 0%, #1a1d2e 100%);
        border-right: 1px solid rgba(255,255,255,0.07);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* ── Sidebar title ── */
    .sidebar-brand { font-size: 1.4rem; font-weight: 700; letter-spacing: -0.5px; }
    .sidebar-caption { font-size: 0.72rem; color: #94a3b8 !important; letter-spacing: 0.08em; text-transform: uppercase; }

    /* ── Tab headers ── */
    [data-testid="stTabs"] button {
        font-weight: 600;
        font-size: 0.88rem;
        letter-spacing: 0.02em;
    }

    /* ── Chat bubbles ── */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 4px 8px;
        margin-bottom: 4px;
    }

    /* ── Metric badge strip ── */
    .metric-row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 1rem; }
    .metric-chip {
        background: rgba(99,102,241,0.12);
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 8px;
        padding: 6px 14px;
        font-size: 0.82rem;
        font-weight: 500;
        color: #a5b4fc;
    }

    /* ── Confidence badges ── */
    .badge-high   { color: #4ade80; font-weight: 600; }
    .badge-medium { color: #fb923c; font-weight: 600; }
    .badge-low    { color: #f87171; font-weight: 600; }
    .badge-unknown{ color: #94a3b8; font-weight: 600; }

    /* ── Fetch button glow ── */
    [data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(99,102,241,0.4) !important;
        transition: box-shadow 0.2s;
    }
    [data-testid="baseButton-primary"]:hover {
        box-shadow: 0 6px 25px rgba(99,102,241,0.6) !important;
    }

    /* ── Expander subtle border ── */
    [data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,0.06) !important;
        border-radius: 10px !important;
    }

    /* ── Download button ── */
    [data-testid="baseButton-secondary"] {
        background: linear-gradient(135deg, #0ea5e9, #06b6d4) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 8px !important;
    }

    /* ── DataFrames ── */
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Lazy backend loader — cached per session to avoid re-importing heavy modules
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _load_agent():
    from rag.agent import FinSightAgent
    return FinSightAgent()


@st.cache_resource(show_spinner=False)
def _load_edgar_client():
    from utils.edgar_client import EDGARClient
    return EDGARClient()


@st.cache_resource(show_spinner=False)
def _load_pipeline():
    from rag.ingestion import FilingIngestionPipeline
    return FilingIngestionPipeline()


@st.cache_resource(show_spinner=False)
def _load_retriever():
    from rag.retriever import HybridRetriever
    return HybridRetriever()


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULTS: dict = {
    "chat_history":    [],          # [(user_str, result_dict)]
    "loaded_tickers":  {},          # {ticker: {years: [], chunk_count: int}}
    "kpi_data":        {},          # {ticker: {kpi: df, sentiment: dict}}
    "last_answer":     {},          # last agent result dict
    "fetch_log":       [],          # per-year fetch status messages
}

for _key, _val in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_filename(name: str) -> str:
    """Strip everything except alphanumerics and underscores from *name*."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


def _render_confidence(conf: str) -> str:
    css = {
        "High":   "badge-high",
        "Medium": "badge-medium",
        "Low":    "badge-low",
    }.get(conf, "badge-unknown")
    return f'<span class="{css}">● {conf} confidence</span>'


def _render_sources(sources: list[dict]) -> None:
    """Render a collapsible sources expander."""
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
        for src in sources:
            ticker = src.get("ticker", "?")
            year   = src.get("year", "?")
            section = src.get("section", "?")
            preview = src.get("chunk_preview", "")[:150]
            st.caption(f"**[{ticker} · {year} · {section}]** {preview}…")


def _render_trace(trace: list[dict]) -> None:
    """Render the agent's reasoning trace in a collapsible expander."""
    if not trace:
        return
    with st.expander("🧠 Agent Reasoning Trace", expanded=False):
        for step in trace:
            n       = step.get("step", "?")
            action  = step.get("action", "")
            thought = step.get("thought", "")
            obs     = step.get("observation", "")
            st.markdown(f"**Step {n}** · `{action}`")
            if thought:
                st.caption(f"💭 {thought}")
            if obs:
                st.caption(f"🔍 {obs[:300]}")
            st.divider()


def _render_answer_block(result: dict) -> None:
    """Render answer + sources + confidence + trace."""
    st.write(result.get("answer", ""))
    _render_sources(result.get("sources", []))
    st.markdown(
        _render_confidence(result.get("confidence", "Unknown")),
        unsafe_allow_html=True,
    )
    _render_trace(result.get("reasoning_trace", []))
    calls = result.get("tool_calls_used", 0)
    if calls:
        st.caption(f"🔧 {calls} tool call{'s' if calls != 1 else ''} used")


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="sidebar-brand">📄 FinSight</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">SEC Filing Intelligence</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Ticker input ─────────────────────────────────────────────────────────
    ticker_input: str = st.text_input(
        "Company Ticker",
        placeholder="e.g. AAPL, GS, JPM",
        max_chars=5,
        help="1–5 letter stock ticker (letters only).",
    )

    # ── Year range ───────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    start_year: int = col1.number_input("From", min_value=1993, max_value=2024, value=2020, step=1)
    end_year:   int = col2.number_input("To",   min_value=1993, max_value=2024, value=2023, step=1)

    # ── Filing type ──────────────────────────────────────────────────────────
    filing_type: str = st.selectbox("Filing Type", ["10-K", "10-Q"])

    st.markdown("")

    # ── Fetch button ─────────────────────────────────────────────────────────
    if st.button("▶ Fetch & Index Filings", use_container_width=True, type="primary"):
        # Security: validate inputs before any backend call
        try:
            validated_ticker = validate_ticker(ticker_input)
            validated_years  = validate_year_range(int(start_year), int(end_year))
        except ValueError as ve:
            st.error(str(ve))
            st.stop()

        years_to_fetch = list(range(validated_years[0], validated_years[-1] + 1))
        n_years        = len(years_to_fetch)

        st.session_state.fetch_log = []

        progress_bar = st.progress(0, text=f"Fetching {validated_ticker}…")

        edgar    = _load_edgar_client()
        pipeline = _load_pipeline()
        retriever = _load_retriever()

        total_chunks  = 0
        fetched_years = []
        error_years   = []

        try:
            cik = edgar.resolve_cik(validated_ticker)
        except Exception as cik_err:
            st.error(f"Could not resolve CIK for **{validated_ticker}**: {cik_err}")
            logger.error("CIK resolution failed: %s", cik_err)
            st.stop()

        all_docs = list(retriever.documents) if retriever.index_built else []

        for i, year in enumerate(years_to_fetch, start=1):
            progress_bar.progress(
                i / n_years,
                text=f"Processing {validated_ticker} {year} ({i}/{n_years})…",
            )
            try:
                filings = edgar.get_filing_index(cik, filing_type, year, year)
                if not filings:
                    st.session_state.fetch_log.append(
                        f"⚠️ {year}: No {filing_type} found — skipped."
                    )
                    error_years.append(year)
                    continue

                filing   = filings[0]
                file_path = edgar.download_filing(
                    filing["accession_number"],
                    filing["primary_doc_url"],
                    validated_ticker,
                    year,
                    cik=cik,
                )

                text     = pipeline.parse_filing(file_path, validated_ticker, year, filing_type)
                sections = pipeline.classify_sections(text)
                docs     = pipeline.chunk_filing(
                    sections,
                    validated_ticker,
                    year,
                    filing_type,
                    filing["accession_number"],
                )

                if docs:
                    all_docs.extend(docs)
                    total_chunks += len(docs)
                    fetched_years.append(year)
                    st.session_state.fetch_log.append(
                        f"✅ {year}: {len(docs)} chunks indexed."
                    )
                else:
                    st.session_state.fetch_log.append(
                        f"⚠️ {year}: Parsed but no chunks produced — skipped."
                    )
                    error_years.append(year)

            except Exception as year_err:
                st.session_state.fetch_log.append(
                    f"❌ {year}: {year_err}"
                )
                error_years.append(year)
                logger.error("Fetch error %s %d: %s", validated_ticker, year, year_err)

        # Build / rebuild index with all accumulated docs
        if all_docs:
            try:
                retriever.build_index(all_docs)
            except Exception as idx_err:
                st.error(f"Index build failed: {idx_err}")
                logger.error("Index build error: %s", idx_err)
                st.stop()

        progress_bar.empty()

        if fetched_years:
            # Merge with any previously indexed state for this ticker
            existing = st.session_state.loaded_tickers.get(validated_ticker, {})
            merged_years = sorted(
                set(existing.get("years", []) + fetched_years)
            )
            st.session_state.loaded_tickers[validated_ticker] = {
                "years":       merged_years,
                "chunk_count": total_chunks,
            }
            st.success(
                f"✓ **{validated_ticker}** — {total_chunks:,} chunks indexed "
                f"across {len(fetched_years)} filing(s)."
            )
        else:
            st.warning(
                f"No filings successfully fetched for **{validated_ticker}** "
                f"({start_year}–{end_year})."
            )

        if st.session_state.fetch_log:
            with st.expander("📋 Fetch log", expanded=bool(error_years)):
                for line in st.session_state.fetch_log:
                    st.caption(line)

    # ── Indexed filings overview ─────────────────────────────────────────────
    st.divider()
    st.markdown('<div class="sidebar-caption">Indexed Filings</div>', unsafe_allow_html=True)
    st.markdown("")

    if st.session_state.loaded_tickers:
        for tk, info in st.session_state.loaded_tickers.items():
            years_str = ", ".join(str(y) for y in sorted(info["years"]))
            st.markdown(
                f"**{tk}** · {len(info['years'])} filing(s)  \n"
                f"<span style='font-size:0.75rem;color:#94a3b8'>"
                f"{years_str} · {info['chunk_count']:,} chunks</span>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No filings indexed yet.")

    # ── Clear index ──────────────────────────────────────────────────────────
    if st.session_state.loaded_tickers:
        st.markdown("")
        if st.button("🗑 Clear Index", use_container_width=True, help="Clears all indexed data and chat history."):
            st.session_state.loaded_tickers = {}
            st.session_state.chat_history   = []
            st.session_state.kpi_data       = {}
            st.session_state.last_answer    = {}
            st.session_state.fetch_log      = []
            # Reset the cached retriever state
            retriever = _load_retriever()
            retriever.documents    = []
            retriever.faiss_index  = None
            retriever.bm25_index   = None
            retriever.bm25_corpus  = []
            retriever.index_built  = False
            st.rerun()

    # ── Status pill ──────────────────────────────────────────────────────────
    st.divider()
    env_ok = bool(cfg and cfg.openai_api_key)
    if env_ok:
        st.markdown("🟢 **Environment OK**")
    else:
        st.markdown("🔴 **Config missing**")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PANEL — 3 tabs
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["💬 Intelligence Chat", "📊 KPI Dashboard", "📥 Export Brief"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Intelligence Chat
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.markdown("## 💬 Intelligence Chat")
    st.caption(
        "Ask anything about indexed SEC filings. "
        "The agent reasons step-by-step and cites sources."
    )

    if not st.session_state.loaded_tickers:
        st.info(
            "👆 **No filings indexed yet.**  \n"
            "Enter a ticker + year range in the sidebar and click **▶ Fetch & Index Filings** to begin."
        )
    else:
        # ── Render history ────────────────────────────────────────────────────
        for user_msg, result in st.session_state.chat_history:
            with st.chat_message("user", avatar="🧑‍💼"):
                st.write(user_msg)
            with st.chat_message("assistant", avatar="📄"):
                _render_answer_block(result)

        # ── Chat input ────────────────────────────────────────────────────────
        raw_query: Optional[str] = st.chat_input(
            "Ask about any indexed filing…",
            key="chat_input",
        )

        if raw_query:
            # Security: validate before any backend call
            try:
                validated_query = validate_query(raw_query)
            except ValueError as qe:
                st.error(f"Query rejected: {qe}")
                st.stop()

            with st.chat_message("user", avatar="🧑‍💼"):
                st.write(validated_query)

            with st.chat_message("assistant", avatar="📄"):
                with st.spinner("🤔 Reasoning through filings…"):
                    try:
                        agent = _load_agent()
                        result = agent.run(
                            validated_query,
                            chat_history=st.session_state.chat_history,
                        )
                    except Exception as agent_err:
                        logger.error("Agent error: %s\n%s", agent_err, traceback.format_exc())
                        result = {
                            "answer": (
                                f"⚠️ The agent encountered an error: **{agent_err}**  \n"
                                "Please try rephrasing your question."
                            ),
                            "confidence": "Low",
                            "sources":    [],
                            "reasoning_trace": [],
                            "tool_calls_used": 0,
                        }

                _render_answer_block(result)

            # Persist turn
            st.session_state.chat_history.append((validated_query, result))
            st.session_state.last_answer = result


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — KPI Dashboard
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.markdown("## 📊 KPI Dashboard")
    st.caption(
        "Financial KPI delta table and FinBERT sentiment trend charts "
        "for indexed companies."
    )

    if not st.session_state.loaded_tickers:
        st.info("Fetch filings from the sidebar to unlock the KPI dashboard.")
    else:
        selected_ticker: str = st.selectbox(
            "Select Company",
            list(st.session_state.loaded_tickers.keys()),
            key="kpi_ticker",
        )
        available_years: list[int] = sorted(
            st.session_state.loaded_tickers[selected_ticker]["years"]
        )

        st.markdown(
            f"**{selected_ticker}** · {len(available_years)} filing(s) indexed · "
            f"Years: {', '.join(str(y) for y in available_years)}"
        )

        if st.button("📊 Generate KPI Analysis", key="gen_kpi"):
            with st.spinner("Running NLP analysis — this may take 30–60 s on first run…"):
                try:
                    from rag.output import OutputGenerator
                    gen           = OutputGenerator()
                    kpi_df        = gen.build_kpi_table(selected_ticker, available_years)
                    sentiment_data = gen.build_sentiment_chart_data(selected_ticker, available_years)
                    st.session_state.kpi_data[selected_ticker] = {
                        "kpi":       kpi_df,
                        "sentiment": sentiment_data,
                    }
                except Exception as kpi_err:
                    st.error(f"KPI analysis failed: {kpi_err}")
                    logger.error("KPI analysis error: %s", kpi_err)

        # ── Display results if available ─────────────────────────────────────
        if selected_ticker in st.session_state.kpi_data:
            data      = st.session_state.kpi_data[selected_ticker]
            kpi_df    = data["kpi"]
            sentiment = data["sentiment"]

            # KPI table
            st.subheader("KPI Delta Table")
            st.dataframe(kpi_df, use_container_width=True)
            st.caption(
                "Values populated where the agent extracted them during chat. "
                "Ask the agent to 'calculate revenue for AAPL 2022' to fill gaps."
            )

            # Sentiment chart
            st.subheader("MD&A Sentiment Trend (FinBERT)")
            mda_scores     = sentiment.get("mda_scores", [])
            risk_scores    = sentiment.get("risk_scores", [])
            overall_scores = sentiment.get("overall_scores", [])
            labels         = sentiment.get("labels", [])

            if labels and any(mda_scores):
                chart_df = pd.DataFrame(
                    {
                        "MD&A Score":  mda_scores,
                        "Risk Score":  risk_scores,
                        "Overall":     overall_scores,
                    },
                    index=labels,
                )
                st.line_chart(chart_df, use_container_width=True)

                # Mini metric row
                col_a, col_b, col_c = st.columns(3)
                if overall_scores:
                    latest_overall = overall_scores[-1]
                    delta_overall  = (
                        overall_scores[-1] - overall_scores[0]
                        if len(overall_scores) > 1 else None
                    )
                    col_a.metric(
                        "Latest Overall Sentiment",
                        f"{latest_overall:+.3f}",
                        delta=f"{delta_overall:+.3f}" if delta_overall is not None else None,
                    )
                if mda_scores:
                    col_b.metric("Latest MD&A Score", f"{mda_scores[-1]:+.3f}")
                if risk_scores:
                    col_c.metric("Latest Risk Score", f"{risk_scores[-1]:+.3f}")

                st.caption(
                    "Scores range from −1 (most negative) to +1 (most positive). "
                    "Powered by [ProsusAI/FinBERT](https://huggingface.co/ProsusAI/finbert)."
                )
            else:
                st.info(
                    "Sentiment data is not yet available. "
                    "This requires the filing text to have been retrieved at least once."
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Export Brief
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.markdown("## 📥 Export Analyst Brief")
    st.caption("Compile a full analyst brief for any indexed company and download as PDF or JSON.")

    if not st.session_state.loaded_tickers:
        st.info("Fetch filings from the sidebar to unlock brief export.")
    else:
        export_ticker: str = st.selectbox(
            "Company to export",
            list(st.session_state.loaded_tickers.keys()),
            key="export_ticker",
        )
        export_years: list[int] = sorted(
            st.session_state.loaded_tickers[export_ticker]["years"]
        )
        export_format: str = st.radio(
            "Format",
            ["PDF", "JSON"],
            horizontal=True,
            key="export_format",
        )

        st.markdown(
            f"Brief will cover **{export_ticker}** for years: "
            f"{', '.join(str(y) for y in export_years)}"
        )

        if st.button("📝 Generate Analyst Brief", key="gen_brief"):
            with st.spinner("Compiling analyst brief — this calls GPT for each section…"):
                try:
                    from rag.output import OutputGenerator
                    gen   = OutputGenerator()
                    brief = gen.generate_brief(
                        export_ticker,
                        export_years,
                        st.session_state.last_answer,
                    )

                    safe_name = _safe_filename(f"{export_ticker}_brief")
                    if export_format == "PDF":
                        path = gen.export_pdf(brief, safe_name)
                        mime = "application/pdf"
                        ext  = "pdf"
                    else:
                        path = gen.export_json(brief, safe_name)
                        mime = "application/json"
                        ext  = "json"

                    with open(path, "rb") as fh:
                        file_bytes = fh.read()

                    download_label = f"⬇ Download {export_ticker} Brief ({export_format})"
                    st.download_button(
                        label=download_label,
                        data=file_bytes,
                        file_name=f"finsight_{safe_name}.{ext}",
                        mime=mime,
                        use_container_width=True,
                    )
                    st.success(
                        f"Brief ready! Click the button above to download "
                        f"({len(file_bytes) / 1024:.1f} KB)."
                    )

                    # Preview executive summary
                    exec_summary = brief.get("executive_summary", "")
                    if exec_summary:
                        with st.expander("📋 Preview Executive Summary", expanded=True):
                            st.write(exec_summary)

                    # Preview sections table
                    sections_meta = brief.get("sections", {})
                    if sections_meta:
                        with st.expander("📑 Sections included in brief"):
                            for sec_name, sec_data in sections_meta.items():
                                if isinstance(sec_data, dict):
                                    tone = sec_data.get("tone", "")
                                    wc   = sec_data.get("word_count", "")
                                    st.markdown(
                                        f"**{sec_name.replace('_', ' ').title()}** "
                                        + (f"· {wc} words" if wc else "")
                                        + (f" · tone: *{tone}*" if tone else "")
                                    )
                                else:
                                    st.markdown(f"**{sec_name}**")

                except Exception as brief_err:
                    st.error(f"Brief generation failed: {brief_err}")
                    logger.error(
                        "Brief export error: %s\n%s",
                        brief_err,
                        traceback.format_exc(),
                    )
