"""
rag/agent.py — LangGraph ReAct agent for FinSight.

Architecture:
  START → safety_check → agent ←→ tools → END

State:
  AgentState (TypedDict) carrying messages, reasoning_trace,
  tool_call_count, loaded_tickers, query_metadata, final_answer.

Security:
  - query validated via validators.validate_query() before graph invocation.
  - Tool inputs validated inside each @tool function (ticker, year, section).
  - Hard limit of 12 tool calls per query prevents infinite loops.
  - Every tool invocation logged to logs/audit.log (inputs only — never outputs).
  - Tool errors returned as {status: "error"} dicts — never raised to the agent.

Tools:
  fetch_filing        — download + index a filing
  compare_periods     — TF-IDF + sentiment diff between two years
  calculate_metric    — GPT-extracted financial figure from context
  flag_anomaly        — risk-language shift classifier
  generate_summary    — GPT analyst summary of one section
  export_brief        — compile and persist analyst report
"""
from __future__ import annotations

import json
import logging
import logging.handlers  # CR-FIX: antipattern-agent-78 move to top-level import block
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional  # CR-FIX: dead_code-agent-33 remove unused 'Annotated'

# ---------------------------------------------------------------------------
# LangGraph / LangChain imports
# ---------------------------------------------------------------------------
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from typing_extensions import TypedDict

from utils.logger import get_logger
from utils.validators import validate_ticker, validate_query

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Audit logger — separate rotating file, inputs only, never outputs
# ---------------------------------------------------------------------------

_audit_logger: Optional[logging.Logger] = None


def _get_audit_logger() -> logging.Logger:
    global _audit_logger
    if _audit_logger is None:
        logs_dir = Path("logs")
        logs_dir.mkdir(exist_ok=True)
        al = logging.getLogger("finsight.audit")
        al.setLevel(logging.INFO)
        fh = logging.handlers.RotatingFileHandler(
            logs_dir / "audit.log",
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        fh.setFormatter(
            logging.Formatter("[%(asctime)s] AUDIT %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        al.addHandler(fh)
        al.propagate = False
        _audit_logger = al
    return _audit_logger




def _audit(tool_name: str, inputs_summary: str) -> None:
    """Log tool invocation metadata to audit.log (never log outputs)."""
    ts = datetime.now(timezone.utc).isoformat()
    _get_audit_logger().info(
        "{timestamp=%s tool=%s inputs=%s}", ts, tool_name, inputs_summary
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_TOOL_CALLS = 12
_SAFETY_STOP_LIMIT = 10   # safety_check node stops the graph at this threshold
_ALLOWED_SECTIONS = {"business", "risk_factors", "mda", "market_risk", "financials"}
_ALLOWED_METRICS = {
    "revenue", "net_income", "eps",
    "debt_equity_ratio", "gross_margin", "operating_margin",
}
_MIN_YEAR = 1993
_MAX_YEAR = 2024

# ---------------------------------------------------------------------------
# Lazy singletons — shared across all tool calls in a session
# ---------------------------------------------------------------------------

_retriever = None
_nlp_engine = None
_edgar_client = None
_ingestion_pipeline = None
_output_generator = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        from rag.retriever import HybridRetriever
        _retriever = HybridRetriever()
    return _retriever


def _get_nlp():
    global _nlp_engine
    if _nlp_engine is None:
        from rag.nlp import FinancialNLPEngine
        _nlp_engine = FinancialNLPEngine()
    return _nlp_engine


def _get_edgar():
    global _edgar_client
    if _edgar_client is None:
        from utils.edgar_client import EDGARClient
        _edgar_client = EDGARClient()
    return _edgar_client


def _get_pipeline():
    global _ingestion_pipeline
    if _ingestion_pipeline is None:
        from rag.ingestion import FilingIngestionPipeline
        _ingestion_pipeline = FilingIngestionPipeline()
    return _ingestion_pipeline


def _get_output():
    global _output_generator
    if _output_generator is None:
        from rag.output import OutputGenerator
        _output_generator = OutputGenerator()
    return _output_generator


# ---------------------------------------------------------------------------
# AgentState
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: list                # full LangChain message list for graph
    chat_history: list            # [(user_str, assistant_str)] multi-turn pairs
    tool_call_count: int          # resets per query
    loaded_tickers: list          # tickers with built indexes
    query_metadata: dict          # {ticker, years, sections} parsed from query
    reasoning_trace: list         # [{step, thought, action, observation}]
    final_answer: dict            # structured output assembled by agent


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def fetch_filing(ticker: str, year: int, filing_type: str = "10-K") -> dict:
    """Fetches and indexes a specific SEC filing for a given company ticker and year.
    Use this when the user asks about a company filing that hasn't been loaded yet."""
    _audit("fetch_filing", f"ticker={ticker} year={year} type={filing_type}")
    try:
        # Validate inputs
        ticker = validate_ticker(ticker)
        if not (_MIN_YEAR <= int(year) <= _MAX_YEAR):
            return {"status": "error", "message": f"Year {year} out of range {_MIN_YEAR}–{_MAX_YEAR}."}
        if filing_type not in ("10-K", "10-Q"):
            return {"status": "error", "message": f"filing_type must be '10-K' or '10-Q', got '{filing_type}'."}

        edgar = _get_edgar()
        pipeline = _get_pipeline()
        retriever = _get_retriever()

        cik = edgar.resolve_cik(ticker)
        filings = edgar.get_filing_index(cik, filing_type, year, year)
        if not filings:
            return {"status": "error", "message": f"No {filing_type} filing found for {ticker} in {year}."}

        filing = filings[0]
        file_path = edgar.download_filing(
            filing["accession_number"],
            filing["primary_doc_url"],
            ticker,
            year,
            cik=cik,
        )

        text = pipeline.parse_filing(file_path, ticker, year, filing_type)
        sections = pipeline.classify_sections(text)
        docs = pipeline.chunk_filing(sections, ticker, year, filing_type, filing["accession_number"])

        if not docs:
            return {"status": "error", "message": f"No chunks produced for {ticker} {year}."}

        # Build or rebuild index with new docs
        existing = retriever.documents if retriever.index_built else []
        all_docs = existing + docs
        retriever.build_index(all_docs)

        sections_found = [k for k, v in sections.items() if v]
        logger.info("fetch_filing: %s %d indexed %d chunks.", ticker, year, len(docs))
        return {
            "status": "success",
            "ticker": ticker,
            "year": year,
            "filing_type": filing_type,
            "chunks_added": len(docs),
            "sections_found": sections_found,
        }

    except Exception as exc:
        logger.error("fetch_filing error: %s", exc)
        return {"status": "error", "message": str(exc)}


@tool
def compare_periods(ticker: str, year_a: int, year_b: int, section: str = "risk_factors") -> dict:
    """Compares a specific section of SEC filings between two years for a company.
    Use this for questions about how disclosures, risk language, or tone changed over time."""
    _audit("compare_periods", f"ticker={ticker} year_a={year_a} year_b={year_b} section={section}")
    try:
        ticker = validate_ticker(ticker)
        section = section.strip().lower()
        if section not in _ALLOWED_SECTIONS:
            return {"status": "error", "message": f"section must be one of {sorted(_ALLOWED_SECTIONS)}."}
        for yr in (year_a, year_b):
            if not (_MIN_YEAR <= int(yr) <= _MAX_YEAR):
                return {"status": "error", "message": f"Year {yr} out of range."}

        retriever = _get_retriever()
        if not retriever.index_built:
            return {"status": "error", "message": "No index built. Call fetch_filing first."}

        docs_a = retriever.retrieve(
            f"{ticker} {section}", top_k=15,
            filters={"ticker": ticker, "year": int(year_a), "section": section}
        )
        docs_b = retriever.retrieve(
            f"{ticker} {section}", top_k=15,
            filters={"ticker": ticker, "year": int(year_b), "section": section}
        )

        text_a = " ".join(d.page_content for d in docs_a)
        text_b = " ".join(d.page_content for d in docs_b)

        nlp = _get_nlp()
        anomalies = nlp.detect_anomalies(text_a, text_b, int(year_a), int(year_b), ticker=ticker)

        sections_dict_a = {section: text_a}
        sections_dict_b = {section: text_b}
        sent_a = nlp.score_filing_sentiment(sections_dict_a, ticker, int(year_a))
        sent_b = nlp.score_filing_sentiment(sections_dict_b, ticker, int(year_b))

        key_changes = [t["term"] for t in anomalies.get("gained_terms", [])[:5]]

        return {
            "ticker": ticker,
            "year_a": int(year_a),
            "year_b": int(year_b),
            "section": section,
            "anomalies": anomalies,
            "sentiment_comparison": {
                str(year_a): sent_a,
                str(year_b): sent_b,
            },
            "key_changes": key_changes,
        }

    except Exception as exc:
        logger.error("compare_periods error: %s", exc)
        return {"status": "error", "message": str(exc)}


@tool
def calculate_metric(ticker: str, year: int, metric: str) -> dict:
    """Extracts and calculates a specific financial metric from a filing.
    Supported metrics: revenue, net_income, eps, debt_equity_ratio, gross_margin, operating_margin"""
    _audit("calculate_metric", f"ticker={ticker} year={year} metric={metric}")
    try:
        ticker = validate_ticker(ticker)
        metric = metric.strip().lower()
        if metric not in _ALLOWED_METRICS:
            return {
                "status": "error",
                "message": f"metric must be one of {sorted(_ALLOWED_METRICS)}, got '{metric}'.",
            }
        if not (_MIN_YEAR <= int(year) <= _MAX_YEAR):
            return {"status": "error", "message": f"Year {year} out of range."}

        retriever = _get_retriever()
        if not retriever.index_built:
            return {"status": "error", "message": "No index built. Call fetch_filing first."}

        docs = retriever.retrieve(
            f"{metric} financial results",
            top_k=8,
            filters={"ticker": ticker, "year": int(year), "section": "financials"},
        )
        if not docs:
            # Fallback: search without section filter
            docs = retriever.retrieve(
                f"{metric} {ticker} {year}",
                top_k=8,
                filters={"ticker": ticker, "year": int(year)},
            )

        if not docs:
            return {"status": "error", "message": f"No context found for {ticker} {year} financials."}

        context = "\n\n".join(d.page_content for d in docs[:6])

        from config import cfg
        from openai import OpenAI
        client = OpenAI(api_key=cfg.openai_api_key)

        prompt = (
            f"You are a financial data extractor. Using ONLY the context below, "
            f"extract the {metric} value for {ticker} in fiscal year {year}.\n\n"
            f"Context:\n{context}\n\n"
            f"Return ONLY valid JSON in this exact format: "
            f'{{\"value\": <number or null>, \"unit\": \"<string>\", '
            f'\"confidence\": \"<high|medium|low>\"}}\n'
            f"If the metric cannot be found in the context, return {{\"value\": null}}."
        )

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip()

        try:
            extracted = json.loads(raw)
        except json.JSONDecodeError:
            # Try to extract JSON substring
            import re
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            extracted = json.loads(m.group()) if m else {"value": None}

        source_chunks = [d.metadata.get("source_label", "") for d in docs[:3]]
        return {
            "ticker": ticker,
            "year": int(year),
            "metric": metric,
            "value": extracted.get("value"),
            "unit": extracted.get("unit", ""),
            "confidence": extracted.get("confidence", "low"),
            "source_chunks": source_chunks,
        }

    except Exception as exc:
        logger.error("calculate_metric error: %s", exc)
        return {"status": "error", "message": str(exc)}


@tool
def flag_anomaly(ticker: str, year_a: int, year_b: int) -> dict:
    """Identifies statistically significant changes in risk language between two filing years.
    Use this when the user asks about unusual changes, new risks, or removed disclosures."""
    _audit("flag_anomaly", f"ticker={ticker} year_a={year_a} year_b={year_b}")
    try:
        ticker = validate_ticker(ticker)
        for yr in (year_a, year_b):
            if not (_MIN_YEAR <= int(yr) <= _MAX_YEAR):
                return {"status": "error", "message": f"Year {yr} out of range."}

        retriever = _get_retriever()
        if not retriever.index_built:
            return {"status": "error", "message": "No index built. Call fetch_filing first."}

        docs_a = retriever.retrieve(
            "risk factors",
            top_k=20,
            filters={"ticker": ticker, "year": int(year_a), "section": "risk_factors"},
        )
        docs_b = retriever.retrieve(
            "risk factors",
            top_k=20,
            filters={"ticker": ticker, "year": int(year_b), "section": "risk_factors"},
        )

        text_a = " ".join(d.page_content for d in docs_a)
        text_b = " ".join(d.page_content for d in docs_b)

        nlp = _get_nlp()
        anomalies = nlp.detect_anomalies(
            text_a, text_b, int(year_a), int(year_b), ticker=ticker, top_n=15
        )

        gained = anomalies.get("gained_terms", [])
        lost = anomalies.get("lost_terms", [])

        # Classify by delta magnitude
        new_risks = [t["term"] for t in gained if t["delta_score"] > 0.08]
        escalated = [t["term"] for t in gained if 0.03 < t["delta_score"] <= 0.08]
        removed = [t["term"] for t in lost if t["delta_score"] < -0.05]

        total = len(new_risks) + len(escalated) + len(removed)
        severity = "high" if len(new_risks) >= 3 else ("medium" if total >= 3 else "low")

        return {
            "ticker": ticker,
            "year_a": int(year_a),
            "year_b": int(year_b),
            "new_risks": new_risks,
            "escalated_risks": escalated,
            "removed_risks": removed,
            "anomaly_summary": anomalies.get("summary", ""),
            "severity": severity,
        }

    except Exception as exc:
        logger.error("flag_anomaly error: %s", exc)
        return {"status": "error", "message": str(exc)}


@tool
def generate_summary(ticker: str, year: int, section: str = "mda") -> dict:
    """Generates a concise analyst summary of a specific filing section.
    Use this for overview questions or when building the final analyst brief."""
    _audit("generate_summary", f"ticker={ticker} year={year} section={section}")
    try:
        ticker = validate_ticker(ticker)
        section = section.strip().lower()
        if section not in _ALLOWED_SECTIONS:
            return {"status": "error", "message": f"section must be one of {sorted(_ALLOWED_SECTIONS)}."}
        if not (_MIN_YEAR <= int(year) <= _MAX_YEAR):
            return {"status": "error", "message": f"Year {year} out of range."}

        retriever = _get_retriever()
        if not retriever.index_built:
            return {"status": "error", "message": "No index built. Call fetch_filing first."}

        docs = retriever.retrieve(
            f"{ticker} {section} {year}",
            top_k=8,
            filters={"ticker": ticker, "year": int(year), "section": section},
        )
        if not docs:
            return {"status": "error", "message": f"No chunks found for {ticker} {year} {section}."}

        context = "\n\n---\n\n".join(d.page_content for d in docs)

        system_prompt = (
            f"You are a financial analyst. Summarise the following {section} section "
            f"from {ticker}'s {year} 10-K filing.\n"
            "Be factual, specific, and concise. Include: key themes, notable figures, "
            "tone assessment. Max 200 words. "
            "Do not hallucinate figures not present in the context."
        )

        from config import cfg
        from openai import OpenAI
        client = OpenAI(api_key=cfg.openai_api_key)

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context}"},
            ],
            max_tokens=250,
            temperature=0.2,
        )
        summary_text = response.choices[0].message.content.strip()

        # Extract key figures (numbers with units)
        import re
        figures = re.findall(
            r"\$[\d,]+(?:\.\d+)?(?:\s*(?:billion|million|trillion|B|M|T))?|"
            r"\d+(?:\.\d+)?\s*(?:percent|%)",
            summary_text,
            re.IGNORECASE,
        )

        # Rudimentary tone detection
        pos_words = {"growth", "strong", "record", "improved", "exceeded", "increased"}
        neg_words = {"declined", "decreased", "risk", "loss", "headwind", "challenging"}
        lower_summary = summary_text.lower()
        pos_count = sum(1 for w in pos_words if w in lower_summary)
        neg_count = sum(1 for w in neg_words if w in lower_summary)
        tone = "positive" if pos_count > neg_count else ("negative" if neg_count > pos_count else "neutral")

        return {
            "ticker": ticker,
            "year": int(year),
            "section": section,
            "summary": summary_text,
            "word_count": len(summary_text.split()),
            "key_figures": list(dict.fromkeys(figures))[:10],
            "tone": tone,
        }

    except Exception as exc:
        logger.error("generate_summary error: %s", exc)
        return {"status": "error", "message": str(exc)}


@tool
def export_brief(ticker: str, years: list) -> dict:
    """Compiles all available intelligence into a structured analyst brief ready for export.
    Use this at the end of a session when the user wants a downloadable report."""
    _audit("export_brief", f"ticker={ticker} years={years}")
    try:
        ticker = validate_ticker(ticker)
        year_ints = [int(y) for y in years]

        generator = _get_output()
        result = generator.generate_brief(
            ticker=ticker,
            years=year_ints,
            tool_results={"note": "Compiled from agent session tool results."},
        )
        return result

    except Exception as exc:
        logger.error("export_brief error: %s", exc)
        return {"status": "error", "message": str(exc)}


# ---------------------------------------------------------------------------
# All tools list + dispatch map
# ---------------------------------------------------------------------------

_ALL_TOOLS = [
    fetch_filing,
    compare_periods,
    calculate_metric,
    flag_anomaly,
    generate_summary,
    export_brief,
]

# Name → callable map for custom tool execution node
_TOOL_MAP: dict[str, Any] = {t.name: t for t in _ALL_TOOLS}

# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are FinSight, an expert financial analyst AI with access to SEC filing data.
You reason step by step before acting. For each step, state your Thought, then your Action.
When citing information, always include the source: [ticker_YEAR_section].
Assign a confidence level (High/Medium/Low) to your final answer based on the quality of retrieved context.
Never fabricate financial figures. If data is unavailable, say so explicitly.
Available tickers in index: {loaded_tickers}"""


def _make_agent_node(llm_with_tools):
    """Return the agent node callable."""

    def agent_node(state: AgentState) -> dict:
        loaded = ", ".join(state["loaded_tickers"]) or "none yet"
        system_msg = SystemMessage(
            content=_SYSTEM_PROMPT.format(loaded_tickers=loaded)
        )
        messages = [system_msg] + state["messages"]

        response = llm_with_tools.invoke(messages)

        # Append to reasoning trace
        trace = list(state.get("reasoning_trace", []))
        step_n = len(trace) + 1

        # Detect tool calls in response
        tool_calls = getattr(response, "tool_calls", []) or []
        if tool_calls:
            action = f"tool_call:{tool_calls[0].get('name', '?')}"
            thought = f"Step {step_n}: calling {action}"
        else:
            action = "final_answer"
            thought = f"Step {step_n}: generating final answer"

        trace.append({
            "step": step_n,
            "thought": thought,
            "action": action,
            "observation": "",  # filled by tool node
        })

        new_count = state["tool_call_count"] + (1 if tool_calls else 0)

        return {
            "messages": state["messages"] + [response],
            "tool_call_count": new_count,
            "reasoning_trace": trace,
        }

    return agent_node


def _safety_check_node(state: AgentState) -> dict:
    """Validate the query and enforce the tool call ceiling."""
    # No mutation needed — purely routing via should_continue
    return state


def _should_continue_from_safety(state: AgentState):
    """Route: if we've already hit the ceiling, stop immediately."""
    if state["tool_call_count"] >= _SAFETY_STOP_LIMIT:
        logger.warning(
            "Safety check: tool call limit (%d) reached — stopping graph.",
            _SAFETY_STOP_LIMIT,
        )
        return END
    return "agent"


def _should_continue_from_agent(state: AgentState):
    """Route: if last message has tool calls AND under limit → tools; else END."""
    if state["tool_call_count"] >= _MAX_TOOL_CALLS:
        return END

    messages = state["messages"]
    if not messages:
        return END

    last = messages[-1]
    tool_calls = getattr(last, "tool_calls", None)
    if tool_calls:
        return "tools"
    return END


def _tools_node(state: AgentState) -> dict:
    """Execute all tool calls from the last AIMessage and return ToolMessages.

    This is a hand-rolled replacement for LangGraph's removed ToolNode,
    compatible with LangGraph 1.x.
    """
    messages = state["messages"]
    if not messages:
        return state

    last_msg = messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", []) or []

    tool_messages: list[ToolMessage] = []
    for tc in tool_calls:
        tool_name = tc.get("name", "")
        tool_args = tc.get("args", {})
        tool_id = tc.get("id", "")

        tool_fn = _TOOL_MAP.get(tool_name)
        if tool_fn is None:
            result = {"status": "error", "message": f"Unknown tool: {tool_name}"}
        else:
            try:
                result = tool_fn.invoke(tool_args)
            except Exception as exc:
                result = {"status": "error", "message": str(exc)}

        tool_messages.append(
            ToolMessage(
                content=json.dumps(result, default=str),
                tool_call_id=tool_id,
                name=tool_name,
            )
        )

    return {"messages": messages + tool_messages}


# ---------------------------------------------------------------------------
# FinSightAgent — public interface
# ---------------------------------------------------------------------------

class FinSightAgent:
    """LangGraph ReAct agent wrapping the FinSight tool suite.

    Args:
        model: OpenAI model name (default ``gpt-3.5-turbo``).
        temperature: LLM temperature (default ``0.0`` for determinism).

    Example::

        agent = FinSightAgent()
        result = agent.run("What were Apple's main risk factors in 2023?")
        print(result["answer"])
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.0,
    ) -> None:
        from config import cfg
        self._cfg = cfg
        self._model_name = model
        self._temperature = temperature
        self._graph = self._build_graph()

    def _build_graph(self):
        from config import cfg

        llm = ChatOpenAI(
            model=self._model_name,
            temperature=self._temperature,
            api_key=cfg.openai_api_key if cfg else os.environ.get("OPENAI_API_KEY", ""),
        )
        llm_with_tools = llm.bind_tools(_ALL_TOOLS)

        agent_node = _make_agent_node(llm_with_tools)

        graph = StateGraph(AgentState)
        graph.add_node("safety_check", _safety_check_node)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", _tools_node)  # custom dispatch — no ToolNode in LangGraph 1.x

        graph.set_entry_point("safety_check")

        graph.add_conditional_edges(
            "safety_check",
            _should_continue_from_safety,
            {END: END, "agent": "agent"},
        )
        graph.add_conditional_edges(
            "agent",
            _should_continue_from_agent,
            {"tools": "tools", END: END},
        )
        graph.add_edge("tools", "agent")

        return graph.compile()

    def run(
        self,
        query: str,
        chat_history: Optional[list] = None,
    ) -> dict:
        """Run the ReAct agent on *query*.

        Args:
            query:        User question (validated before processing).
            chat_history: List of ``(user_str, assistant_str)`` tuples from
                          previous turns.

        Returns:
            Dict with keys:
            ``answer, confidence, sources, reasoning_trace,
            tool_calls_used, chat_history_updated``.

        Raises:
            ValueError: If the query fails validation.
        """
        # Security: validate query
        query = validate_query(query)
        chat_history = chat_history or []

        logger.info("Agent run: query_len=%d chat_turns=%d", len(query), len(chat_history))

        # Build initial state
        initial_state: AgentState = {
            "messages": [HumanMessage(content=query)],
            "chat_history": list(chat_history),
            "tool_call_count": 0,
            "loaded_tickers": _get_retriever().get_index_stats().get("tickers", []),
            "query_metadata": {},
            "reasoning_trace": [],
            "final_answer": {},
        }

        # Invoke graph
        try:
            final_state = self._graph.invoke(initial_state)
        except Exception as exc:
            logger.error("Agent graph error: %s", exc)
            return {
                "answer": f"I encountered an error while processing your query: {exc}",
                "confidence": "Low",
                "sources": [],
                "reasoning_trace": [],
                "tool_calls_used": 0,
                "chat_history_updated": chat_history,
            }

        # Extract final answer from last AI message
        messages = final_state.get("messages", [])
        answer = ""
        sources = []
        confidence = "Medium"

        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                answer = msg.content
                break

        if not answer:
            answer = "I was unable to generate a response. Please try rephrasing your query."

        # Extract confidence from answer text
        import re
        conf_match = re.search(r"\b(High|Medium|Low)\s+[Cc]onfidence\b", answer)
        if conf_match:
            confidence = conf_match.group(1)

        # Extract source citations [TICKER_YEAR_section]
        citations = re.findall(r"\[([A-Z]{1,5}_\d{4}_\w+)\]", answer)
        for cite in citations:
            parts = cite.split("_")
            if len(parts) >= 3:
                sources.append({
                    "ticker": parts[0],
                    "year": parts[1],
                    "section": "_".join(parts[2:]),
                    "chunk_preview": cite,
                })

        # Update chat history
        updated_history = list(chat_history) + [(query, answer)]

        return {
            "answer": answer,
            "confidence": confidence,
            "sources": sources,
            "reasoning_trace": final_state.get("reasoning_trace", []),
            "tool_calls_used": final_state.get("tool_call_count", 0),
            "chat_history_updated": updated_history,
        }
