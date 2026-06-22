"""
rag/output.py — Structured report generation for FinSight.

OutputGenerator compiles KPI tables, sentiment trend data, anomaly summaries,
and GPT-3.5-turbo executive briefs, then exports them as PDF (ReportLab) or JSON.

Security:
  - output_filename sanitised: only [A-Za-z0-9_-] allowed.
  - Output path validated to be inside data/exports/ via abspath + startswith.
  - GPT prompt instructs model not to add external knowledge.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

# Lazy module-level reference — set on first call to avoid circular import at load time
flag_anomaly = None


def _get_flag_anomaly():
    """Lazily import flag_anomaly to break circular import at module load."""
    global flag_anomaly
    if flag_anomaly is None:
        from rag.agent import flag_anomaly as _fa
        flag_anomaly = _fa
    return flag_anomaly

# ─────────────────────────────────────────────────────────────────────────────
# ReportLab imports (lazy — only needed when exporting PDF)
# ─────────────────────────────────────────────────────────────────────────────
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    # CR-FIX: dead_code-output-47 remove unused 'inch' import
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
    )
    # CR-FIX: dead_code-output-51 remove unused 'Flowable' import
    from reportlab.graphics.shapes import Drawing, Rect, String
    _REPORTLAB_OK = True
except ImportError:
    _REPORTLAB_OK = False

    logger.warning("ReportLab not installed — PDF export unavailable.")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
_EXPORTS_DIR = Path("data/exports")
_NAVY   = colors.Color(0.106, 0.165, 0.290)          # header
_GREEN  = colors.Color(0.12,  0.49,  0.20)           # positive sentiment
_RED    = colors.Color(0.75,  0.18,  0.17)           # negative sentiment
_ORANGE = colors.Color(0.91,  0.55,  0.08)           # neutral sentiment
_ALT_BG = colors.Color(0.95,  0.95,  0.97)           # table alternating row

_METRICS = ["revenue", "net_income", "eps", "debt_equity_ratio", "gross_margin"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sanitise_filename(name: str) -> str:
    """Strip everything except alphanumerics, underscores, and hyphens."""
    return re.sub(r"[^A-Za-z0-9_\-]", "", name)


def _validate_export_path(path: Path, exports_dir: Path = _EXPORTS_DIR) -> None:
    """Raise ValueError if *path* escapes *exports_dir*."""
    exports_abs = os.path.abspath(str(exports_dir))
    target_abs  = os.path.abspath(str(path))
    if not target_abs.startswith(exports_abs + os.sep) and target_abs != exports_abs:
        raise ValueError(
            f"Export path '{target_abs}' is outside the allowed exports directory."
        )


def _score_bar_colour(score: float):
    """Return a ReportLab Color based on sentiment score."""
    if score > 0.4:
        return _GREEN
    if score < 0.0:
        return _RED
    return _ORANGE


# ─────────────────────────────────────────────────────────────────────────────
# OutputGenerator
# ─────────────────────────────────────────────────────────────────────────────

class OutputGenerator:
    """Compiles FinSight intelligence briefs and exports them as PDF or JSON.

    Args:
        exports_dir: Directory for output files (default ``data/exports``).
    """

    def __init__(self, exports_dir: str | Path = _EXPORTS_DIR) -> None:
        self._exports_dir = Path(exports_dir)
        self._exports_dir.mkdir(parents=True, exist_ok=True)
        self._nlp = None          # lazy
        self._retriever = None    # lazy
        self._openai = None       # lazy

    # ──────────────────────────────────────────────────────────────────────
    # Lazy loaders
    # ──────────────────────────────────────────────────────────────────────

    def _get_nlp(self):
        if self._nlp is None:
            from rag.nlp import FinancialNLPEngine
            self._nlp = FinancialNLPEngine()
        return self._nlp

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
    # 1. KPI Table
    # ──────────────────────────────────────────────────────────────────────

    def build_kpi_table(self, ticker: str, years: list[int]) -> pd.DataFrame:
        """Build a KPI delta table for *ticker* across *years*.

        Rows = metrics, columns = one per year + ``delta`` + ``trend``.
        Delta is the change from the first to the last year (%).

        Values are populated from ``agent_results`` when available, otherwise
        left as ``None`` (the retriever / GPT extraction is done inside the
        agent tools — this method assembles the DataFrame structure).

        Args:
            ticker: Company ticker.
            years:  Sorted list of filing years to include.

        Returns:
            ``pd.DataFrame`` with one row per metric.
        """
        years = sorted(years)
        rows: list[dict] = []

        for metric in _METRICS:
            row: dict = {"metric": metric}
            values: list[float | None] = []

            for yr in years:
                # Stub: returns None — real values injected via agent_results in generate_brief
                row[str(yr)] = None
                values.append(None)

            # Delta and trend require at least two numeric values
            first = next((v for v in values if v is not None), None)
            last  = next((v for v in reversed(values) if v is not None), None)

            if first is not None and last is not None and first != 0:
                delta_pct = round((last - first) / abs(first) * 100, 2)
                row["delta_%"] = delta_pct
                row["trend"] = (
                    "↑ positive" if delta_pct > 1
                    else "↓ negative" if delta_pct < -1
                    else "→ stable"
                )
            else:
                row["delta_%"] = None
                row["trend"] = "— no data"

            rows.append(row)

        df = pd.DataFrame(rows).set_index("metric")
        return df

    def _enrich_kpi_table(
        self,
        df: pd.DataFrame,
        ticker: str,
        years: list[int],
        agent_results: dict,
    ) -> pd.DataFrame:
        """Fill in numeric values from *agent_results* and recompute deltas."""
        years = sorted(years)
        metrics_data: dict = agent_results.get("metrics", {})

        for metric in _METRICS:
            if metric not in df.index:
                continue
            values: list[float | None] = []
            for yr in years:
                val = metrics_data.get(f"{metric}_{yr}", {}).get("value")
                if val is not None:
                    try:
                        val = round(float(val), 2)
                    except (TypeError, ValueError):
                        val = None
                df.at[metric, str(yr)] = val
                values.append(val)

            first = next((v for v in values if v is not None), None)
            last  = next((v for v in reversed(values) if v is not None), None)

            if first is not None and last is not None and first != 0:
                delta_pct = round((last - first) / abs(first) * 100, 2)
                df.at[metric, "delta_%"] = delta_pct
                df.at[metric, "trend"] = (
                    "↑ positive" if delta_pct > 1
                    else "↓ negative" if delta_pct < -1
                    else "→ stable"
                )
            else:
                df.at[metric, "delta_%"] = None
                df.at[metric, "trend"] = "— no data"

        return df

    # ──────────────────────────────────────────────────────────────────────
    # 2. Sentiment Chart Data
    # ──────────────────────────────────────────────────────────────────────

    def build_sentiment_chart_data(self, ticker: str, years: list[int]) -> dict:
        """Build sentiment time-series data for *ticker* across *years*.

        Retrieves filing text from the index and scores it with FinBERT.
        Returns a chart-ready dict suitable for rendering in Streamlit or PDF.

        Args:
            ticker: Company ticker (must be indexed).
            years:  Filing years to score.

        Returns:
            Dict with keys ``ticker``, ``years``, ``mda_scores``,
            ``risk_scores``, ``overall_scores``, ``labels``, ``chart_type``.
        """
        years = sorted(years)
        nlp = self._get_nlp()
        retriever = self._get_retriever()

        mda_scores:     list[float | None] = []
        risk_scores:    list[float | None] = []
        overall_scores: list[float | None] = []

        for yr in years:
            if not retriever.index_built:
                mda_scores.append(None)
                risk_scores.append(None)
                overall_scores.append(None)
                continue

            mda_docs  = retriever.retrieve(f"{ticker} management discussion",
                                           top_k=10,
                                           filters={"ticker": ticker, "year": yr, "section": "mda"})
            risk_docs = retriever.retrieve(f"{ticker} risk factors",
                                           top_k=10,
                                           filters={"ticker": ticker, "year": yr, "section": "risk_factors"})

            mda_text  = " ".join(d.page_content for d in mda_docs)
            risk_text = " ".join(d.page_content for d in risk_docs)

            sections  = {}
            if mda_text.strip():
                sections["mda"] = mda_text
            if risk_text.strip():
                sections["risk_factors"] = risk_text

            if sections:
                scores = nlp.score_filing_sentiment(sections, ticker, yr)
                mda_scores.append(round(scores.get("mda_score",  0.0) or 0.0, 4))
                risk_scores.append(round(scores.get("risk_score", 0.0) or 0.0, 4))
                overall_scores.append(round(scores.get("overall_score", 0.0) or 0.0, 4))
            else:
                mda_scores.append(None)
                risk_scores.append(None)
                overall_scores.append(None)

        return {
            "ticker":         ticker,
            "years":          years,
            "mda_scores":     mda_scores,
            "risk_scores":    risk_scores,
            "overall_scores": overall_scores,
            "labels":         [f"FY{yr}" for yr in years],
            "chart_type":     "line",
        }

    # ──────────────────────────────────────────────────────────────────────
    # 3. Anomaly Summary
    # ──────────────────────────────────────────────────────────────────────

    def build_anomaly_summary(
        self,
        ticker: str,
        year_pairs: list[tuple],
    ) -> list[dict]:
        """Flag risk-language anomalies for each (year_a, year_b) pair.

        Args:
            ticker:     Company ticker.
            year_pairs: List of ``(year_a, year_b)`` tuples.

        Returns:
            List of anomaly dicts sorted by severity (high → medium → low).
        """
        _fa = _get_flag_anomaly()  # lazy import — avoids circular dependency

        severity_order = {"high": 0, "medium": 1, "low": 2}
        results: list[dict] = []

        for year_a, year_b in year_pairs:
            try:
                result = _fa.invoke({
                    "ticker": ticker,
                    "year_a": int(year_a),
                    "year_b": int(year_b),
                })
                if result.get("status") != "error":
                    results.append(result)
            except Exception as exc:
                logger.warning("flag_anomaly failed for %s %d→%d: %s", ticker, year_a, year_b, exc)

        results.sort(key=lambda r: severity_order.get(r.get("severity", "low"), 2))
        return results

    # ──────────────────────────────────────────────────────────────────────
    # 4. Brief Compilation + GPT Executive Summary
    # ──────────────────────────────────────────────────────────────────────

    def generate_brief(
        self,
        ticker: str,
        years: list[int],
        tool_results: dict,
        *,
        agent_results: Optional[dict] = None,
    ) -> dict:
        """Compile all intelligence into a structured analyst brief.

        Args:
            ticker:         Company ticker.
            years:          Filing years covered.
            tool_results:   Raw results dict from agent session (backward-compat).
            agent_results:  Richer structured results (Phase 4 agent output).
                            Falls back to *tool_results* if not provided.

        Returns:
            Dict with keys: ``ticker``, ``years``, ``executive_summary``,
            ``kpi_table``, ``sentiment_data``, ``anomaly_summary``,
            ``generated_at``.
        """
        agent_results = agent_results or tool_results or {}
        years = sorted(years)

        logger.info("Generating brief: ticker=%s years=%s", ticker, years)

        # ── KPI table ────────────────────────────────────────────────────
        kpi_df = self.build_kpi_table(ticker, years)
        kpi_df = self._enrich_kpi_table(kpi_df, ticker, years, agent_results)

        # ── Sentiment data ───────────────────────────────────────────────
        try:
            sentiment_data = self.build_sentiment_chart_data(ticker, years)
        except Exception as exc:
            logger.warning("Sentiment build failed: %s", exc)
            sentiment_data = {"ticker": ticker, "years": years, "error": str(exc)}

        # ── Anomaly summary ──────────────────────────────────────────────
        year_pairs = [(years[i], years[i + 1]) for i in range(len(years) - 1)]
        try:
            anomaly_summary = self.build_anomaly_summary(ticker, year_pairs)
        except Exception as exc:
            logger.warning("Anomaly build failed: %s", exc)
            anomaly_summary = []

        # ── Section summaries from agent results ─────────────────────────
        section_summaries: dict = agent_results.get("summaries", {})

        # ── GPT executive summary ────────────────────────────────────────
        executive_summary = self._generate_executive_summary(
            ticker, years, kpi_df, sentiment_data, anomaly_summary, section_summaries
        )

        return {
            "ticker":            ticker,
            "years":             years,
            "executive_summary": executive_summary,
            "kpi_table":         kpi_df.reset_index().to_dict(orient="records"),
            "sentiment_data":    sentiment_data,
            "anomaly_summary":   anomaly_summary,
            "section_summaries": section_summaries,
            "generated_at":      datetime.now(timezone.utc).isoformat(),
        }

    def _generate_executive_summary(
        self,
        ticker: str,
        years: list[int],
        kpi_df: pd.DataFrame,
        sentiment_data: dict,
        anomaly_summary: list[dict],
        section_summaries: dict,
    ) -> str:
        """Call GPT-3.5-turbo to produce a max-300-word executive summary."""
        # Build a compact data snapshot for the prompt
        kpi_snippet = kpi_df.to_string()
        high_anomalies = [a for a in anomaly_summary if a.get("severity") == "high"]
        anomaly_snippet = "; ".join(
            f"{a.get('year_a')}→{a.get('year_b')}: {', '.join(a.get('new_risks', [])[:3])}"
            for a in high_anomalies[:3]
        ) or "None detected."

        overall_scores = sentiment_data.get("overall_scores", [])
        labels         = sentiment_data.get("labels", [str(y) for y in years])
        sentiment_snippet = ", ".join(
            f"{lbl}: {sc:.3f}" if sc is not None else f"{lbl}: N/A"
            for lbl, sc in zip(labels, overall_scores)
        ) or "No sentiment data."

        mda_summary = section_summaries.get("mda", "Not available.")

        user_content = (
            f"Company: {ticker}\n"
            f"Filing Years: {', '.join(str(y) for y in years)}\n\n"
            f"KPI Table:\n{kpi_snippet}\n\n"
            f"Overall Sentiment Trajectory: {sentiment_snippet}\n\n"
            f"High-Severity Anomalies: {anomaly_snippet}\n\n"
            f"MD&A Summary: {mda_summary}\n\n"
            "Write a concise investment intelligence brief (max 300 words). "
            "Cover: company overview, key financial trends, risk sentiment trajectory, "
            "notable anomalies. Only use the data provided above. "
            "If any data is missing, explicitly flag it as a data gap."
        )

        try:
            client = self._get_openai_client()
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a senior financial analyst. Write a concise investment "
                            "intelligence brief. Only use data provided. Do not add external "
                            "knowledge. Flag any data gaps explicitly."
                        ),
                    },
                    {"role": "user", "content": user_content},
                ],
                max_tokens=450,
                temperature=0.2,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning("GPT executive summary failed: %s", exc)
            return (
                f"[Auto-generated brief unavailable: {exc}]\n\n"
                f"Ticker: {ticker} | Years: {', '.join(str(y) for y in years)}\n"
                f"Sentiment: {sentiment_snippet}\n"
                f"High-severity anomalies: {anomaly_snippet}"
            )

    # ──────────────────────────────────────────────────────────────────────
    # 5. PDF Export
    # ──────────────────────────────────────────────────────────────────────

    def export_pdf(self, brief: dict, output_filename: Optional[str] = None) -> str:
        """Export *brief* as a styled PDF using ReportLab.

        Args:
            brief:           Dict returned by :meth:`generate_brief`.
            output_filename: Sanitised filename (without extension). Auto-generated
                             from ticker + timestamp if omitted.

        Returns:
            Absolute path to the written PDF.

        Raises:
            RuntimeError: If ReportLab is not installed.
            ValueError:   If the resolved path escapes ``data/exports/``.
        """
        if not _REPORTLAB_OK:
            raise RuntimeError("ReportLab is not installed — cannot export PDF.")

        ticker    = brief.get("ticker", "UNKNOWN")
        years     = brief.get("years", [])
        generated = brief.get("generated_at", datetime.now(timezone.utc).isoformat())[:10]

        # ── Filename sanitisation & path validation ──────────────────────
        if output_filename:
            safe_name = _sanitise_filename(output_filename)
        else:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            safe_name = _sanitise_filename(f"{ticker}_brief_{ts}")

        if not safe_name:
            safe_name = "finsight_brief"

        out_path = self._exports_dir / f"{safe_name}.pdf"
        _validate_export_path(out_path, self._exports_dir)

        # ── ReportLab setup ──────────────────────────────────────────────
        doc    = SimpleDocTemplate(str(out_path), pagesize=A4,
                                   leftMargin=72, rightMargin=72,
                                   topMargin=72, bottomMargin=72)
        styles = getSampleStyleSheet()

        heading_style = ParagraphStyle(
            "FinSightHeading",
            parent=styles["Heading1"],
            textColor=_NAVY,
            fontSize=16,
            spaceAfter=4,
        )
        sub_style = ParagraphStyle(
            "FinSightSub",
            parent=styles["Normal"],
            textColor=colors.grey,
            fontSize=9,
            spaceAfter=8,
        )
        section_style = ParagraphStyle(
            "FinSightSection",
            parent=styles["Heading2"],
            textColor=_NAVY,
            fontSize=11,
            spaceBefore=14,
            spaceAfter=4,
        )
        body_style = ParagraphStyle(
            "FinSightBody",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            spaceAfter=6,
        )
        footer_style = ParagraphStyle(
            "FinSightFooter",
            parent=styles["Normal"],
            textColor=colors.grey,
            fontSize=7,
            alignment=1,  # centre
        )

        story = []

        # ── Header ───────────────────────────────────────────────────────
        year_str = ", ".join(str(y) for y in years)
        story.append(Paragraph(f"FinSight Intelligence Brief — {ticker}", heading_style))
        story.append(Paragraph(f"Generated {generated} | Filings: {year_str}", sub_style))
        story.append(HRFlowable(width="100%", thickness=1, color=_NAVY, spaceAfter=10))

        # ── Section 1: Executive Summary ──────────────────────────────────
        story.append(Paragraph("Executive Summary", section_style))
        exec_text = brief.get("executive_summary", "Not available.")
        # Escape XML special characters for ReportLab
        exec_text = exec_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        for para in exec_text.split("\n\n"):
            if para.strip():
                story.append(Paragraph(para.strip(), body_style))
        story.append(Spacer(1, 8))

        # ── Section 2: KPI Delta Table ────────────────────────────────────
        story.append(Paragraph("Key Performance Indicators", section_style))
        kpi_records: list[dict] = brief.get("kpi_table", [])
        if kpi_records:
            story.append(self._build_kpi_pdf_table(kpi_records, years, styles))
        else:
            story.append(Paragraph("KPI data not available.", body_style))
        story.append(Spacer(1, 8))

        # ── Section 3: Sentiment Trend (ASCII bar chart in ReportLab) ─────
        story.append(Paragraph("Sentiment Trend", section_style))
        sentiment_data: dict = brief.get("sentiment_data", {})
        if sentiment_data and "overall_scores" in sentiment_data:
            story.extend(self._build_sentiment_bars(sentiment_data, styles))
        else:
            story.append(Paragraph("Sentiment data not available.", body_style))
        story.append(Spacer(1, 8))

        # ── Section 4: Risk Anomalies ──────────────────────────────────────
        story.append(Paragraph("Risk Anomalies", section_style))
        anomalies: list[dict] = brief.get("anomaly_summary", [])
        if anomalies:
            for anomaly in anomalies:
                sev  = anomaly.get("severity", "unknown").upper()
                ya   = anomaly.get("year_a")
                yb   = anomaly.get("year_b")
                news = ", ".join(anomaly.get("new_risks", [])[:5]) or "—"
                esc  = ", ".join(anomaly.get("escalated_risks", [])[:5]) or "—"
                rem  = ", ".join(anomaly.get("removed_risks", [])[:3]) or "—"
                summary = anomaly.get("anomaly_summary", "")
                text = (
                    f"<b>[{sev}] {ya} → {yb}</b>: "
                    f"New: {news}. Escalated: {esc}. Removed: {rem}. "
                    f"{summary[:200] if summary else ''}"
                )
                story.append(Paragraph(f"• {text}", body_style))
        else:
            story.append(Paragraph("No anomalies detected or data not available.", body_style))

        # ── Footer ────────────────────────────────────────────────────────
        story.append(Spacer(1, 20))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
        story.append(Paragraph(
            "Confidential — For demonstration purposes only. Not financial advice.",
            footer_style,
        ))

        doc.build(story)
        logger.info("PDF exported: %s", out_path)
        return str(out_path.resolve())

    def _build_kpi_pdf_table(
        self,
        records: list[dict],
        years: list[int],
        styles,
    ):
        """Build a styled ReportLab Table from KPI records."""
        year_strs = [str(y) for y in sorted(years)]
        headers   = ["Metric"] + year_strs + ["Δ %", "Trend"]
        rows      = [headers]

        for rec in records:
            metric = str(rec.get("metric", "—"))
            year_vals = [str(rec.get(yr, "—") or "—") for yr in year_strs]
            delta = rec.get("delta_%")
            delta_str = f"{delta:+.2f}%" if isinstance(delta, (int, float)) else "—"
            trend = str(rec.get("trend", "—"))
            rows.append([metric] + year_vals + [delta_str, trend])

        col_count = len(headers)
        col_width = (A4[0] - 144) / col_count  # page width minus margins

        table = Table(rows, colWidths=[col_width] * col_count, repeatRows=1)

        style_cmds = [
            ("BACKGROUND",  (0, 0), (-1, 0),  _NAVY),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
            ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, -1), 8),
            ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
            ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
            ("GRID",        (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _ALT_BG]),
            ("PADDING",     (0, 0), (-1, -1), 4),
        ]
        table.setStyle(TableStyle(style_cmds))
        return table

    def _build_sentiment_bars(self, sentiment_data: dict, styles) -> list:
        """Build a list of ReportLab Flowables that form an ASCII-style bar chart.

        Uses ReportLab Rect objects — no matplotlib dependency.
        """
        labels  = sentiment_data.get("labels", [])
        scores  = sentiment_data.get("overall_scores", [])
        MAX_BAR_WIDTH = 300  # points

        body_style = ParagraphStyle(
            "BarLabel",
            parent=styles["Normal"],
            fontSize=9,
            leading=12,
        )

        flowables = []
        for label, score in zip(labels, scores):
            if score is None:
                flowables.append(Paragraph(f"{label}: N/A", body_style))
                continue

            # Normalise: score in [-1, 1] → bar_pct in [0, 1]
            bar_pct   = max(0.0, min(1.0, (float(score) + 1.0) / 2.0))
            bar_width = bar_pct * MAX_BAR_WIDTH
            colour    = _score_bar_colour(float(score))

            drawing = Drawing(MAX_BAR_WIDTH + 80, 16)
            # Background track
            drawing.add(Rect(60, 2, MAX_BAR_WIDTH, 12,
                             fillColor=colors.Color(0.9, 0.9, 0.9), strokeColor=None))
            # Filled bar
            if bar_width > 0:
                drawing.add(Rect(60, 2, bar_width, 12,
                                 fillColor=colour, strokeColor=None))
            # Label left
            drawing.add(String(0, 4, f"{label}:", fontSize=8,
                               fillColor=colors.black))
            # Score right
            drawing.add(String(60 + MAX_BAR_WIDTH + 4, 4,
                               f"{score:+.3f}", fontSize=8,
                               fillColor=colors.black))
            flowables.append(drawing)

        return flowables

    # ──────────────────────────────────────────────────────────────────────
    # 6. JSON Export
    # ──────────────────────────────────────────────────────────────────────

    def export_json(self, brief: dict, output_filename: Optional[str] = None) -> str:
        """Export *brief* as JSON.

        Args:
            brief:           Dict returned by :meth:`generate_brief`.
            output_filename: Sanitised filename (without extension).

        Returns:
            Absolute path to the written JSON file.

        Raises:
            ValueError: If the resolved path escapes ``data/exports/``.
        """
        ticker = brief.get("ticker", "UNKNOWN")

        if output_filename:
            safe_name = _sanitise_filename(output_filename)
        else:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            safe_name = _sanitise_filename(f"{ticker}_brief_{ts}")

        if not safe_name:
            safe_name = "finsight_brief"

        out_path = self._exports_dir / f"{safe_name}.json"
        _validate_export_path(out_path, self._exports_dir)

        out_path.write_text(
            json.dumps(brief, indent=2, default=str),
            encoding="utf-8",
        )
        logger.info("JSON exported: %s", out_path)
        return str(out_path.resolve())
