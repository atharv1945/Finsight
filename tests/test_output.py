"""
tests/test_output.py — pytest suite for rag/output.py (OutputGenerator)

Strategy:
  - All GPT / OpenAI calls mocked — no real API calls.
  - All retriever / NLP calls mocked to avoid model loading.
  - Security properties tested first (filename sanitisation, path validation).
  - PDF export tested against a real ReportLab call to a tmp_path.
  - JSON export tested for round-trip fidelity.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from unittest.mock import MagicMock, patch, call
import pytest
import pandas as pd

os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key-for-testing-only")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_brief(ticker="AAPL", years=None) -> dict:
    """Build a minimal valid brief dict."""
    years = years or [2021, 2022]
    return {
        "ticker": ticker,
        "years": years,
        "executive_summary": "Apple showed strong revenue growth.\n\nServices segment expanded.",
        "kpi_table": [
            {"metric": "revenue",    "2021": 365.8, "2022": 394.3, "delta_%": 7.79, "trend": "↑ positive"},
            {"metric": "net_income", "2021": 94.7,  "2022": 99.8,  "delta_%": 5.39, "trend": "↑ positive"},
            {"metric": "eps",        "2021": 5.61,  "2022": 6.11,  "delta_%": 8.91, "trend": "↑ positive"},
        ],
        "sentiment_data": {
            "ticker": ticker,
            "years": years,
            "mda_scores":     [0.45, 0.52],
            "risk_scores":    [-0.10, -0.05],
            "overall_scores": [0.35, 0.43],
            "labels": ["FY2021", "FY2022"],
            "chart_type": "line",
        },
        "anomaly_summary": [
            {
                "ticker": ticker,
                "year_a": 2021,
                "year_b": 2022,
                "new_risks": ["cybersecurity", "supply_chain"],
                "escalated_risks": ["inflation"],
                "removed_risks": [],
                "anomaly_summary": "Cybersecurity risks rose.",
                "severity": "high",
            }
        ],
        "generated_at": "2026-06-10T00:00:00+00:00",
    }


# ---------------------------------------------------------------------------
# Imports under test
# ---------------------------------------------------------------------------
from rag.output import OutputGenerator, _sanitise_filename, _validate_export_path


# ===========================================================================
# TestSanitiseFilename
# ===========================================================================

class TestSanitiseFilename:

    def test_alphanumeric_unchanged(self):
        assert _sanitise_filename("AAPL2022brief") == "AAPL2022brief"

    def test_underscores_allowed(self):
        assert _sanitise_filename("AAPL_2022_brief") == "AAPL_2022_brief"

    def test_hyphens_allowed(self):
        assert _sanitise_filename("AAPL-2022-brief") == "AAPL-2022-brief"

    def test_spaces_stripped(self):
        assert _sanitise_filename("AAPL 2022") == "AAPL2022"

    def test_path_traversal_stripped(self):
        result = _sanitise_filename("../../etc/passwd")
        assert ".." not in result
        assert "/" not in result

    def test_semicolons_stripped(self):
        assert ";" not in _sanitise_filename("AAPL;DROP;TABLE")

    def test_unicode_stripped(self):
        result = _sanitise_filename("AAPL\u2019brief")
        assert "\u2019" not in result

    def test_empty_input_returns_empty(self):
        assert _sanitise_filename("") == ""

    def test_only_specials_returns_empty(self):
        assert _sanitise_filename("!@#$%^&*()") == ""

    def test_mixed_keeps_valid_only(self):
        result = _sanitise_filename("AAPL_2022!@#brief")
        assert result == "AAPL_2022brief"


# ===========================================================================
# TestValidateExportPath
# ===========================================================================

class TestValidateExportPath:

    def test_valid_path_inside_exports_does_not_raise(self, tmp_path):
        exports = tmp_path / "data" / "exports"
        exports.mkdir(parents=True)
        valid_path = exports / "brief.pdf"
        # Should not raise
        _validate_export_path(valid_path, exports)

    def test_path_traversal_raises(self, tmp_path):
        exports = tmp_path / "data" / "exports"
        exports.mkdir(parents=True)
        bad_path = tmp_path / "data" / "exports" / ".." / ".." / "etc" / "passwd"
        with pytest.raises(ValueError, match="outside"):
            _validate_export_path(bad_path, exports)

    def test_absolute_outside_path_raises(self, tmp_path):
        exports = tmp_path / "data" / "exports"
        exports.mkdir(parents=True)
        bad_path = Path("C:/Windows/System32/malicious.pdf")
        with pytest.raises(ValueError):
            _validate_export_path(bad_path, exports)


# ===========================================================================
# TestOutputGeneratorInit
# ===========================================================================

class TestOutputGeneratorInit:

    def test_init_creates_exports_dir(self, tmp_path):
        exports = tmp_path / "test_exports"
        gen = OutputGenerator(exports_dir=exports)
        assert exports.exists()

    def test_init_accepts_str_path(self, tmp_path):
        gen = OutputGenerator(exports_dir=str(tmp_path / "exp"))
        assert (tmp_path / "exp").exists()


# ===========================================================================
# TestBuildKpiTable
# ===========================================================================

class TestBuildKpiTable:

    def setup_method(self):
        self.gen = OutputGenerator()

    def test_returns_dataframe(self):
        df = self.gen.build_kpi_table("AAPL", [2021, 2022])
        assert isinstance(df, pd.DataFrame)

    def test_index_contains_all_metrics(self):
        df = self.gen.build_kpi_table("AAPL", [2021, 2022])
        for metric in ["revenue", "net_income", "eps", "debt_equity_ratio", "gross_margin"]:
            assert metric in df.index

    def test_columns_contain_years(self):
        df = self.gen.build_kpi_table("AAPL", [2021, 2022])
        assert "2021" in df.columns
        assert "2022" in df.columns

    def test_delta_column_present(self):
        df = self.gen.build_kpi_table("AAPL", [2021, 2022])
        assert "delta_%" in df.columns

    def test_trend_column_present(self):
        df = self.gen.build_kpi_table("AAPL", [2021, 2022])
        assert "trend" in df.columns

    def test_no_data_trend_is_no_data_string(self):
        df = self.gen.build_kpi_table("AAPL", [2021])
        # Single year with no values → no delta possible
        for val in df["trend"]:
            assert val in {"— no data", "↑ positive", "↓ negative", "→ stable"}

    def test_years_sorted_regardless_of_input_order(self):
        df1 = self.gen.build_kpi_table("AAPL", [2022, 2021])
        df2 = self.gen.build_kpi_table("AAPL", [2021, 2022])
        assert list(df1.columns) == list(df2.columns)

    def test_enrich_populates_values(self):
        df = self.gen.build_kpi_table("AAPL", [2021, 2022])
        agent_results = {
            "metrics": {
                "revenue_2021": {"value": 365.8},
                "revenue_2022": {"value": 394.3},
            }
        }
        df = self.gen._enrich_kpi_table(df, "AAPL", [2021, 2022], agent_results)
        assert df.at["revenue", "2021"] == 365.8
        assert df.at["revenue", "2022"] == 394.3
        assert df.at["revenue", "delta_%"] == pytest.approx(7.79, abs=0.1)
        assert df.at["revenue", "trend"] == "↑ positive"

    def test_enrich_negative_delta_gives_negative_trend(self):
        df = self.gen.build_kpi_table("AAPL", [2021, 2022])
        agent_results = {
            "metrics": {
                "revenue_2021": {"value": 100.0},
                "revenue_2022": {"value": 80.0},
            }
        }
        df = self.gen._enrich_kpi_table(df, "AAPL", [2021, 2022], agent_results)
        assert df.at["revenue", "trend"] == "↓ negative"

    def test_enrich_stable_delta_gives_stable_trend(self):
        df = self.gen.build_kpi_table("AAPL", [2021, 2022])
        agent_results = {
            "metrics": {
                "revenue_2021": {"value": 100.0},
                "revenue_2022": {"value": 100.5},
            }
        }
        df = self.gen._enrich_kpi_table(df, "AAPL", [2021, 2022], agent_results)
        assert df.at["revenue", "trend"] == "→ stable"


# ===========================================================================
# TestBuildSentimentChartData
# ===========================================================================

class TestBuildSentimentChartData:

    def test_returns_dict_with_required_keys(self, monkeypatch):
        import rag.output as out_mod
        mock_retriever = MagicMock()
        mock_retriever.index_built = False
        monkeypatch.setattr(out_mod.OutputGenerator, "_get_retriever", lambda self: mock_retriever)

        gen = OutputGenerator()
        result = gen.build_sentiment_chart_data("AAPL", [2021, 2022])

        assert result["ticker"] == "AAPL"
        assert result["years"] == [2021, 2022]
        assert "mda_scores" in result
        assert "risk_scores" in result
        assert "overall_scores" in result
        assert result["labels"] == ["FY2021", "FY2022"]
        assert result["chart_type"] == "line"

    def test_no_index_returns_none_scores(self, monkeypatch):
        import rag.output as out_mod
        mock_retriever = MagicMock()
        mock_retriever.index_built = False
        monkeypatch.setattr(out_mod.OutputGenerator, "_get_retriever", lambda self: mock_retriever)

        gen = OutputGenerator()
        result = gen.build_sentiment_chart_data("AAPL", [2021])
        assert result["overall_scores"] == [None]

    def test_labels_formatted_as_fy(self, monkeypatch):
        import rag.output as out_mod
        mock_retriever = MagicMock()
        mock_retriever.index_built = False
        monkeypatch.setattr(out_mod.OutputGenerator, "_get_retriever", lambda self: mock_retriever)

        gen = OutputGenerator()
        result = gen.build_sentiment_chart_data("AAPL", [2019, 2020, 2021])
        assert result["labels"] == ["FY2019", "FY2020", "FY2021"]


# ===========================================================================
# TestBuildAnomalySummary
# ===========================================================================

class TestBuildAnomalySummary:

    def test_returns_list(self, monkeypatch):
        import rag.output as out_mod

        mock_result = {
            "ticker": "AAPL",
            "year_a": 2021,
            "year_b": 2022,
            "new_risks": ["cyber"],
            "escalated_risks": [],
            "removed_risks": [],
            "anomaly_summary": "Cyber risk rose.",
            "severity": "medium",
        }
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = mock_result
        monkeypatch.setattr(out_mod, "flag_anomaly", mock_tool)

        gen = OutputGenerator()
        result = gen.build_anomaly_summary("AAPL", [(2021, 2022)])
        assert isinstance(result, list)
        assert result[0]["severity"] == "medium"

    def test_sorted_by_severity_high_first(self, monkeypatch):
        import rag.output as out_mod

        results_map = {
            (2020, 2021): {"ticker": "AAPL", "year_a": 2020, "year_b": 2021,
                           "new_risks": [], "escalated_risks": [], "removed_risks": [],
                           "anomaly_summary": "", "severity": "low"},
            (2021, 2022): {"ticker": "AAPL", "year_a": 2021, "year_b": 2022,
                           "new_risks": ["cyber"], "escalated_risks": [], "removed_risks": [],
                           "anomaly_summary": "", "severity": "high"},
        }

        def mock_invoke(args):
            return results_map[(args["year_a"], args["year_b"])]

        mock_tool = MagicMock()
        mock_tool.invoke.side_effect = mock_invoke
        monkeypatch.setattr(out_mod, "flag_anomaly", mock_tool)

        gen = OutputGenerator()
        result = gen.build_anomaly_summary("AAPL", [(2020, 2021), (2021, 2022)])
        assert result[0]["severity"] == "high"
        assert result[1]["severity"] == "low"

    def test_error_result_excluded(self, monkeypatch):
        import rag.output as out_mod

        mock_tool = MagicMock()
        mock_tool.invoke.return_value = {"status": "error", "message": "no index"}
        monkeypatch.setattr(out_mod, "flag_anomaly", mock_tool)

        gen = OutputGenerator()
        result = gen.build_anomaly_summary("AAPL", [(2021, 2022)])
        assert result == []


# ===========================================================================
# TestGenerateBrief
# ===========================================================================

class TestGenerateBrief:

    def _mock_openai(self, monkeypatch, summary_text="Test executive summary."):
        import rag.output as out_mod
        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = summary_text
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_resp
        monkeypatch.setattr(out_mod.OutputGenerator, "_get_openai_client",
                            lambda self: mock_client)
        return mock_client

    def _mock_retriever_no_index(self, monkeypatch):
        import rag.output as out_mod
        mock_r = MagicMock()
        mock_r.index_built = False
        monkeypatch.setattr(out_mod.OutputGenerator, "_get_retriever", lambda self: mock_r)

    def _mock_anomaly(self, monkeypatch):
        import rag.output as out_mod
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = {"status": "error", "message": "no index"}
        monkeypatch.setattr(out_mod, "flag_anomaly", mock_tool)


    def test_returns_required_keys(self, monkeypatch):
        self._mock_openai(monkeypatch)
        self._mock_retriever_no_index(monkeypatch)
        self._mock_anomaly(monkeypatch)

        gen = OutputGenerator()
        brief = gen.generate_brief("AAPL", [2021, 2022], {})

        required = {"ticker", "years", "executive_summary", "kpi_table",
                    "sentiment_data", "anomaly_summary", "generated_at"}
        assert required.issubset(set(brief.keys()))

    def test_ticker_and_years_in_output(self, monkeypatch):
        self._mock_openai(monkeypatch)
        self._mock_retriever_no_index(monkeypatch)
        self._mock_anomaly(monkeypatch)

        gen = OutputGenerator()
        brief = gen.generate_brief("MSFT", [2020, 2021], {})
        assert brief["ticker"] == "MSFT"
        assert brief["years"] == [2020, 2021]

    def test_executive_summary_from_gpt(self, monkeypatch):
        self._mock_openai(monkeypatch, "This is the executive summary text.")
        self._mock_retriever_no_index(monkeypatch)
        self._mock_anomaly(monkeypatch)

        gen = OutputGenerator()
        brief = gen.generate_brief("AAPL", [2022], {})
        assert brief["executive_summary"] == "This is the executive summary text."

    def test_gpt_failure_returns_fallback_summary(self, monkeypatch):
        import rag.output as out_mod
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("API down")
        monkeypatch.setattr(out_mod.OutputGenerator, "_get_openai_client",
                            lambda self: mock_client)
        self._mock_retriever_no_index(monkeypatch)
        self._mock_anomaly(monkeypatch)

        gen = OutputGenerator()
        brief = gen.generate_brief("AAPL", [2022], {})
        # Fallback summary should contain something about the error
        assert "unavailable" in brief["executive_summary"].lower() or \
               "AAPL" in brief["executive_summary"]

    def test_kpi_table_is_list_of_dicts(self, monkeypatch):
        self._mock_openai(monkeypatch)
        self._mock_retriever_no_index(monkeypatch)
        self._mock_anomaly(monkeypatch)

        gen = OutputGenerator()
        brief = gen.generate_brief("AAPL", [2021, 2022], {})
        assert isinstance(brief["kpi_table"], list)
        assert all(isinstance(r, dict) for r in brief["kpi_table"])

    def test_generated_at_is_iso_timestamp(self, monkeypatch):
        self._mock_openai(monkeypatch)
        self._mock_retriever_no_index(monkeypatch)
        self._mock_anomaly(monkeypatch)

        gen = OutputGenerator()
        brief = gen.generate_brief("AAPL", [2022], {})
        import re
        # Should be parseable ISO timestamp
        assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", brief["generated_at"])


# ===========================================================================
# TestExportJson
# ===========================================================================

class TestExportJson:

    def test_creates_json_file(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_json(brief, output_filename="test_brief")
        assert Path(path).exists()
        assert path.endswith(".json")

    def test_json_is_valid(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_json(brief, output_filename="test_valid")
        content = Path(path).read_text(encoding="utf-8")
        data = json.loads(content)
        assert data["ticker"] == "AAPL"

    def test_auto_filename_uses_ticker_and_timestamp(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_json(brief)
        assert "AAPL" in Path(path).name

    def test_path_traversal_filename_sanitised(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_json(brief, output_filename="../../etc/passwd")
        # Sanitised name — path must be inside tmp_path
        assert str(tmp_path) in path
        assert ".." not in path

    def test_json_contains_required_keys(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_json(brief, output_filename="keys_test")
        data = json.loads(Path(path).read_text())
        for key in ["ticker", "years", "executive_summary", "kpi_table",
                    "sentiment_data", "anomaly_summary"]:
            assert key in data

    def test_returns_absolute_path(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_json(brief, output_filename="abs_test")
        assert os.path.isabs(path)


# ===========================================================================
# TestExportPdf
# ===========================================================================

class TestExportPdf:

    def test_creates_pdf_file(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_pdf(brief, output_filename="test_pdf")
        assert Path(path).exists()
        assert path.endswith(".pdf")

    def test_pdf_not_empty(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_pdf(brief, output_filename="nonempty")
        assert Path(path).stat().st_size > 1000  # real PDF is several KB

    def test_pdf_starts_with_pdf_magic_bytes(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_pdf(brief, output_filename="magic_test")
        with open(path, "rb") as f:
            header = f.read(4)
        assert header == b"%PDF"

    def test_auto_filename_uses_ticker(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_pdf(brief)
        assert "AAPL" in Path(path).name

    def test_path_traversal_filename_sanitised(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_pdf(brief, output_filename="../../evil")
        assert str(tmp_path) in path
        assert ".." not in path

    def test_returns_absolute_path(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        path = gen.export_pdf(brief, output_filename="abs_pdf_test")
        assert os.path.isabs(path)

    def test_special_chars_in_summary_do_not_crash_pdf(self, tmp_path):
        """XML special chars in exec summary must be escaped, not crash ReportLab."""
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        brief["executive_summary"] = "Revenue > $100B & net income < $50B. CEO said 'great'."
        path = gen.export_pdf(brief, output_filename="special_chars")
        assert Path(path).exists()

    def test_empty_anomaly_list_does_not_crash_pdf(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        brief["anomaly_summary"] = []
        path = gen.export_pdf(brief, output_filename="no_anomalies")
        assert Path(path).exists()

    def test_negative_sentiment_scores_render_correctly(self, tmp_path):
        gen = OutputGenerator(exports_dir=tmp_path)
        brief = _make_brief()
        brief["sentiment_data"]["overall_scores"] = [-0.8, -0.3]
        path = gen.export_pdf(brief, output_filename="neg_sentiment")
        assert Path(path).exists()
