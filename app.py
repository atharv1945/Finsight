"""
FinSight — Streamlit entry point.

Phase 0: Scaffold only. UI implementation begins in Phase 1.
"""
import streamlit as st

from config import cfg
from utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    st.set_page_config(
        page_title="FinSight — SEC Filing Intelligence",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 FinSight")
    st.subheader("Agentic SEC Filing Intelligence System")
    st.info(
        "🚧 **Phase 0 — Scaffold complete.**  "
        "Full functionality arrives in Phases 1–5.",
        icon="🔧",
    )

    with st.expander("Configuration (redacted)", expanded=False):
        st.json(
            {
                "log_level": cfg.log_level,
                "max_filings_per_session": cfg.max_filings_per_session,
                "cache_ttl_hours": cfg.cache_ttl_hours,
                "openai_key_loaded": bool(cfg.openai_api_key),
                "sec_user_agent_loaded": bool(cfg.sec_user_agent),
            }
        )

    logger.info("FinSight app started successfully.")


if __name__ == "__main__":
    main()
