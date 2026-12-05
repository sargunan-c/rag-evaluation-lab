"""Shared sidebar controls and live pipeline readiness summary."""

from __future__ import annotations

import streamlit as st

from rag_eval_lab.config import (
    APP_DESCRIPTOR,
    APP_TITLE,
    AVAILABLE_EMBEDDING_MODELS,
    AVAILABLE_LLM_MODELS,
    MAX_CHUNK_SIZE,
    MAX_TOP_K,
    MIN_CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    MIN_TOP_K,
)
from rag_eval_lab.ui.state import get_active_api_key, is_index_ready
from rag_eval_lab.utils import mask_api_key


def render_sidebar() -> None:
    """Render shared configuration controls and pipeline status in the sidebar."""
    with st.sidebar:
        st.header(APP_TITLE, icon=":material/analytics:", anchor=False)
        st.caption(APP_DESCRIPTOR)
        st.divider()
        st.subheader("Pipeline Configuration", anchor=False)

        api_key = get_active_api_key()
        if api_key:
            st.success(
                f"Key active ({mask_api_key(api_key)})",
                icon=":material/verified_user:",
            )
        else:
            st.warning(
                "No GEMINI_API_KEY detected in secrets or environment.",
                title="API key required",
                icon=":material/key_off:",
            )

        st.text_input(
            "Session Gemini API key",
            type="password",
            key="api_key_input",
            placeholder="AIza...",
            help=(
                "Optional override stored only in memory for this browser session. "
                "Never persisted to disk or logs."
            ),
        )

        st.divider()
        st.subheader("Models", anchor=False)

        llm_options = list(AVAILABLE_LLM_MODELS)
        if st.session_state.llm_model not in llm_options:
            llm_options.insert(0, st.session_state.llm_model)
        st.selectbox(
            "Generator & judge LLM",
            options=llm_options,
            key="llm_model",
            help="Gemini model used both for RAG generation and Ragas LLM-as-a-judge metrics.",
        )

        emb_options = list(AVAILABLE_EMBEDDING_MODELS)
        if st.session_state.embedding_model not in emb_options:
            emb_options.insert(0, st.session_state.embedding_model)
        st.selectbox(
            "Embedding model",
            options=emb_options,
            key="embedding_model",
            help="Gemini embedding model used for FAISS retrieval and Answer Relevancy.",
        )

        st.divider()
        st.subheader("Chunking & Retrieval", anchor=False)

        chunk_size = st.slider(
            "Chunk size (chars)",
            min_value=MIN_CHUNK_SIZE,
            max_value=MAX_CHUNK_SIZE,
            step=50,
            key="chunk_size",
            help="Target maximum character length per document chunk.",
        )

        max_overlap = max(MIN_CHUNK_OVERLAP, min(800, chunk_size - 50))
        if st.session_state.chunk_overlap > max_overlap:
            st.session_state.chunk_overlap = max_overlap

        st.slider(
            "Chunk overlap (chars)",
            min_value=MIN_CHUNK_OVERLAP,
            max_value=max_overlap,
            step=25,
            key="chunk_overlap",
            help="Characters shared between adjacent chunks to preserve boundary context.",
        )

        st.slider(
            "Top-K retrieved chunks",
            min_value=MIN_TOP_K,
            max_value=MAX_TOP_K,
            step=1,
            key="top_k",
            help="Number of vector-similar chunks passed to Gemini per question.",
        )

        st.slider(
            "Weak metric threshold",
            min_value=0.30,
            max_value=0.90,
            step=0.05,
            key="weak_threshold",
            help="Scores strictly below this threshold are flagged as weak for diagnostics.",
        )

        st.divider()
        st.subheader("Readiness", anchor=False)

        docs_count = len(st.session_state.get("documents", []))
        chunks_count = len(st.session_state.get("chunks", []))
        samples_count = len(st.session_state.get("eval_samples", []))
        index_ok = is_index_ready()
        eval_result = st.session_state.get("eval_result")

        st.caption(
            f"- **API Key:** {'Configured' if api_key else 'Missing'}\n"
            f"- **Corpus:** {docs_count} docs / {chunks_count} chunks\n"
            f"- **FAISS Index:** {'Ready' if index_ok else 'Not built'}\n"
            f"- **Dataset:** {samples_count} Q&A pairs\n"
            f"- **Last Eval:** {eval_result.run_timestamp_utc if eval_result else 'Not run'}"
        )
