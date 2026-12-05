"""Centralized Streamlit session state initialization and configuration helpers."""

from __future__ import annotations

import streamlit as st

from rag_eval_lab.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    EvaluationConfig,
    WEAK_METRIC_THRESHOLD,
    get_default_config,
    resolve_api_key,
)


def init_session_state() -> None:
    """Initialize all session state keys once per Streamlit session."""
    defaults = get_default_config()
    initial_values = {
        "api_key_input": "",
        "llm_model": defaults.llm_model,
        "embedding_model": defaults.embedding_model,
        "chunk_size": defaults.chunk_size,
        "chunk_overlap": defaults.chunk_overlap,
        "top_k": defaults.top_k,
        "weak_threshold": WEAK_METRIC_THRESHOLD,
        "documents": [],
        "chunks": [],
        "chunks_signature": None,
        "retriever": None,
        "index_signature": None,
        "eval_samples": [],
        "rag_outputs": [],
        "eval_result": None,
        "last_run_error": None,
    }
    for key, value in initial_values.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_active_api_key() -> str:
    """Resolve the active Gemini API key from session, st.secrets, or environment."""
    secrets_map = None
    try:
        secrets_map = st.secrets
    except Exception:
        secrets_map = None

    return resolve_api_key(
        session_api_key=st.session_state.get("api_key_input", ""),
        secrets_mapping=secrets_map,
    )


def get_active_config() -> EvaluationConfig:
    """Build an EvaluationConfig reflecting current sidebar widget settings."""
    defaults = get_default_config()
    chunk_size = int(st.session_state.get("chunk_size", defaults.chunk_size))
    chunk_overlap = int(st.session_state.get("chunk_overlap", defaults.chunk_overlap))
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 5)

    return EvaluationConfig(
        llm_model=str(st.session_state.get("llm_model", defaults.llm_model)),
        embedding_model=str(st.session_state.get("embedding_model", defaults.embedding_model)),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=int(st.session_state.get("top_k", defaults.top_k)),
        min_similarity=float(st.session_state.get("min_similarity", defaults.min_similarity)),
        min_score_ratio=float(st.session_state.get("min_score_ratio", defaults.min_score_ratio)),
        weak_threshold=float(st.session_state.get("weak_threshold", WEAK_METRIC_THRESHOLD)),
    )


def current_chunk_signature() -> tuple[tuple[str, ...], int, int]:
    """Return a signature identifying the current corpus + chunking parameters."""
    docs = st.session_state.get("documents", [])
    doc_sig = tuple((d.filename, d.char_count) for d in docs)
    return (
        doc_sig,
        int(st.session_state.get("chunk_size", 800)),
        int(st.session_state.get("chunk_overlap", 150)),
    )


def current_index_signature() -> tuple[tuple[str, ...], int, int, str]:
    """Return a signature identifying the current chunks + embedding model."""
    return (
        current_chunk_signature(),
        str(st.session_state.get("embedding_model", "gemini-embedding-001")),
    )


def is_index_ready() -> bool:
    """Return True when a built FAISS retriever matches current docs, chunks, and embedder."""
    retriever = st.session_state.get("retriever")
    if retriever is None or not getattr(retriever.store, "is_built", False):
        return False
    return st.session_state.get("index_signature") == current_index_signature()
