"""RAG Evaluation Lab - Streamlit multi-page application entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure `src/` is importable regardless of working directory or cloud runner.
_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rag_eval_lab.config import APP_PAGE_TITLE, APP_TAGLINE, APP_TITLE  # noqa: E402
from rag_eval_lab.ui.sidebar import render_sidebar  # noqa: E402
from rag_eval_lab.ui.state import init_session_state  # noqa: E402

st.set_page_config(
    page_title=APP_PAGE_TITLE,
    page_icon=":material/analytics:",
    layout="wide",
)

init_session_state()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Overview",
        icon=":material/dashboard:",
        help=(
            "Architecture overview, three RAG evaluation metric definitions, "
            "pipeline readiness summary, and sample evaluation kit loader."
        ),
    ),
    st.Page(
        "app_pages/documents.py",
        title="Document Upload",
        icon=":material/upload_file:",
        help=(
            "Upload PDF or TXT documents, inspect chunking with configurable size "
            "and overlap, build the FAISS vector index, and probe retrieval."
        ),
    ),
    st.Page(
        "app_pages/dataset.py",
        title="Evaluation Dataset",
        icon=":material/fact_check:",
        help=(
            "Supply, upload, edit, and validate evaluation questions and reference "
            "ground-truth answers."
        ),
    ),
    st.Page(
        "app_pages/run_evaluation.py",
        title="Run Evaluation",
        icon=":material/play_circle:",
        help=(
            "Execute retrieval, grounded Gemini generation, and Ragas metric scoring "
            "across the validated dataset."
        ),
    ),
    st.Page(
        "app_pages/results.py",
        title="Results Dashboard",
        icon=":material/analytics:",
        help=(
            "Analyze aggregate and per-question Ragas scores, inspect weak or failed "
            "dimensions, review retrieved contexts, and export CSV results."
        ),
    ),
]

current_page = st.navigation(pages, position="top")
render_sidebar()

st.title(APP_TITLE, icon=":material/analytics:", anchor=False)
st.caption(APP_TAGLINE)
if current_page.title != "Overview":
    st.header(current_page.title, icon=current_page.icon, anchor=False)

current_page.run()
