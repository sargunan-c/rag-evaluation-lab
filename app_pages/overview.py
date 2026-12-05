"""Overview page: metric definitions, architecture flow, readiness, and sample kit."""

from __future__ import annotations

import streamlit as st

from rag_eval_lab.dataset import get_sample_kit
from rag_eval_lab.document_processor import chunk_documents, extract_document
from rag_eval_lab.ui.state import (
    current_chunk_signature,
    get_active_api_key,
    get_active_config,
    is_index_ready,
)

cfg = get_active_config()
api_ready = bool(get_active_api_key())
docs = st.session_state.get("documents", [])
chunks = st.session_state.get("chunks", [])
samples = st.session_state.get("eval_samples", [])
index_ready = is_index_ready()

st.markdown("Evaluate RAG retrieval quality, answer faithfulness, and answer relevancy.")

with st.container(horizontal=True):
    st.metric("Documents loaded", str(len(docs)), border=True)
    st.metric("Prepared chunks", str(len(chunks)), border=True)
    st.metric("Evaluation questions", str(len(samples)), border=True)
    st.metric("Vector index", "Ready" if index_ready else "Not built", border=True)

if not api_ready:
    st.info(
        "Add a GEMINI_API_KEY in the sidebar (or configure `.env` / Streamlit Secrets) "
        "to generate embeddings, run Gemini RAG generation, and compute Ragas metrics.",
        title="API key configuration needed before live runs",
        icon=":material/info:",
    )

st.subheader("Evaluated RAG quality dimensions", anchor=False)

cols = st.columns(3, border=True)
with cols[0]:
    st.markdown("**:material/search: Context Precision**")
    st.caption("Retrieval quality")
    st.write(
        "Measures whether relevant chunks are ranked higher than irrelevant noise in the "
        "retrieved context list relative to the ground-truth answer."
    )
    st.caption("Low scores point to chunk size, overlap, or Top-K retrieval issues.")

with cols[1]:
    st.markdown("**:material/verified_user: Faithfulness**")
    st.caption("Groundedness & hallucination check")
    st.write(
        "Decomposes the generated response into atomic claims and verifies the fraction "
        "directly supported by the retrieved context chunks."
    )
    st.caption("Low scores indicate unsupported claims or prompt/generation drift.")

with cols[2]:
    st.markdown("**:material/fact_check: Answer Relevancy**")
    st.caption("Query-to-answer alignment")
    st.write(
        "Evaluates how directly and completely the generated answer addresses the original "
        "user question without evasiveness or off-topic filler."
    )
    st.caption("Low scores reveal incomplete, tangential, or noncommittal responses.")

st.subheader("Evaluation workflow architecture", anchor=False)

with st.container(border=True):
    st.mermaid_chart(
        """
        flowchart LR
            A["PDF / TXT Upload"] --> B["Safe In-Memory Extraction"]
            B --> C["Overlap Chunking"]
            C --> D["Gemini Embeddings + FAISS"]
            E["Questions + Ground Truth"] --> F["Top-K Vector Retrieval"]
            D --> F
            F --> G["Gemini Grounded Generation"]
            G --> H["Ragas Evaluation"]
            H --> I["Diagnostics & CSV Export"]
        """,
        alt="Pipeline diagram from document upload, chunking, and FAISS indexing to Gemini generation, Ragas scoring, and CSV export",
    )

st.subheader("Quick start with sample inputs", anchor=False)

with st.container(border=True):
    st.write(
        "Load a sample reliability runbook (`acme_reliability_runbook.txt`) and 4 reference "
        "question/ground-truth pairs to test the full live RAG + Ragas pipeline end-to-end. "
        "No evaluation scores are fabricated—all embeddings, answers, and Ragas metrics are "
        "computed live against your Gemini API key."
    )
    if st.button(
        "Load sample runbook and 4 Q&A pairs",
        icon=":material/science:",
        type="primary",
        key="load_sample_kit_btn",
    ):
        filename, content, sample_questions = get_sample_kit()
        extracted = extract_document(filename, content)
        chunked = chunk_documents(
            [extracted],
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        st.session_state.documents = [extracted]
        st.session_state.chunks = chunked
        st.session_state.chunks_signature = current_chunk_signature()
        st.session_state.retriever = None
        st.session_state.index_signature = None
        st.session_state.eval_samples = sample_questions
        st.session_state.rag_outputs = []
        st.session_state.eval_result = None
        st.session_state.last_run_error = None
        st.rerun()

    if docs and samples:
        st.success(
            f"Workspace ready with {len(docs)} document(s), {len(chunks)} chunks, and "
            f"{len(samples)} evaluation questions.",
            icon=":material/check_circle:",
        )
        with st.container(horizontal=True):
            st.page_link("app_pages/documents.py", label="Inspect documents & index", icon=":material/upload_file:")
            st.page_link("app_pages/run_evaluation.py", label="Proceed to Run Evaluation", icon=":material/play_circle:")
