"""Execute end-to-end indexing, RAG generation, and Ragas metric evaluation."""

from __future__ import annotations

import streamlit as st

from rag_eval_lab.dataset import validate_eval_samples
from rag_eval_lab.embeddings import GeminiEmbeddingsClient
from rag_eval_lab.evaluator import METRIC_LABELS, evaluate_rag_outputs
from rag_eval_lab.exceptions import (
    EmptyDocumentError,
    MissingAPIKeyError,
    RAGEvalLabError,
)
from rag_eval_lab.rag_pipeline import GeminiRAGGenerator, run_rag_pipeline
from rag_eval_lab.ui.state import (
    current_index_signature,
    get_active_api_key,
    get_active_config,
    is_index_ready,
)
from rag_eval_lab.utils import classify_api_error, sanitize_error_message
from rag_eval_lab.vector_store import RAGRetriever

cfg = get_active_config()
api_key = get_active_api_key()
docs = st.session_state.get("documents", [])
chunks = st.session_state.get("chunks", [])
samples = st.session_state.get("eval_samples", [])
index_ready = is_index_ready()

st.subheader("Pre-flight readiness check", anchor=False)

with st.container(horizontal=True):
    st.metric(
        "API key",
        "Configured" if api_key else "Missing",
        border=True,
    )
    st.metric(
        "Document chunks",
        f"{len(chunks)} ({len(docs)} docs)",
        border=True,
    )
    st.metric(
        "FAISS index",
        "Ready" if index_ready else "Auto-build on run",
        border=True,
    )
    st.metric(
        "Dataset rows",
        str(len(samples)),
        border=True,
    )

with st.container(border=True):
    st.markdown("**Active evaluation configuration**")
    st.table(
        {
            "Generator & judge LLM": cfg.llm_model,
            "Embedding model": cfg.embedding_model,
            "Chunk size / overlap": f"{cfg.chunk_size} / {cfg.chunk_overlap} chars",
            "Top-K retrieval": str(cfg.top_k),
            "Weak metric threshold": f"{cfg.weak_threshold:.2f}",
            "Metrics": "Context Precision, Faithfulness, Answer Relevancy",
        },
        border="horizontal",
        width="content",
        alt="Active evaluation configuration showing LLM, embedding model, chunking, retrieval Top-K, and weak threshold",
    )

run_clicked = st.button(
    "Run full RAG + Ragas evaluation",
    type="primary",
    icon=":material/play_arrow:",
    width="stretch",
    key="run_eval_btn",
)

if run_clicked:
    st.session_state.last_run_error = None
    try:
        if not api_key:
            raise MissingAPIKeyError()
        if not chunks:
            raise EmptyDocumentError(
                "No processed document chunks are available.",
                guidance="Upload and process at least one PDF or TXT document first.",
            )
        validated_samples = validate_eval_samples(samples)

        progress_bar = st.progress(0, text="Initializing RAG evaluation run...")
        with st.status("Running RAG pipeline & Ragas evaluation...", expanded=True) as status_box:
            # Stage 1: Build vector index if needed
            if not is_index_ready():
                st.write(
                    f"Stage 1/3: Embedding {len(chunks)} chunks with `{cfg.embedding_model}` "
                    "and building FAISS index..."
                )
                progress_bar.progress(10, text="Building FAISS vector index...")
                embedder = GeminiEmbeddingsClient(
                    api_key=api_key,
                    model=cfg.embedding_model,
                    timeout_seconds=cfg.request_timeout_seconds,
                    max_retries=cfg.max_retries,
                )
                retriever = RAGRetriever(
                    embedder,
                    min_similarity=cfg.min_similarity,
                    min_score_ratio=cfg.min_score_ratio,
                )
                retriever.index_chunks(chunks)
                st.session_state.retriever = retriever
                st.session_state.index_signature = current_index_signature()
            else:
                st.write("Stage 1/3: Reusing current FAISS vector index.")
                retriever = st.session_state.retriever

            progress_bar.progress(25, text="Running top-K retrieval & Gemini generation...")
            st.write(
                f"Stage 2/3: Retrieving top-{cfg.top_k} chunks and generating grounded answers "
                f"via `{cfg.llm_model}`..."
            )
            generator = GeminiRAGGenerator(
                api_key=api_key,
                model=cfg.llm_model,
                temperature=cfg.temperature,
                timeout_seconds=cfg.request_timeout_seconds,
                max_retries=cfg.max_retries,
            )

            def _on_rag_progress(done: int, total: int, item) -> None:
                pct = 25 + int((done / max(total, 1)) * 30)
                progress_bar.progress(
                    min(pct, 55),
                    text=f"Generating RAG answer {done}/{total} ({item.sample_id})...",
                )

            rag_outputs = run_rag_pipeline(
                validated_samples,
                retriever,
                generator,
                top_k=cfg.top_k,
                progress_callback=_on_rag_progress,
            )
            st.session_state.rag_outputs = rag_outputs

            st.write(
                "Stage 3/3: Computing Ragas Context Precision, Faithfulness, and "
                "Answer Relevancy..."
            )

            def _on_eval_progress(done: int, total: int, label: str) -> None:
                pct = 55 + int((done / max(total, 1)) * 45)
                progress_bar.progress(min(pct, 100), text=f"Evaluating {label} ({done}/{total})...")

            eval_result = evaluate_rag_outputs(
                rag_outputs,
                api_key=api_key,
                config=cfg,
                weak_threshold=cfg.weak_threshold,
                progress_callback=_on_eval_progress,
            )
            st.session_state.eval_result = eval_result
            progress_bar.progress(100, text="Evaluation complete.")
            status_box.update(
                label="RAG evaluation completed",
                state="complete",
                expanded=False,
            )

        if eval_result.warnings or eval_result.partial_questions or eval_result.failed_questions:
            warning_lines = "\n".join(f"- {w}" for w in eval_result.warnings[:8])
            summary_body = (
                "Evaluation finished with partial or per-question failures. "
                "Missing scores were preserved as N/A rather than fabricated."
            )
            st.warning(
                f"{summary_body}\n{warning_lines}" if warning_lines else summary_body,
                title="Completed with warnings",
                icon=":material/warning:",
            )
        else:
            st.success(
                f"Evaluated {eval_result.total_questions} question(s) across all 3 Ragas metrics.",
                icon=":material/check_circle:",
            )

    except RAGEvalLabError as exc:
        safe_msg = sanitize_error_message(exc.message, secret=api_key)
        st.session_state.last_run_error = (safe_msg, exc.guidance)
        st.error(safe_msg, title="Evaluation could not complete", icon=":material/error:")
        if exc.guidance:
            st.info(exc.guidance, title="Recommended action", icon=":material/info:")
    except Exception as exc:
        classified = classify_api_error(exc, secret=api_key)
        st.session_state.last_run_error = (classified.message, classified.guidance)
        st.error(
            classified.message,
            title="Unexpected evaluation failure",
            icon=":material/error:",
        )
        if classified.guidance:
            st.info(classified.guidance, title="Recommended action", icon=":material/info:")

if st.session_state.get("eval_result") is not None:
    res = st.session_state.eval_result
    st.divider()
    st.subheader("Latest run summary", anchor=False)
    with st.container(horizontal=True):
        for key, label in METRIC_LABELS.items():
            score = res.aggregate_scores.get(key)
            val_text = f"{score:.3f}" if score is not None else "N/A"
            if score is None:
                delta_text = "Failed (no score)"
                delta_color = "off"
            elif score >= res.weak_threshold:
                delta_text = f"Pass (>= {res.weak_threshold:.2f})"
                delta_color = "normal"
            else:
                delta_text = f"Weak (< {res.weak_threshold:.2f})"
                delta_color = "inverse"
            st.metric(
                label,
                val_text,
                delta=delta_text,
                delta_color=delta_color,
                border=True,
                height="stretch",
            )

    st.page_link(
        "app_pages/results.py",
        label="Open full Results Dashboard & CSV export",
        icon=":material/analytics:",
    )
elif not api_key or not chunks or not samples:
    st.info(
        "Complete the missing prerequisites shown above before launching a live run.",
        title="Setup checklist",
        icon=":material/info:",
    )
