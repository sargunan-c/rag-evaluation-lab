"""Document upload, safe text extraction, chunk inspection, and FAISS indexing."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from rag_eval_lab.document_processor import chunk_documents, extract_document
from rag_eval_lab.embeddings import GeminiEmbeddingsClient
from rag_eval_lab.exceptions import RAGEvalLabError
from rag_eval_lab.ui.state import (
    current_chunk_signature,
    current_index_signature,
    get_active_api_key,
    get_active_config,
    is_index_ready,
)
from rag_eval_lab.utils import classify_api_error
from rag_eval_lab.vector_store import RAGRetriever

cfg = get_active_config()

st.subheader("1. Upload & process PDF or TXT documents", anchor=False)
st.caption(
    "Documents are processed strictly in memory and never persisted to disk. "
    "Adjust chunk size and overlap in the sidebar."
)

uploaded_files = st.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True,
    key="doc_uploader",
    help="Supported formats: .pdf and .txt (up to 10 MB per file by default).",
)

with st.container(horizontal=True):
    process_clicked = st.button(
        "Process uploaded documents",
        type="primary",
        icon=":material/content_cut:",
        key="process_docs_btn",
    )
    clear_clicked = st.button(
        "Clear corpus",
        icon=":material/delete:",
        key="clear_docs_btn",
        disabled=not st.session_state.get("documents"),
    )

if clear_clicked:
    st.session_state.documents = []
    st.session_state.chunks = []
    st.session_state.chunks_signature = None
    st.session_state.retriever = None
    st.session_state.index_signature = None
    st.session_state.rag_outputs = []
    st.session_state.eval_result = None
    st.rerun()

if process_clicked:
    if not uploaded_files:
        st.warning(
            "Select at least one PDF or TXT file before processing.",
            title="No files selected",
            icon=":material/warning:",
        )
    else:
        extracted_docs = []
        file_errors: list[tuple[str, str, str]] = []
        for uploaded in uploaded_files:
            try:
                doc = extract_document(uploaded.name, uploaded.getvalue())
                extracted_docs.append(doc)
            except RAGEvalLabError as exc:
                file_errors.append((uploaded.name, exc.message, exc.guidance))
            except Exception as exc:
                file_errors.append((uploaded.name, str(exc), "Verify the file format and retry."))

        for fname, msg, guidance in file_errors:
            st.error(
                f"{msg}\n\nGuidance: {guidance}" if guidance else msg,
                title=f"Failed to process {fname}",
                icon=":material/error:",
            )

        if extracted_docs:
            try:
                chunked = chunk_documents(
                    extracted_docs,
                    chunk_size=cfg.chunk_size,
                    chunk_overlap=cfg.chunk_overlap,
                )
                st.session_state.documents = extracted_docs
                st.session_state.chunks = chunked
                st.session_state.chunks_signature = current_chunk_signature()
                st.session_state.retriever = None
                st.session_state.index_signature = None
                st.session_state.rag_outputs = []
                st.session_state.eval_result = None
                st.success(
                    f"Extracted {len(extracted_docs)} document(s) into {len(chunked)} chunk(s).",
                    icon=":material/check_circle:",
                )
            except RAGEvalLabError as exc:
                st.error(
                    f"{exc.message}\n\nGuidance: {exc.guidance}" if exc.guidance else exc.message,
                    title="Chunking failed",
                    icon=":material/error:",
                )

# Keep chunks synchronized if sidebar chunk settings changed after upload.
docs = st.session_state.get("documents", [])
if docs and st.session_state.get("chunks_signature") != current_chunk_signature():
    try:
        st.session_state.chunks = chunk_documents(
            docs,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        st.session_state.chunks_signature = current_chunk_signature()
    except RAGEvalLabError as exc:
        st.error(exc.message, title="Chunk parameter error", icon=":material/error:")

chunks = st.session_state.get("chunks", [])

if docs:
    st.subheader("2. Extracted documents & chunk preview", anchor=False)

    doc_df = pd.DataFrame(
        [
            {
                "filename": d.filename,
                "type": d.file_type.upper(),
                "pages": d.page_count,
                "characters": d.char_count,
                "size_kb": round(d.size_bytes / 1024, 1),
            }
            for d in docs
        ]
    )
    st.dataframe(
        doc_df,
        hide_index=True,
        alt="Summary table of extracted documents including page counts and character totals",
    )

    if chunks:
        avg_len = round(sum(c.char_count for c in chunks) / len(chunks))
        with st.container(horizontal=True):
            st.metric("Total chunks", str(len(chunks)), border=True)
            st.metric("Average chunk length", f"{avg_len} chars", border=True)
            st.metric("Chunk overlap", f"{cfg.chunk_overlap} chars", border=True)

        source_names = ["All documents"] + sorted({c.source_name for c in chunks})
        selected_source = (
            st.selectbox("Filter chunks by document", source_names, key="chunk_source_filter")
            if len(source_names) > 2
            else "All documents"
        )
        visible_chunks = (
            chunks
            if selected_source == "All documents"
            else [c for c in chunks if c.source_name == selected_source]
        )

        chunk_df = pd.DataFrame(
            [
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source_name,
                    "pages": ", ".join(str(p) for p in c.page_numbers) or "1",
                    "chars": c.char_count,
                    "text": c.text,
                }
                for c in visible_chunks
            ]
        )
        st.dataframe(
            chunk_df,
            hide_index=True,
            column_config={
                "chunk_id": st.column_config.TextColumn("Chunk ID", width="medium"),
                "source": st.column_config.TextColumn("Source", width="small"),
                "pages": st.column_config.TextColumn("Pages", width="small"),
                "chars": st.column_config.NumberColumn("Chars", format="%d"),
                "text": st.column_config.TextColumn("Chunk content", width="large"),
            },
            alt="Preview of text chunks generated from uploaded documents",
        )

    st.subheader("3. Embeddings & FAISS vector index", anchor=False)

    index_current = is_index_ready()
    if index_current:
        retriever = st.session_state.retriever
        st.success(
            f"FAISS vector index is built and current ({retriever.store.size} vectors, "
            f"{retriever.store.dimension} dimensions, model `{cfg.embedding_model}`).",
            icon=":material/check_circle:",
        )
    elif st.session_state.get("retriever") is not None:
        st.warning(
            "Corpus, chunking, or embedding settings changed since the index was built. "
            "Rebuild the FAISS index before evaluating.",
            title="Index out of date",
            icon=":material/warning:",
        )

    if st.button(
        "Build FAISS vector index" if not index_current else "Rebuild FAISS vector index",
        type="primary",
        icon=":material/memory:",
        key="build_index_btn",
        disabled=not chunks,
    ):
        api_key = get_active_api_key()
        if not api_key:
            st.error(
                "Gemini API key is required to generate embeddings. Add it in the sidebar.",
                title="Missing API key",
                icon=":material/key_off:",
            )
        else:
            with st.spinner(
                f"Generating embeddings for {len(chunks)} chunk(s) using {cfg.embedding_model}..."
            ):
                try:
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
                    indexed_count = retriever.index_chunks(chunks)
                    st.session_state.retriever = retriever
                    st.session_state.index_signature = current_index_signature()
                    st.success(
                        f"Indexed {indexed_count} chunks into FAISS (dim={retriever.store.dimension}).",
                        icon=":material/check_circle:",
                    )
                except RAGEvalLabError as exc:
                    st.error(
                        f"{exc.message}\n\nGuidance: {exc.guidance}"
                        if exc.guidance
                        else exc.message,
                        title="Embedding / indexing failed",
                        icon=":material/error:",
                    )
                except Exception as exc:
                    classified = classify_api_error(exc, secret=api_key)
                    st.error(
                        f"{classified.message}\n\nGuidance: {classified.guidance}",
                        title="Embedding / indexing failed",
                        icon=":material/error:",
                    )

    if is_index_ready():
        st.subheader("4. Retrieval sandbox check", anchor=False)
        with st.form("retrieval_probe_form"):
            probe_query = st.text_input(
                "Test retrieval query",
                placeholder="Enter a question to inspect top-K retrieved chunks...",
            )
            probe_submit = st.form_submit_button(
                "Retrieve top-K chunks",
                icon=":material/search:",
            )

        if probe_submit:
            if not probe_query.strip():
                st.warning("Enter a non-empty query string.", icon=":material/warning:")
            else:
                api_key = get_active_api_key()
                try:
                    hits = st.session_state.retriever.retrieve(probe_query, top_k=cfg.top_k)
                    if not hits:
                        st.info(
                            "No document chunks passed the minimum similarity threshold for this query.",
                            title="No relevant chunks retrieved",
                            icon=":material/info:",
                        )
                    for hit in hits:
                        pages = ", ".join(str(p) for p in hit.chunk.page_numbers) or "1"
                        with st.container(border=True):
                            st.caption(
                                f"Rank #{hit.rank} | {hit.chunk.chunk_id} | pages {pages} | "
                                f"cosine similarity = {hit.score:.4f}"
                            )
                            st.write(hit.chunk.text)
                except RAGEvalLabError as exc:
                    st.error(
                        f"{exc.message}\n\nGuidance: {exc.guidance}"
                        if exc.guidance
                        else exc.message,
                        title="Retrieval probe failed",
                        icon=":material/error:",
                    )
                except Exception as exc:
                    classified = classify_api_error(exc, secret=api_key)
                    st.error(
                        f"{classified.message}\n\nGuidance: {classified.guidance}",
                        title="Retrieval probe failed",
                        icon=":material/error:",
                    )
else:
    st.info(
        "Upload one or more `.pdf` or `.txt` files above, or load the sample runbook from "
        "the Overview page.",
        title="No documents loaded yet",
        icon=":material/info:",
    )
