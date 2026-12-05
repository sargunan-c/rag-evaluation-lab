"""FAISS-backed in-memory vector store for cosine-similarity chunk retrieval."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, Sequence

import faiss
import numpy as np

from rag_eval_lab.config import DEFAULT_MIN_SCORE_RATIO, DEFAULT_MIN_SIMILARITY
from rag_eval_lab.document_processor import DocumentChunk
from rag_eval_lab.exceptions import RetrievalError, ValidationError


class EmbeddingsProvider(Protocol):
    """Protocol for embedding backends (Gemini API or test mocks)."""

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of document chunk texts into a 2D float32 array."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string into a 1D float32 vector."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk paired with its similarity score and rank."""

    chunk: DocumentChunk
    score: float
    rank: int


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Safely L2-normalize rows of a 2D float32 matrix without dividing by zero."""
    vectors = np.ascontiguousarray(matrix, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise RetrievalError(
            "Embedding matrix has invalid shape for indexing.",
            guidance="Verify that document chunks and embeddings are non-empty.",
        )
    if not np.isfinite(vectors).all():
        raise RetrievalError(
            "Embedding matrix contains NaN or infinite values.",
            guidance="Re-run embedding generation before building the vector index.",
        )

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(vectors / safe_norms, dtype=np.float32)


def _validate_similarity_thresholds(min_similarity: float, min_score_ratio: float) -> tuple[float, float]:
    """Validate cosine similarity floor and relative top-match retention ratio."""
    if not isinstance(min_similarity, (int, float)) or isinstance(min_similarity, bool) or not math.isfinite(min_similarity) or not (-1.0 <= float(min_similarity) <= 1.0):
        raise ValidationError(
            "min_similarity must be a finite number in [-1.0, 1.0].",
            guidance="Choose a cosine similarity threshold between -1.0 and 1.0.",
        )
    if not isinstance(min_score_ratio, (int, float)) or isinstance(min_score_ratio, bool) or not math.isfinite(min_score_ratio) or not (0.0 <= float(min_score_ratio) <= 1.0):
        raise ValidationError(
            "min_score_ratio must be a finite number in [0.0, 1.0].",
            guidance="Choose a relative score ratio between 0.0 and 1.0.",
        )
    return float(min_similarity), float(min_score_ratio)


class FAISSVectorStore:
    """In-memory FAISS IndexFlatIP store using L2-normalized vectors for cosine similarity."""

    def __init__(
        self,
        *,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        min_score_ratio: float = DEFAULT_MIN_SCORE_RATIO,
    ) -> None:
        self._min_similarity, self._min_score_ratio = _validate_similarity_thresholds(
            min_similarity,
            min_score_ratio,
        )
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[DocumentChunk] = []
        self._dimension: int = 0

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_built(self) -> bool:
        return self._index is not None and len(self._chunks) > 0

    def build(self, chunks: Sequence[DocumentChunk], embeddings: np.ndarray) -> None:
        """Populate the FAISS index from document chunks and matching embedding vectors."""
        if not chunks:
            raise RetrievalError(
                "Cannot build vector index without document chunks.",
                guidance="Upload and chunk at least one valid document first.",
            )

        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(chunks):
            raise RetrievalError(
                f"Embedding count mismatch: expected {len(chunks)} vectors, got shape {arr.shape}.",
                guidance="Rebuild the document index after updating chunk settings.",
            )

        normalized = _l2_normalize_rows(arr)
        dim = int(normalized.shape[1])

        index = faiss.IndexFlatIP(dim)
        index.add(normalized)

        self._index = index
        self._chunks = list(chunks)
        self._dimension = dim

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
        *,
        min_similarity: float | None = None,
        min_score_ratio: float | None = None,
        allow_best_fallback: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks up to top_k ordered by descending cosine similarity.

        Prunes weak lower-ranked chunks that fall below the cosine floor or lose more
        than ``(1 - min_score_ratio)`` relative to the strongest match. Non-positive
        cosine matches (<= 0.0) are never returned. When positive candidates exist under
        default thresholds, the strongest match is preserved unless a strict explicit
        ``min_similarity`` override excludes it.
        """
        if not self.is_built or self._index is None:
            raise RetrievalError(
                "Vector index is empty or has not been built yet.",
                guidance="Upload documents and generate embeddings before running retrieval.",
            )

        if top_k < 1:
            raise ValidationError(
                "top_k must be at least 1.",
                guidance="Select a positive value for Top-K retrieval.",
            )

        threshold, ratio = _validate_similarity_thresholds(
            self._min_similarity if min_similarity is None else min_similarity,
            self._min_score_ratio if min_score_ratio is None else min_score_ratio,
        )
        use_best_fallback = (
            (min_similarity is None) if allow_best_fallback is None else bool(allow_best_fallback)
        )

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        if q_vec.ndim == 1:
            q_vec = q_vec.reshape(1, -1)
        if q_vec.ndim != 2 or q_vec.shape[0] != 1 or q_vec.shape[1] != self._dimension:
            raise RetrievalError(
                f"Query embedding dimension mismatch: expected (1, {self._dimension}), got {q_vec.shape}.",
                guidance="Ensure the query uses the same embedding model as the indexed documents.",
            )

        q_normalized = _l2_normalize_rows(q_vec)
        k = min(top_k, self.size)
        scores, indices = self._index.search(q_normalized, k)

        candidates: list[tuple[int, float]] = []
        for raw_score, raw_idx in zip(scores[0], indices[0]):
            idx = int(raw_idx)
            score = float(raw_score)
            if 0 <= idx < len(self._chunks) and math.isfinite(score):
                candidates.append((idx, score))

        if not candidates or candidates[0][1] <= 0.0:
            return []

        top_score = candidates[0][1]
        cutoff = max(threshold, top_score * ratio)
        filtered = [
            (idx, score)
            for idx, score in candidates
            if score > 0.0 and score >= cutoff
        ]
        if not filtered and use_best_fallback:
            filtered = [candidates[0]]

        return [
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=score,
                rank=rank_counter,
            )
            for rank_counter, (idx, score) in enumerate(filtered, start=1)
        ]


class RAGRetriever:
    """Coordinates embedding generation and FAISS similarity retrieval."""

    def __init__(
        self,
        embedder: EmbeddingsProvider,
        *,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        min_score_ratio: float = DEFAULT_MIN_SCORE_RATIO,
    ) -> None:
        self.embedder = embedder
        self.store = FAISSVectorStore(
            min_similarity=min_similarity,
            min_score_ratio=min_score_ratio,
        )

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Embed all chunks and build the in-memory FAISS index."""
        if not chunks:
            raise RetrievalError(
                "No chunks provided to index.",
                guidance="Upload and chunk at least one valid document first.",
            )
        texts = [chunk.text for chunk in chunks]
        vectors = self.embedder.embed_documents(texts)
        self.store.build(chunks, vectors)
        return self.store.size

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        *,
        min_similarity: float | None = None,
        min_score_ratio: float | None = None,
        allow_best_fallback: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a query string and return relevant chunks up to top_k."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationError(
                "Retrieval query cannot be empty.",
                guidance="Provide a non-empty question string.",
            )
        query_vec = self.embedder.embed_query(cleaned)
        return self.store.search(
            query_vec,
            top_k=top_k,
            min_similarity=min_similarity,
            min_score_ratio=min_score_ratio,
            allow_best_fallback=allow_best_fallback,
        )
