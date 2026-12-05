"""Tests for FAISS vector retrieval and mocked Gemini embeddings client."""

from __future__ import annotations

from collections import Counter
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest

from rag_eval_lab.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_TOP_K
from rag_eval_lab.dataset import get_sample_kit
from rag_eval_lab.document_processor import DocumentChunk, chunk_documents, extract_document
from rag_eval_lab.embeddings import GeminiEmbeddingsClient
from rag_eval_lab.exceptions import (
    AuthenticationError,
    MissingAPIKeyError,
    RateLimitError,
    RetrievalError,
    ValidationError,
)
from rag_eval_lab.vector_store import FAISSVectorStore, RAGRetriever


class _FakeEmbedModels:
    def __init__(self, fail_times: int = 0, error_factory=None) -> None:
        self.calls: list[dict] = []
        self._fail_times = fail_times
        self._error_factory = error_factory

    def embed_content(self, *, model: str, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._fail_times > 0:
            self._fail_times -= 1
            raise self._error_factory()

        items = [contents] if isinstance(contents, str) else list(contents)
        embeddings = []
        for idx, text in enumerate(items):
            # Deterministic orthogonal-ish embedding per keyword
            vec = [
                1.0 if "slo" in text.lower() else 0.1,
                1.0 if "redis" in text.lower() else 0.1,
                1.0 if "canary" in text.lower() else 0.1,
                0.05 * (idx + 1),
            ]
            embeddings.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=embeddings)


class _FakeGenAIClient:
    def __init__(self, fail_times: int = 0, error_factory=None) -> None:
        self.models = _FakeEmbedModels(fail_times=fail_times, error_factory=error_factory)


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk("doc::1", "doc.txt", 1, "SLO availability is 99.95%.", (1,)),
        DocumentChunk("doc::2", "doc.txt", 2, "Redis caching uses 300s TTL.", (1,)),
        DocumentChunk("doc::3", "doc.txt", 3, "Canary rollouts begin at 5%.", (2,)),
    ]


def test_faiss_vector_store_ranks_cosine_similarity_accurately() -> None:
    chunks = _sample_chunks()
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    store = FAISSVectorStore()
    store.build(chunks, vectors)

    hits = store.search(np.array([0.70, 0.98, 0.02], dtype=np.float32), top_k=2)
    assert len(hits) == 2
    assert hits[0].rank == 1
    assert hits[1].rank == 2
    assert hits[0].chunk.chunk_id == "doc::2"
    assert hits[1].chunk.chunk_id == "doc::1"
    assert hits[0].score > hits[1].score

    # Weak trailing match (0.0509 vs 0.9985) is pruned under default thresholds,
    # while explicit zero thresholds preserve raw unfiltered top-k ordering.
    pruned = store.search(np.array([0.05, 0.98, 0.02], dtype=np.float32), top_k=2)
    assert [h.chunk.chunk_id for h in pruned] == ["doc::2"]

    unfiltered = store.search(
        np.array([0.05, 0.98, 0.02], dtype=np.float32),
        top_k=2,
        min_similarity=0.0,
        min_score_ratio=0.0,
    )
    assert [h.chunk.chunk_id for h in unfiltered] == ["doc::2", "doc::1"]
    assert unfiltered[0].score > unfiltered[1].score


def test_faiss_vector_store_handles_invalid_inputs() -> None:
    store = FAISSVectorStore()
    with pytest.raises(RetrievalError):
        store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=2)

    chunks = _sample_chunks()
    with pytest.raises(RetrievalError):
        store.build(chunks, np.array([[1.0, 0.0]], dtype=np.float32))

    with pytest.raises(RetrievalError):
        store.build(
            chunks[:1],
            np.array([[np.nan, 1.0]], dtype=np.float32),
        )

    store.build(chunks, np.eye(3, dtype=np.float32))
    with pytest.raises(ValidationError):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=0)
    with pytest.raises(RetrievalError):
        store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1)
    with pytest.raises(ValidationError):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=1, min_similarity=1.5)
    with pytest.raises(ValidationError):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=1, min_score_ratio=1.2)


def test_faiss_vector_store_pruning_fallback_and_empty_results() -> None:
    chunks = _sample_chunks()
    # 6D vectors so we can test low positive score (< 0.15) with strongest-match fallback,
    # non-positive queries returning [], strict explicit cutoffs, and multi-hit pruning.
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store = FAISSVectorStore()
    store.build(chunks, vectors)

    # Zero-norm and negative/orthogonal queries have no positive alignment -> []
    assert store.search(np.zeros(6, dtype=np.float32), top_k=3) == []
    assert store.search(np.array([-1.0, -0.5, -0.2, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3) == []
    assert store.search(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32), top_k=3) == []

    # When strongest positive candidate is below default min_similarity=0.15 (0.10 > 0),
    # default search preserves Rank #1 while pruning weaker tail candidates.
    weak_positive_query = np.array([0.10, 0.02, 0.0, 0.9947, 0.0, 0.0], dtype=np.float32)
    fallback_hits = store.search(weak_positive_query, top_k=3)
    assert len(fallback_hits) == 1
    assert fallback_hits[0].chunk.chunk_id == "doc::1"
    assert fallback_hits[0].rank == 1
    assert 0.0 < fallback_hits[0].score < 0.15

    # Explicit strict min_similarity enforces hard cutoff and returns [] safely.
    assert store.search(weak_positive_query, top_k=3, min_similarity=0.50) == []

    # High-baseline dense similarity simulation: keeps close relevant #2, prunes weak #3.
    dense_query = np.array([0.78, 0.60, 0.25, 0.0, 0.0, 0.0], dtype=np.float32)
    dense_hits = store.search(dense_query, top_k=3)
    assert [h.chunk.chunk_id for h in dense_hits] == ["doc::1", "doc::2"]
    assert [h.rank for h in dense_hits] == [1, 2]


def test_gemini_embeddings_batches_and_retrieves_with_mock_client() -> None:
    fake_client = _FakeGenAIClient()
    embedder = GeminiEmbeddingsClient(
        api_key="test-key",
        model="gemini-embedding-001",
        batch_size=2,
        client=fake_client,
        sleep_fn=lambda _: None,
    )
    retriever = RAGRetriever(embedder)
    count = retriever.index_chunks(_sample_chunks())

    assert count == 3
    # 3 chunks with batch_size=2 => 2 embed_content calls
    assert len(fake_client.models.calls) == 2

    hits = retriever.retrieve("What is the Redis TTL?", top_k=2)
    assert hits[0].chunk.chunk_id == "doc::2"


def test_gemini_embeddings_retries_on_429_and_fails_fast_on_auth_error() -> None:
    with pytest.raises(MissingAPIKeyError):
        GeminiEmbeddingsClient(api_key="  ")

    rate_limited_client = _FakeGenAIClient(
        fail_times=2,
        error_factory=lambda: RuntimeError("429 RESOURCE_EXHAUSTED quota limit"),
    )
    sleeps: list[float] = []
    embedder = GeminiEmbeddingsClient(
        api_key="test-key",
        max_retries=2,
        client=rate_limited_client,
        sleep_fn=sleeps.append,
    )
    vec = embedder.embed_query("SLO query")
    assert vec.shape == (4,)
    assert len(sleeps) == 2

    exhausted_client = _FakeGenAIClient(
        fail_times=5,
        error_factory=lambda: RuntimeError("429 RESOURCE_EXHAUSTED"),
    )
    embedder_exhausted = GeminiEmbeddingsClient(
        api_key="test-key",
        max_retries=1,
        client=exhausted_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RateLimitError):
        embedder_exhausted.embed_query("SLO query")

    auth_client = _FakeGenAIClient(
        fail_times=1,
        error_factory=lambda: RuntimeError("401 API_KEY_INVALID"),
    )
    auth_embedder = GeminiEmbeddingsClient(
        api_key="bad-key",
        max_retries=3,
        client=auth_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(AuthenticationError):
        auth_embedder.embed_query("SLO query")
    assert len(auth_client.models.calls) == 1


class _OfflineLexicalTfIdfEmbedder:
    """Deterministic text-only TF-IDF embedder for offline regression testing."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None

    @staticmethod
    def _features(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        subwords = [f"c3:{w[i : i + 3]}" for w in words if len(w) >= 4 for i in range(len(w) - 2)]
        return words + words + bigrams + subwords

    def embed_documents(self, texts):
        doc_tfs = [Counter(self._features(t)) for t in texts]
        df: Counter[str] = Counter()
        for tf in doc_tfs:
            df.update(tf.keys())
        sorted_vocab = sorted(df.keys())
        self._vocab = {tok: idx for idx, tok in enumerate(sorted_vocab)}
        n_docs = len(texts)
        self._idf = np.array(
            [math.log((1 + n_docs) / (1 + df[t])) + 1.0 for t in sorted_vocab],
            dtype=np.float32,
        )
        mat = np.zeros((n_docs, len(self._vocab)), dtype=np.float32)
        for row, tf in enumerate(doc_tfs):
            for tok, cnt in tf.items():
                idx = self._vocab[tok]
                mat[row, idx] = (1.0 + math.log(cnt)) * self._idf[idx]
        return mat

    def embed_query(self, text: str):
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        for tok, cnt in Counter(self._features(text)).items():
            idx = self._vocab.get(tok)
            if idx is not None and self._idf is not None:
                vec[idx] = (1.0 + math.log(cnt)) * self._idf[idx]
        return vec


def test_acme_q3_retrieval_ranks_caching_chunk_above_incident_escalation() -> None:
    filename, raw_bytes, samples = get_sample_kit()
    doc = extract_document(filename, raw_bytes)
    chunks = chunk_documents(
        [doc],
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )

    retriever = RAGRetriever(_OfflineLexicalTfIdfEmbedder())
    retriever.index_chunks(chunks)

    sample_by_id = {s.sample_id: s for s in samples}
    q3_hits = retriever.retrieve(sample_by_id["Q3"].question, top_k=DEFAULT_TOP_K)
    assert len(q3_hits) == 1
    top_q3 = q3_hits[0]

    assert "Embedding index refreshes run every 6 hours" in top_q3.chunk.text
    assert "invalidated immediately on inventory SKU updates through Kafka change-data-capture events" in top_q3.chunk.text
    assert "SEV-1" not in top_q3.chunk.text
    assert "Incident Escalation" not in top_q3.chunk.text

    # Unrelated incident escalation and other weak sections are filtered out of Q3 hits,
    # and even unfiltered top-k ranks Q3's caching chunk strictly above incident escalation.
    incident_hits = [h for h in q3_hits if "SEV-1" in h.chunk.text or "Incident Escalation" in h.chunk.text]
    assert incident_hits == []

    unfiltered_q3 = retriever.retrieve(
        sample_by_id["Q3"].question,
        top_k=DEFAULT_TOP_K,
        min_similarity=0.0,
        min_score_ratio=0.0,
    )
    unfiltered_incident = [h for h in unfiltered_q3 if "SEV-1" in h.chunk.text]
    assert unfiltered_incident
    assert unfiltered_q3[0].chunk.chunk_id == top_q3.chunk.chunk_id
    assert unfiltered_q3[0].score > max(h.score for h in unfiltered_incident)

    # Verify Q1, Q2, and Q4 filter unrelated chunks and retain supporting evidence at Rank #1
    q1_hits = retriever.retrieve(sample_by_id["Q1"].question, top_k=DEFAULT_TOP_K)
    assert len(q1_hits) == 1
    assert "99.95%" in q1_hits[0].chunk.text
    assert "220 milliseconds" in q1_hits[0].chunk.text

    q2_hits = retriever.retrieve(sample_by_id["Q2"].question, top_k=DEFAULT_TOP_K)
    assert len(q2_hits) == 1
    assert "5 minutes" in q2_hits[0].chunk.text
    assert "Engineering Manager" in q2_hits[0].chunk.text

    q4_hits = retriever.retrieve(sample_by_id["Q4"].question, top_k=DEFAULT_TOP_K)
    assert len(q4_hits) == 1
    assert "5% traffic" in q4_hits[0].chunk.text
    assert "25% and 100%" in q4_hits[0].chunk.text

    # Smaller chunks spanning Section 2 still retain multiple relevant chunks while pruning SEV-1
    fine_chunks = chunk_documents([doc], chunk_size=250, chunk_overlap=50)
    fine_retriever = RAGRetriever(_OfflineLexicalTfIdfEmbedder())
    fine_retriever.index_chunks(fine_chunks)
    fine_q3 = fine_retriever.retrieve(sample_by_id["Q3"].question, top_k=DEFAULT_TOP_K)
    combined_fine_q3 = "\n".join(h.chunk.text for h in fine_q3)
    assert len(fine_q3) >= 2
    assert "Embedding index refreshes run every 6 hours" in combined_fine_q3
    assert "Kafka change-data-capture events" in combined_fine_q3
    assert "SEV-1" not in combined_fine_q3
