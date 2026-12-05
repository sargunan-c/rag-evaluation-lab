"""Tests for grounded RAG generation and partial/error handling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rag_eval_lab.dataset import EvalSample
from rag_eval_lab.document_processor import DocumentChunk
from rag_eval_lab.exceptions import (
    AuthenticationError,
    GenerationError,
    MissingAPIKeyError,
    RateLimitError,
    RetrievalError,
)
from rag_eval_lab.rag_pipeline import (
    GeminiRAGGenerator,
    format_rag_prompt,
    run_rag_pipeline,
)
from rag_eval_lab.vector_store import RAGRetriever, RetrievedChunk


class _FakeEmbedder:
    def embed_documents(self, texts):
        return np.eye(len(texts), dtype=np.float32)

    def embed_query(self, text):
        vec = np.zeros(2, dtype=np.float32)
        vec[0 if "slo" in text.lower() else 1] = 1.0
        return vec


class _FakeGenerateModels:
    def __init__(self, behaviors: list) -> None:
        self._behaviors = list(behaviors)
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: str, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        action = self._behaviors.pop(0) if self._behaviors else "Default grounded answer."
        if isinstance(action, Exception):
            raise action
        return SimpleNamespace(text=action)


class _FakeClient:
    def __init__(self, behaviors: list) -> None:
        self.models = _FakeGenerateModels(behaviors)


def test_format_rag_prompt_includes_metadata_and_question() -> None:
    chunk = DocumentChunk("doc::1", "doc.pdf", 1, "SLO is 99.95%.", (2, 3))
    prompt = format_rag_prompt(
        "What is the SLO?",
        [RetrievedChunk(chunk=chunk, score=0.9123, rank=1)],
    )
    assert "Context 1 | doc.pdf | pages 2, 3 | similarity=0.9123" in prompt
    assert "SLO is 99.95%." in prompt
    assert "What is the SLO?" in prompt


def test_generator_validation_and_empty_response() -> None:
    with pytest.raises(MissingAPIKeyError):
        GeminiRAGGenerator(api_key="")

    gen = GeminiRAGGenerator(
        api_key="test-key",
        client=_FakeClient([""]),
        sleep_fn=lambda _: None,
    )
    chunk = DocumentChunk("doc::1", "doc.txt", 1, "Context text", (1,))
    with pytest.raises(RetrievalError):
        gen.generate_answer("Question?", [])
    with pytest.raises(GenerationError):
        gen.generate_answer("Question?", [RetrievedChunk(chunk, 0.9, 1)])


def test_run_rag_pipeline_supports_partial_failure_and_fast_auth_fail() -> None:
    chunks = [
        DocumentChunk("doc::1", "doc.txt", 1, "SLO is 99.95%.", (1,)),
        DocumentChunk("doc::2", "doc.txt", 2, "Canary starts at 5%.", (1,)),
    ]
    retriever = RAGRetriever(_FakeEmbedder())
    retriever.index_chunks(chunks)

    samples = [
        EvalSample("Q1", "What is the SLO?", "99.95%"),
        EvalSample("Q2", "What is the canary?", "5%"),
    ]

    # Q1 succeeds, Q2 fails with non-retryable empty response after Q1 succeeds
    client_partial = _FakeClient(["The SLO is 99.95%.", ""])
    gen_partial = GeminiRAGGenerator(
        api_key="test-key",
        max_retries=0,
        client=client_partial,
        sleep_fn=lambda _: None,
    )
    outputs = run_rag_pipeline(samples, retriever, gen_partial, top_k=1)

    assert outputs[0].succeeded is True
    assert outputs[0].answer == "The SLO is 99.95%."
    assert outputs[1].succeeded is False
    assert outputs[1].error is not None
    assert len(outputs[1].contexts) == 1

    # Authentication error must fail fast immediately
    auth_client = _FakeClient([RuntimeError("401 API_KEY_INVALID")])
    gen_auth = GeminiRAGGenerator(
        api_key="bad-key",
        max_retries=2,
        client=auth_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(AuthenticationError):
        run_rag_pipeline(samples, retriever, gen_auth, top_k=1)

    # All samples failing with rate limit raises RateLimitError
    rate_client = _FakeClient(
        [
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            RuntimeError("429 RESOURCE_EXHAUSTED"),
        ]
    )
    gen_rate = GeminiRAGGenerator(
        api_key="test-key",
        max_retries=0,
        client=rate_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RateLimitError):
        run_rag_pipeline(samples, retriever, gen_rate, top_k=1)


def test_run_rag_pipeline_handles_empty_retrieval_safely() -> None:
    class _ZeroOnOffTopicEmbedder:
        def embed_documents(self, texts):
            return np.eye(len(texts), dtype=np.float32)

        def embed_query(self, text):
            if "unrelated" in text.lower():
                return np.zeros(2, dtype=np.float32)
            return np.array([1.0, 0.0], dtype=np.float32)

    chunks = [
        DocumentChunk("doc::1", "doc.txt", 1, "SLO availability is 99.95%.", (1,)),
        DocumentChunk("doc::2", "doc.txt", 2, "Canary starts at 5%.", (1,)),
    ]
    retriever = RAGRetriever(_ZeroOnOffTopicEmbedder())
    retriever.index_chunks(chunks)

    samples = [
        EvalSample("Q1", "Unrelated off-topic question?", "N/A"),
        EvalSample("Q2", "What is the SLO?", "99.95%"),
    ]
    gen = GeminiRAGGenerator(
        api_key="test-key",
        max_retries=0,
        client=_FakeClient(["SLO is 99.95%."]),
        sleep_fn=lambda _: None,
    )
    outputs = run_rag_pipeline(samples, retriever, gen, top_k=2)

    assert outputs[0].succeeded is False
    assert outputs[0].contexts == ()
    assert outputs[0].error is not None
    assert "similarity" in outputs[0].error.lower() or "retrieved" in outputs[0].error.lower()
    assert outputs[1].succeeded is True
    assert outputs[1].answer == "SLO is 99.95%."

    # All samples yielding empty retrieval raises RetrievalError safely
    with pytest.raises(RetrievalError):
        run_rag_pipeline(samples[:1], retriever, gen, top_k=2)
