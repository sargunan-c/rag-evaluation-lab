"""RAG answer generation over retrieved context chunks using Google Gemini."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from google.genai import types

from rag_eval_lab.config import (
    DEFAULT_LLM_MODEL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
)
from rag_eval_lab.dataset import EvalSample
from rag_eval_lab.embeddings import create_genai_client
from rag_eval_lab.exceptions import (
    AuthenticationError,
    GenerationError,
    MissingAPIKeyError,
    RAGEvalLabError,
    RetrievalError,
)
from rag_eval_lab.utils import retry_with_backoff, sanitize_error_message
from rag_eval_lab.vector_store import RAGRetriever, RetrievedChunk

RAG_SYSTEM_INSTRUCTION = (
    "You are an accurate technical question-answering engine under evaluation. "
    "Answer the user's question strictly using ONLY the provided retrieved context passages. "
    "Do not extrapolate, invent facts, or rely on outside knowledge. "
    "If the retrieved passages do not contain enough information to answer the question, "
    "explicitly state which part of the question is not supported by the retrieved context."
)


@dataclass(frozen=True)
class RAGSampleOutput:
    """Generated answer and retrieved context payload for one evaluation question."""

    sample_id: str
    question: str
    ground_truth: str
    answer: str
    contexts: tuple[str, ...]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    error: str | None = None
    error_guidance: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and bool(self.answer.strip())


def format_rag_prompt(question: str, retrieved_chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with source metadata and the evaluation question."""
    context_blocks: list[str] = []
    for item in retrieved_chunks:
        chunk = item.chunk
        pages_label = (
            f"pages {', '.join(str(p) for p in chunk.page_numbers)}"
            if chunk.page_numbers
            else "full text"
        )
        header = (
            f"[Context {item.rank} | {chunk.source_name} | {pages_label} "
            f"| similarity={item.score:.4f}]"
        )
        context_blocks.append(f"{header}\n{chunk.text}")

    joined_contexts = "\n\n---\n\n".join(context_blocks)
    return (
        f"Retrieved Contexts:\n{joined_contexts}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer (grounded strictly in the contexts above):"
    )


class GeminiRAGGenerator:
    """Generates answers strictly conditioned on retrieved chunks via google-genai."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_LLM_MODEL,
        temperature: float = 0.0,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        if client is None and not self._api_key:
            raise MissingAPIKeyError()

        self.model = (model or DEFAULT_LLM_MODEL).strip()
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._sleep_fn = sleep_fn
        self._client = (
            client
            if client is not None
            else create_genai_client(self._api_key, timeout_seconds=timeout_seconds)
        )

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> str:
        """Generate a grounded answer for one question given retrieved chunks."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise GenerationError(
                "Cannot generate an answer for an empty question.",
                guidance="Provide a non-empty evaluation question.",
            )

        if not retrieved_chunks:
            raise RetrievalError(
                "No context chunks passed similarity retrieval for this question.",
                guidance=(
                    "Ensure documents are indexed, verify corpus coverage for the question, "
                    "or adjust `min_similarity` / chunking settings."
                ),
            )

        prompt = format_rag_prompt(cleaned_question, retrieved_chunks)

        def _invoke() -> Any:
            return self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=RAG_SYSTEM_INSTRUCTION,
                    temperature=self.temperature,
                ),
            )

        kwargs: dict[str, Any] = {
            "max_retries": self.max_retries,
            "secret": self._api_key,
        }
        if self._sleep_fn is not None:
            kwargs["sleep_fn"] = self._sleep_fn

        response = retry_with_backoff(_invoke, **kwargs)
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise GenerationError(
                f"Gemini model '{self.model}' returned an empty or blocked response.",
                guidance=(
                    "Check whether the prompt triggered safety filters or switch to "
                    "`gemini-3.5-flash-lite` and retry."
                ),
            )

        return text.strip()


def run_rag_pipeline(
    samples: Sequence[EvalSample],
    retriever: RAGRetriever,
    generator: GeminiRAGGenerator,
    *,
    top_k: int = 4,
    min_similarity: float | None = None,
    min_score_ratio: float | None = None,
    progress_callback: Callable[[int, int, EvalSample], None] | None = None,
) -> list[RAGSampleOutput]:
    """Execute retrieval + Gemini generation across all evaluation samples.

    Authentication errors fail fast; per-question transient/generation errors
    are captured explicitly so partial runs remain transparent.
    """
    if not samples:
        raise GenerationError(
            "No evaluation samples provided to the RAG pipeline.",
            guidance="Add at least one evaluation question and ground truth first.",
        )

    outputs: list[RAGSampleOutput] = []
    first_error: RAGEvalLabError | None = None
    total = len(samples)

    for idx, sample in enumerate(samples, start=1):
        if progress_callback is not None:
            progress_callback(idx, total, sample)

        retrieved: list[RetrievedChunk] = []
        try:
            retrieve_kwargs: dict[str, Any] = {"top_k": top_k}
            if min_similarity is not None:
                retrieve_kwargs["min_similarity"] = min_similarity
            if min_score_ratio is not None:
                retrieve_kwargs["min_score_ratio"] = min_score_ratio
            retrieved = retriever.retrieve(sample.question, **retrieve_kwargs)
            answer = generator.generate_answer(sample.question, retrieved)
            outputs.append(
                RAGSampleOutput(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    ground_truth=sample.ground_truth,
                    answer=answer,
                    contexts=tuple(item.chunk.text for item in retrieved),
                    retrieved_chunks=tuple(retrieved),
                )
            )
        except (MissingAPIKeyError, AuthenticationError):
            raise
        except RAGEvalLabError as exc:
            if first_error is None:
                first_error = exc
            outputs.append(
                RAGSampleOutput(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    ground_truth=sample.ground_truth,
                    answer="",
                    contexts=tuple(item.chunk.text for item in retrieved),
                    retrieved_chunks=tuple(retrieved),
                    error=sanitize_error_message(exc.message),
                    error_guidance=exc.guidance,
                )
            )
        except Exception as exc:
            msg = sanitize_error_message(exc)
            err = GenerationError(
                f"RAG pipeline failed for {sample.sample_id}: {msg}",
                guidance="Verify API connectivity and retry.",
            )
            if first_error is None:
                first_error = err
            outputs.append(
                RAGSampleOutput(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    ground_truth=sample.ground_truth,
                    answer="",
                    contexts=tuple(item.chunk.text for item in retrieved),
                    retrieved_chunks=tuple(retrieved),
                    error=err.message,
                    error_guidance=err.guidance,
                )
            )

    if not any(item.succeeded for item in outputs) and first_error is not None:
        raise first_error

    return outputs
