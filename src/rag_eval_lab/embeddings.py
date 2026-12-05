"""Google GenAI embeddings client with batching, retries, and error classification."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from google import genai
from google.genai import types

from rag_eval_lab.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
)
from rag_eval_lab.exceptions import MissingAPIKeyError, RetrievalError, ValidationError
from rag_eval_lab.utils import retry_with_backoff


def create_genai_client(
    api_key: str,
    *,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> genai.Client:
    """Create a configured Google GenAI client using the provided API key."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        raise MissingAPIKeyError()

    timeout_ms = max(1000, int(timeout_seconds * 1000))
    return genai.Client(
        api_key=cleaned,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


class GeminiEmbeddingsClient:
    """Generates document and query embeddings via the official google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_EMBEDDING_MODEL,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        batch_size: int = 32,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        if client is None and not self._api_key:
            raise MissingAPIKeyError()

        self.model = (model or DEFAULT_EMBEDDING_MODEL).strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.batch_size = max(1, batch_size)
        self._sleep_fn = sleep_fn
        self._client = (
            client
            if client is not None
            else create_genai_client(self._api_key, timeout_seconds=timeout_seconds)
        )

    @property
    def client(self) -> Any:
        return self._client

    def _call_embed(self, contents: str | list[str], task_type: str) -> list[list[float]]:
        def _invoke() -> Any:
            return self._client.models.embed_content(
                model=self.model,
                contents=contents,
                config=types.EmbedContentConfig(task_type=task_type),
            )

        kwargs: dict[str, Any] = {
            "max_retries": self.max_retries,
            "secret": self._api_key,
        }
        if self._sleep_fn is not None:
            kwargs["sleep_fn"] = self._sleep_fn

        response = retry_with_backoff(_invoke, **kwargs)
        embeddings = getattr(response, "embeddings", None)
        if not embeddings:
            raise RetrievalError(
                f"Embedding model '{self.model}' returned an empty embedding response.",
                guidance="Verify that the selected embedding model is available for your API key.",
            )

        vectors: list[list[float]] = []
        for item in embeddings:
            values = getattr(item, "values", None)
            if not values:
                raise RetrievalError(
                    f"Embedding model '{self.model}' returned a vector with no values.",
                    guidance="Retry indexing or switch to `gemini-embedding-001`.",
                )
            vectors.append([float(v) for v in values])
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed document chunk texts in bounded batches into a 2D float32 array."""
        cleaned_texts = [t.strip() for t in texts if t and t.strip()]
        if not cleaned_texts:
            raise ValidationError(
                "Cannot generate embeddings for empty text chunks.",
                guidance="Ensure documents produced non-empty chunks before indexing.",
            )

        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned_texts), self.batch_size):
            batch = cleaned_texts[start : start + self.batch_size]
            batch_vectors = self._call_embed(batch, task_type="RETRIEVAL_DOCUMENT")
            if len(batch_vectors) != len(batch):
                raise RetrievalError(
                    f"Embedding count mismatch: sent {len(batch)} texts, received {len(batch_vectors)} vectors.",
                    guidance="Retry indexing or reduce chunk batch size.",
                )
            all_vectors.extend(batch_vectors)

        return np.asarray(all_vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single evaluation query into a 1D float32 vector."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValidationError(
                "Cannot embed an empty query.",
                guidance="Provide a non-empty question string.",
            )

        vectors = self._call_embed([cleaned], task_type="RETRIEVAL_QUERY")
        return np.asarray(vectors[0], dtype=np.float32)
