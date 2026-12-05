"""Domain-specific exceptions with user-facing messages and retry guidance."""

from __future__ import annotations


class RAGEvalLabError(Exception):
    """Base exception for all RAG Evaluation Lab errors."""

    def __init__(
        self,
        message: str,
        guidance: str = "",
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
        attempts_performed: int | None = None,
        retries_exhausted: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.guidance = guidance
        self.retry_after = retry_after
        self.status_code = status_code
        self.attempts_performed = attempts_performed
        self.retries_exhausted = retries_exhausted


class MissingAPIKeyError(RAGEvalLabError):
    """Raised when the Gemini API key is missing or blank."""

    def __init__(
        self,
        message: str = "Gemini API key is missing.",
        guidance: str = (
            "Provide a valid GEMINI_API_KEY via Streamlit Secrets, environment "
            "variables (.env), or the sidebar configuration input."
        ),
    ) -> None:
        super().__init__(message, guidance)


class ValidationError(RAGEvalLabError):
    """Raised when user inputs or configuration parameters are invalid."""


class DocumentValidationError(ValidationError):
    """Base exception for uploaded document validation errors."""


class UnsupportedFileTypeError(DocumentValidationError):
    """Raised when an uploaded file has an unsupported extension or MIME type."""


class FileSizeLimitError(DocumentValidationError):
    """Raised when an uploaded file exceeds configured size limits."""


class EmptyDocumentError(DocumentValidationError):
    """Raised when a document contains no extractable text."""


class DocumentExtractionError(RAGEvalLabError):
    """Raised when parsing a PDF or TXT file fails."""


class DatasetValidationError(ValidationError):
    """Raised when evaluation questions or ground-truth answers are invalid."""


class APIExecutionError(RAGEvalLabError):
    """Base exception for external Gemini/Ragas API failures."""


class RateLimitError(APIExecutionError):
    """Raised when Gemini API returns quota or HTTP 429 rate-limit errors."""

    def __init__(
        self,
        message: str = "Gemini API rate limit or quota exceeded (HTTP 429).",
        guidance: str = (
            "Wait 30-60 seconds before retrying, reduce the evaluation dataset batch "
            "size, or switch to a model/tier with higher RPM/TPM quota."
        ),
        *,
        retry_after: float | None = None,
        status_code: int | None = 429,
        attempts_performed: int | None = None,
        retries_exhausted: bool = False,
    ) -> None:
        super().__init__(
            message,
            guidance,
            retry_after=retry_after,
            status_code=status_code,
            attempts_performed=attempts_performed,
            retries_exhausted=retries_exhausted,
        )


class APITimeoutError(APIExecutionError):
    """Raised when an API call times out or encounters transient network failures."""

    def __init__(
        self,
        message: str = "API request timed out or failed due to a network error.",
        guidance: str = (
            "Check your network connection and retry. If evaluating many questions, "
            "split the dataset into smaller batches."
        ),
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
        attempts_performed: int | None = None,
        retries_exhausted: bool = False,
    ) -> None:
        super().__init__(
            message,
            guidance,
            retry_after=retry_after,
            status_code=status_code,
            attempts_performed=attempts_performed,
            retries_exhausted=retries_exhausted,
        )


class TransientServiceError(APIExecutionError):
    """Raised when Gemini API returns a transient server error (HTTP 500 or 503)."""

    def __init__(
        self,
        message: str = "Gemini API experienced a transient server error (HTTP 500/503).",
        guidance: str = (
            "Wait briefly and retry. If HTTP 503 persists, reduce concurrency or split "
            "the evaluation into smaller batches."
        ),
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
        attempts_performed: int | None = None,
        retries_exhausted: bool = False,
    ) -> None:
        super().__init__(
            message,
            guidance,
            retry_after=retry_after,
            status_code=status_code,
            attempts_performed=attempts_performed,
            retries_exhausted=retries_exhausted,
        )


class AuthenticationError(APIExecutionError):
    """Raised when Gemini rejects the provided API key (HTTP 401/403)."""

    def __init__(
        self,
        message: str = "Gemini API authentication failed.",
        guidance: str = (
            "Verify that your GEMINI_API_KEY is active, correctly formatted, and "
            "has Generative Language API access enabled."
        ),
    ) -> None:
        super().__init__(message, guidance)


class RetrievalError(RAGEvalLabError):
    """Raised when embedding indexing or similarity retrieval fails."""


class GenerationError(APIExecutionError):
    """Raised when RAG answer generation fails."""


class EvaluationError(APIExecutionError):
    """Raised when Ragas metric evaluation cannot complete."""
