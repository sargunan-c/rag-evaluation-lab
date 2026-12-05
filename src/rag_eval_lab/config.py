"""Application configuration, defaults, and secure secret resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

from dotenv import load_dotenv

APP_TITLE = "RAG Evaluation Lab"
APP_TAGLINE = "Retrieval. Groundedness. Relevancy."
APP_DESCRIPTOR = "Live RAG Quality Assessment Platform"
APP_PAGE_TITLE = "RAG Evaluation Lab | RAG Quality Assessment"
APP_SUBTITLE = f"{APP_TAGLINE} — {APP_DESCRIPTOR}"

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt")
SUPPORTED_MIME_TYPES: tuple[str, ...] = ("application/pdf", "text/plain")

AVAILABLE_LLM_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
)
DEFAULT_LLM_MODEL: str = "gemini-3.5-flash-lite"

AVAILABLE_EMBEDDING_MODELS: tuple[str, ...] = (
    "gemini-embedding-001",
    "text-embedding-004",
)
DEFAULT_EMBEDDING_MODEL: str = "gemini-embedding-001"

MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 4000
DEFAULT_CHUNK_SIZE = 800

MIN_CHUNK_OVERLAP = 0
DEFAULT_CHUNK_OVERLAP = 150

MIN_TOP_K = 1
MAX_TOP_K = 15
DEFAULT_TOP_K = 4

DEFAULT_MIN_SIMILARITY = 0.15
DEFAULT_MIN_SCORE_RATIO = 0.50

DEFAULT_MAX_FILE_MB = 10
DEFAULT_MAX_TOTAL_UPLOAD_MB = 25
MAX_EVAL_QUESTIONS = 100

DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_CONCURRENT_JUDGE_REQUESTS = 2

WEAK_METRIC_THRESHOLD = 0.65
CRITICAL_METRIC_THRESHOLD = 0.40


@dataclass(frozen=True)
class EvaluationConfig:
    """Validated runtime configuration for a RAG evaluation run."""

    llm_model: str = DEFAULT_LLM_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k: int = DEFAULT_TOP_K
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    min_score_ratio: float = DEFAULT_MIN_SCORE_RATIO
    temperature: float = 0.0
    weak_threshold: float = WEAK_METRIC_THRESHOLD
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    max_concurrent_judge_requests: int = DEFAULT_MAX_CONCURRENT_JUDGE_REQUESTS


def load_environment() -> None:
    """Load environment variables from local .env without overwriting existing vars."""
    load_dotenv(override=False)


def _read_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _read_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def get_default_config() -> EvaluationConfig:
    """Build default configuration honoring optional environment overrides."""
    load_environment()
    llm_model = os.getenv("GEMINI_LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    embedding_model = (
        os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL
    )
    chunk_size = _read_int_env("DEFAULT_CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
    chunk_overlap = _read_int_env("DEFAULT_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP)
    top_k = _read_int_env("DEFAULT_TOP_K", DEFAULT_TOP_K)
    min_similarity = _read_float_env("DEFAULT_MIN_SIMILARITY", DEFAULT_MIN_SIMILARITY)
    min_score_ratio = _read_float_env("DEFAULT_MIN_SCORE_RATIO", DEFAULT_MIN_SCORE_RATIO)

    if chunk_size < MIN_CHUNK_SIZE or chunk_size > MAX_CHUNK_SIZE:
        chunk_size = DEFAULT_CHUNK_SIZE
    if chunk_overlap < MIN_CHUNK_OVERLAP or chunk_overlap >= chunk_size:
        chunk_overlap = min(DEFAULT_CHUNK_OVERLAP, max(0, chunk_size // 5))
    if top_k < MIN_TOP_K or top_k > MAX_TOP_K:
        top_k = DEFAULT_TOP_K
    if not (-1.0 <= min_similarity <= 1.0):
        min_similarity = DEFAULT_MIN_SIMILARITY
    if not (0.0 <= min_score_ratio <= 1.0):
        min_score_ratio = DEFAULT_MIN_SCORE_RATIO

    return EvaluationConfig(
        llm_model=llm_model,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        min_similarity=min_similarity,
        min_score_ratio=min_score_ratio,
    )


def resolve_api_key(
    session_api_key: str | None = None,
    secrets_mapping: Mapping[str, Any] | None = None,
) -> str:
    """Resolve Gemini API key from session input, Streamlit secrets, or environment.

    Priority:
        1. Explicit session key entered by the user
        2. Streamlit secrets (GEMINI_API_KEY, then GOOGLE_API_KEY)
        3. Process environment variables (GEMINI_API_KEY, then GOOGLE_API_KEY)
    """
    if session_api_key and session_api_key.strip():
        return session_api_key.strip()

    if secrets_mapping is not None:
        for secret_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            try:
                value = secrets_mapping.get(secret_name)
            except Exception:
                value = None
            if isinstance(value, str) and value.strip():
                return value.strip()

    load_environment()
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(env_name, "")
        if value.strip():
            return value.strip()

    return ""


def get_max_file_bytes() -> int:
    """Return the maximum permitted upload size per file in bytes."""
    load_environment()
    mb = _read_int_env("MAX_UPLOAD_MB", DEFAULT_MAX_FILE_MB)
    mb = max(1, min(mb, 50))
    return mb * 1024 * 1024
