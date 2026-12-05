"""Tests for configuration, secret resolution, error sanitization, and retry helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from types import SimpleNamespace

import pytest

from rag_eval_lab.config import (
    AVAILABLE_LLM_MODELS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_MIN_SCORE_RATIO,
    DEFAULT_MIN_SIMILARITY,
    get_default_config,
    resolve_api_key,
)
from rag_eval_lab.exceptions import (
    APIExecutionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
    TransientServiceError,
)
from rag_eval_lab.utils import (
    classify_api_error,
    compute_retry_delay,
    extract_retry_after_seconds,
    is_retryable_api_error,
    mask_api_key,
    retry_with_backoff,
    sanitize_error_message,
)


def test_resolve_api_key_priority_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-key-123")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # Session key takes highest precedence
    assert resolve_api_key("  session-key-999  ", {"GEMINI_API_KEY": "secret-key"}) == "session-key-999"
    # Secrets take precedence over env
    assert resolve_api_key("", {"GEMINI_API_KEY": "secret-key"}) == "secret-key"
    # Env fallback works when secrets absent
    assert resolve_api_key("", {}) == "env-key-123"


def test_sanitize_error_message_redacts_secrets() -> None:
    secret = "AIzaSyD1234567890ABCDEFGHIJKLMNOPQRSTU"
    msg = (
        f"Request failed with api_key={secret} and header Bearer supersecretbearertoken12345"
    )
    cleaned = sanitize_error_message(msg, secret=secret)

    assert secret not in cleaned
    assert "AIza" not in cleaned
    assert "supersecretbearertoken12345" not in cleaned
    assert "[REDACTED]" in cleaned


def test_classify_api_error_maps_quota_auth_and_timeout() -> None:
    err_429 = classify_api_error(RuntimeError("HTTP 429 RESOURCE_EXHAUSTED"))
    assert isinstance(err_429, RateLimitError)
    assert err_429.guidance

    err_401 = classify_api_error(RuntimeError("403 PERMISSION_DENIED: API key not valid"))
    assert isinstance(err_401, AuthenticationError)

    err_timeout = classify_api_error(TimeoutError("Read operation timed out"))
    assert isinstance(err_timeout, APITimeoutError)

    err_other = classify_api_error(RuntimeError("Unexpected model schema failure"))
    assert isinstance(err_other, APIExecutionError)


def test_retry_with_backoff_retries_transient_errors() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    def flaky():
        calls["count"] += 1
        if calls["count"] < 3:
            raise TimeoutError("timed out")
        return "ok"

    result = retry_with_backoff(flaky, max_retries=3, sleep_fn=sleeps.append)
    assert result == "ok"
    assert calls["count"] == 3
    assert len(sleeps) == 2


def test_mask_api_key_never_exposes_full_secret() -> None:
    masked = mask_api_key("AIzaSyD1234567890XYZ")
    assert masked == "AIza...0XYZ"
    assert mask_api_key("") == "not configured"


def test_default_gemini_models_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_LLM_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)

    assert DEFAULT_LLM_MODEL == "gemini-3.5-flash-lite"
    assert AVAILABLE_LLM_MODELS[0] == "gemini-3.5-flash-lite"
    assert "gemini-2.5-flash" not in AVAILABLE_LLM_MODELS
    assert "gemini-2.5-flash-lite" not in AVAILABLE_LLM_MODELS
    assert DEFAULT_EMBEDDING_MODEL == "gemini-embedding-001"
    assert DEFAULT_MIN_SIMILARITY == pytest.approx(0.15)
    assert DEFAULT_MIN_SCORE_RATIO == pytest.approx(0.50)

    cfg = get_default_config()
    assert cfg.llm_model == "gemini-3.5-flash-lite"
    assert cfg.embedding_model == "gemini-embedding-001"
    assert cfg.min_similarity == pytest.approx(0.15)
    assert cfg.min_score_ratio == pytest.approx(0.50)


def test_classify_transient_500_503_504_and_wrapped_retry_after() -> None:
    class _WrappedError(Exception):
        pass

    inner_429 = RuntimeError("429 RESOURCE_EXHAUSTED")
    inner_429.response = SimpleNamespace(status_code=429, headers={"Retry-After": "4.5"})
    outer = _WrappedError("Retry wrapper failed")
    outer.__cause__ = inner_429

    classified_429 = classify_api_error(outer)
    assert isinstance(classified_429, RateLimitError)
    assert is_retryable_api_error(classified_429)
    assert classified_429.retry_after == pytest.approx(4.5)

    err_500 = RuntimeError("500 INTERNAL server error")
    classified_500 = classify_api_error(err_500)
    assert isinstance(classified_500, TransientServiceError)
    assert is_retryable_api_error(classified_500)

    err_503 = RuntimeError("503 UNAVAILABLE: service overloaded")
    err_503.headers = {"retry-after": "7"}
    classified_503 = classify_api_error(err_503)
    assert isinstance(classified_503, TransientServiceError)
    assert classified_503.retry_after == pytest.approx(7.0)

    err_504 = RuntimeError("504 DEADLINE_EXCEEDED")
    classified_504 = classify_api_error(err_504)
    assert isinstance(classified_504, APITimeoutError)
    assert is_retryable_api_error(classified_504)

    # Numeric text like "chunk size 500" without error context shouldn't trigger 500 unless boundary matches;
    # HTTP-date Retry-After should compute positive seconds from fixed clock.
    date_err = RuntimeError("429 rate limited")
    date_err.response = SimpleNamespace(
        status_code=429,
        headers={"Retry-After": "Fri, 04 Dec 2026 15:00:10 GMT"},
    )
    fixed_now = lambda: datetime(2026, 12, 4, 15, 0, 0, tzinfo=timezone.utc)
    assert extract_retry_after_seconds(date_err, now_fn=fixed_now) == pytest.approx(10.0)

    details_err = RuntimeError("429 quota")
    details_err.details = {"error": {"details": [{"retryDelay": "9s"}]}}
    assert extract_retry_after_seconds(details_err) == pytest.approx(9.0)


def test_compute_retry_delay_is_bounded_jittered_and_honors_retry_after() -> None:
    d0 = compute_retry_delay(0, base_delay=1.5, max_delay=16.0, rand_fn=lambda a, b: b)
    assert 1.5 <= d0 <= 2.0

    # Large attempt must remain bounded at max_delay even with maximum jitter
    d_capped = compute_retry_delay(10, base_delay=1.5, max_delay=16.0, rand_fn=lambda a, b: b)
    assert d_capped == pytest.approx(16.0)

    # Retry-After larger than backoff overrides delay, still bounded by max_retry_after
    d_header = compute_retry_delay(
        0, base_delay=1.5, max_delay=16.0, retry_after=12.0, rand_fn=lambda a, b: 0.0
    )
    assert d_header == pytest.approx(12.0)

    d_header_capped = compute_retry_delay(
        0,
        base_delay=1.5,
        max_delay=16.0,
        retry_after=999.0,
        max_retry_after=60.0,
        rand_fn=lambda a, b: 0.0,
    )
    assert d_header_capped == pytest.approx(60.0)


def test_retry_with_backoff_respects_retry_after_on_503() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    def flaky_503():
        calls["count"] += 1
        if calls["count"] == 1:
            err = RuntimeError("503 UNAVAILABLE")
            err.response = SimpleNamespace(status_code=503, headers={"Retry-After": "8"})
            raise err
        return "recovered"

    result = retry_with_backoff(
        flaky_503,
        max_retries=2,
        sleep_fn=sleeps.append,
        rand_fn=lambda a, b: 0.0,
    )
    assert result == "recovered"
    assert sleeps == [pytest.approx(8.0)]


def test_retry_with_backoff_exhaustion_preserves_status_attempts_and_redacts_secret(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "AIzaSySecretForBackoffTest1234567890"
    calls = {"count": 0}

    def always_503():
        calls["count"] += 1
        err = RuntimeError(f"503 UNAVAILABLE overloaded api_key={secret}")
        err.status_code = 503  # type: ignore[attr-defined]
        raise err

    with caplog.at_level(logging.WARNING, logger="rag_eval_lab.utils"):
        with pytest.raises(TransientServiceError) as exc_info:
            retry_with_backoff(
                always_503,
                max_retries=3,
                secret=secret,
                sleep_fn=lambda _: None,
                rand_fn=lambda a, _b: a,
            )

    err = exc_info.value
    assert calls["count"] == 4
    assert err.status_code == 503
    assert err.attempts_performed == 4
    assert err.retries_exhausted is True
    assert "retries exhausted" in err.message.lower()
    assert "4 attempts" in err.message
    assert "HTTP 503" in err.message
    assert secret not in err.message
    assert all(secret not in rec.getMessage() for rec in caplog.records)
