"""Shared helpers for error sanitization, classification, retries, and CSV export."""

from __future__ import annotations

import logging
import math
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterator, TypeVar

import pandas as pd

from rag_eval_lab.exceptions import (
    APIExecutionError,
    APITimeoutError,
    AuthenticationError,
    RAGEvalLabError,
    RateLimitError,
    TransientServiceError,
)

T = TypeVar("T")

_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-_\.=]{16,}"),
    re.compile(r"(?i)((?:api_key|x-goog-api-key|key)\s*[=:]\s*)['\"]?[^'\"\s&]+['\"]?"),
)

_RETRY_AFTER_TEXT_RE = re.compile(
    r"(?i)retry[-_ ]after\s*[:=]\s*['\"]?([0-9]+(?:\.[0-9]+)?)s?['\"]?"
)
_HTTP_429_RE = re.compile(r"\b429\b")
_HTTP_TIMEOUT_RE = re.compile(r"\b(?:408|504)\b")
_HTTP_TRANSIENT_5XX_RE = re.compile(r"\b(?:500|503)\b")
_HTTP_STATUS_TEXT_RE = re.compile(r"\b(401|403|408|429|500|503|504)\b")

logger = logging.getLogger(__name__)


def sanitize_error_message(error: Exception | str, secret: str | None = None) -> str:
    """Remove API keys or credential tokens from error strings before display or logging."""
    text = str(error) if error is not None else ""
    if not text:
        return "Unknown error occurred."

    if secret and secret.strip():
        text = text.replace(secret.strip(), "[REDACTED]")

    text = _KEY_PATTERNS[0].sub("[REDACTED_API_KEY]", text)
    text = _KEY_PATTERNS[1].sub(r"\1[REDACTED]", text)
    text = _KEY_PATTERNS[2].sub(r"\1[REDACTED]", text)
    return text.strip()


def _iter_exception_chain(
    exc: BaseException,
    *,
    include_context: bool = True,
) -> Iterator[BaseException]:
    """Yield an exception along with wrapped causes, tenacity attempts, and optional contexts."""
    stack: list[BaseException] = [exc]
    seen: set[int] = set()

    while stack:
        current = stack.pop(0)
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        yield current

        last_attempt = getattr(current, "last_attempt", None)
        if last_attempt is not None and hasattr(last_attempt, "exception"):
            try:
                inner = last_attempt.exception()
            except Exception:
                inner = None
            if isinstance(inner, BaseException):
                stack.append(inner)

        cause = getattr(current, "__cause__", None)
        if isinstance(cause, BaseException):
            stack.append(cause)

        if include_context and cause is None and not getattr(current, "__suppress_context__", False):
            context = getattr(current, "__context__", None)
            if isinstance(context, BaseException):
                stack.append(context)

        for seq_attr in ("exceptions", "errors"):
            nested_seq = getattr(current, seq_attr, None)
            if isinstance(nested_seq, (list, tuple)):
                for item in nested_seq:
                    if isinstance(item, BaseException):
                        stack.append(item)


def _parse_retry_after_value(
    raw: Any,
    *,
    now_fn: Callable[[], datetime] | None = None,
) -> float | None:
    """Parse numeric seconds, 'Ns' durations, or HTTP-date Retry-After header values."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return max(0.0, val) if math.isfinite(val) else None

    text = str(raw).strip()
    if not text:
        return None

    candidate = text[:-1].strip() if text.lower().endswith("s") else text
    try:
        val = float(candidate)
        if math.isfinite(val):
            return max(0.0, val)
    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = now_fn() if now_fn is not None else datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return max(0.0, (dt - now).total_seconds())


def _lookup_header_case_insensitive(headers: Any, target: str) -> Any:
    if headers is None:
        return None
    if hasattr(headers, "get"):
        val = headers.get(target)
        if val is not None:
            return val
    if hasattr(headers, "items"):
        lower_target = target.lower()
        for key, value in headers.items():
            if str(key).lower() == lower_target:
                return value
    return None


def _extract_retry_delay_from_details(details: Any) -> Any:
    if not isinstance(details, dict):
        return None
    if "retryDelay" in details:
        return details["retryDelay"]
    error_obj = details.get("error")
    if isinstance(error_obj, dict):
        if "retryDelay" in error_obj:
            return error_obj["retryDelay"]
        for item in error_obj.get("details", []) or []:
            if isinstance(item, dict) and "retryDelay" in item:
                return item["retryDelay"]
    for item in details.get("details", []) or []:
        if isinstance(item, dict) and "retryDelay" in item:
            return item["retryDelay"]
    return None


def extract_retry_after_seconds(
    exc: BaseException,
    *,
    now_fn: Callable[[], datetime] | None = None,
) -> float | None:
    """Extract Retry-After delay in seconds from exception attributes, headers, or details."""
    for err in _iter_exception_chain(exc):
        direct = _parse_retry_after_value(getattr(err, "retry_after", None), now_fn=now_fn)
        if direct is not None:
            return direct

        for header_owner in (err, getattr(err, "response", None)):
            headers = getattr(header_owner, "headers", None)
            header_val = _lookup_header_case_insensitive(headers, "retry-after")
            parsed = _parse_retry_after_value(header_val, now_fn=now_fn)
            if parsed is not None:
                return parsed

        detail_val = _extract_retry_delay_from_details(getattr(err, "details", None))
        parsed_detail = _parse_retry_after_value(detail_val, now_fn=now_fn)
        if parsed_detail is not None:
            return parsed_detail

        msg = str(err)
        match = _RETRY_AFTER_TEXT_RE.search(msg)
        if match:
            parsed_msg = _parse_retry_after_value(match.group(1), now_fn=now_fn)
            if parsed_msg is not None:
                return parsed_msg

    return None


def _extract_status_code(exc: BaseException) -> int | None:
    for err in _iter_exception_chain(exc):
        for candidate in (
            getattr(err, "status_code", None),
            getattr(err, "code", None),
            getattr(getattr(err, "response", None), "status_code", None),
        ):
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                return candidate
    for err in _iter_exception_chain(exc):
        match = _HTTP_STATUS_TEXT_RE.search(str(err))
        if match:
            return int(match.group(1))
    return None


def classify_api_error(
    exc: Exception,
    secret: str | None = None,
    *,
    now_fn: Callable[[], datetime] | None = None,
) -> RAGEvalLabError:
    """Map raw SDK/network exceptions into structured domain errors with guidance."""
    if isinstance(exc, RAGEvalLabError):
        return exc

    causal_messages = [
        sanitize_error_message(item, secret=secret)
        for item in _iter_exception_chain(exc, include_context=False)
        if str(item).strip()
    ]
    chain_messages = [
        sanitize_error_message(item, secret=secret)
        for item in _iter_exception_chain(exc, include_context=True)
        if str(item).strip()
    ]
    raw_message = (
        causal_messages[-1]
        if causal_messages
        else sanitize_error_message(exc, secret=secret)
    )
    combined_lower = " | ".join(chain_messages).lower()
    status_code = _extract_status_code(exc)
    retry_after = extract_retry_after_seconds(exc, now_fn=now_fn)

    if (
        status_code == 429
        or _HTTP_429_RE.search(combined_lower) is not None
        or "resource_exhausted" in combined_lower
        or "rate limit" in combined_lower
        or "quota" in combined_lower
    ):
        return RateLimitError(
            message=f"API quota or rate limit exceeded (HTTP 429): {raw_message}",
            guidance=(
                "Wait 30-60 seconds before retrying, reduce the number of evaluation "
                "questions per run, or switch to `gemini-3.5-flash-lite`."
            ),
            retry_after=retry_after,
            status_code=status_code or 429,
        )

    if (
        status_code in (401, 403)
        or "api_key_invalid" in combined_lower
        or "api key not valid" in combined_lower
        or "invalid api key" in combined_lower
        or "permission_denied" in combined_lower
        or "unauthorized" in combined_lower
    ):
        return AuthenticationError(
            message=f"Gemini API authentication failed: {raw_message}",
            guidance=(
                "Check that your GEMINI_API_KEY is valid, active, and has access "
                "to the selected Gemini models."
            ),
        )

    if (
        any(isinstance(item, TimeoutError) for item in _iter_exception_chain(exc))
        or status_code in (408, 504)
        or _HTTP_TIMEOUT_RE.search(combined_lower) is not None
        or "deadline_exceeded" in combined_lower
        or "timeout" in combined_lower
        or "timed out" in combined_lower
        or "connect" in combined_lower
        or "network" in combined_lower
        or "connection reset" in combined_lower
    ):
        timeout_status = f" (HTTP {status_code})" if status_code in (408, 504) else ""
        return APITimeoutError(
            message=f"Network timeout or connection issue{timeout_status}: {raw_message}",
            guidance=(
                "Verify network connectivity and retry. If large contexts cause timeouts, "
                "lower `top_k` or `chunk_size`."
            ),
            retry_after=retry_after,
            status_code=status_code,
        )

    if (
        status_code in (500, 503)
        or _HTTP_TRANSIENT_5XX_RE.search(combined_lower) is not None
        or "service unavailable" in combined_lower
        or "internal server error" in combined_lower
        or "unavailable" in combined_lower
        or "overloaded" in combined_lower
    ):
        return TransientServiceError(
            message=f"Gemini API transient server error (HTTP {status_code or '500/503'}): {raw_message}",
            guidance=(
                "Retry after a short backoff. If HTTP 503 persists, reduce concurrent "
                "requests or split the evaluation dataset."
            ),
            retry_after=retry_after,
            status_code=status_code,
        )

    return APIExecutionError(
        message=f"Gemini API request failed: {raw_message}",
        guidance=(
            "Inspect the model selection and input size, then retry. If the issue "
            "persists, try `gemini-3.5-flash-lite`."
        ),
        status_code=status_code,
    )


def is_retryable_api_error(err: RAGEvalLabError) -> bool:
    """Return True for transient 429, 500, 503, 504, and timeout/network errors."""
    return isinstance(err, (RateLimitError, APITimeoutError, TransientServiceError))


def compute_retry_delay(
    attempt: int,
    *,
    base_delay: float = 1.5,
    max_delay: float = 16.0,
    retry_after: float | None = None,
    max_retry_after: float = 60.0,
    rand_fn: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute bounded exponential backoff with jitter, honoring Retry-After when present."""
    exp_delay = min(max_delay, max(0.0, base_delay) * (2 ** max(0, attempt)))
    jitter = rand_fn(0.0, 0.25 * exp_delay)
    backoff_delay = min(max_delay, exp_delay + jitter)

    if retry_after is not None and math.isfinite(retry_after) and retry_after > 0:
        bounded_retry_after = min(max_retry_after, retry_after)
        return max(backoff_delay, bounded_retry_after)

    return backoff_delay


def build_retry_exhausted_error(
    classified: RAGEvalLabError,
    *,
    attempts_performed: int,
    max_retries: int,
    secret: str | None = None,
) -> RAGEvalLabError:
    """Construct a final error preserving type, HTTP status, message, and exhaustion count."""
    attempts = max(1, attempts_performed)
    configured_retries = max(0, max_retries)
    attempt_word = "attempt" if attempts == 1 else "attempts"
    base_message = sanitize_error_message(classified.message, secret=secret)

    if getattr(classified, "retries_exhausted", False):
        exhausted_message = base_message
    else:
        exhausted_message = (
            f"Retries exhausted after {attempts} {attempt_word} "
            f"(max_retries={configured_retries}): {base_message}"
        )

    status_code = getattr(classified, "status_code", None) or _extract_status_code(classified)
    err_cls = type(classified)
    try:
        return err_cls(
            message=exhausted_message,
            guidance=classified.guidance,
            retry_after=classified.retry_after,
            status_code=status_code,
            attempts_performed=attempts,
            retries_exhausted=True,
        )
    except TypeError:
        return APIExecutionError(
            message=exhausted_message,
            guidance=classified.guidance,
            retry_after=classified.retry_after,
            status_code=status_code,
            attempts_performed=attempts,
            retries_exhausted=True,
        )


def retry_with_backoff(
    operation: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 1.5,
    max_delay: float = 16.0,
    secret: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rand_fn: Callable[[float, float], float] = random.uniform,
) -> T:
    """Execute an API operation with bounded exponential backoff + jitter on transient errors."""
    attempts = max(1, max_retries + 1)

    for attempt in range(attempts):
        attempt_number = attempt + 1
        try:
            result = operation()
            if attempt > 0:
                logger.info("Operation recovered on attempt %d/%d.", attempt_number, attempts)
            return result
        except Exception as exc:
            classified = classify_api_error(exc, secret=secret)
            if not is_retryable_api_error(classified):
                raise classified from exc

            if attempt >= attempts - 1:
                exhausted = build_retry_exhausted_error(
                    classified,
                    attempts_performed=attempt_number,
                    max_retries=max_retries,
                    secret=secret,
                )
                logger.error(
                    "Operation retries exhausted after %d/%d attempts: %s",
                    attempt_number,
                    attempts,
                    exhausted.message,
                )
                raise exhausted from exc

            delay = compute_retry_delay(
                attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                retry_after=classified.retry_after,
                rand_fn=rand_fn,
            )
            logger.warning(
                "Operation attempt %d/%d failed with retryable %s; sleeping %.2fs before retry: %s",
                attempt_number,
                attempts,
                type(classified).__name__,
                delay,
                sanitize_error_message(classified.message, secret=secret),
            )
            sleep_fn(delay)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize an evaluation DataFrame into UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


def mask_api_key(api_key: str) -> str:
    """Return a non-sensitive visual fingerprint of an API key for UI confirmation."""
    cleaned = (api_key or "").strip()
    if len(cleaned) <= 8:
        return "configured" if cleaned else "not configured"
    return f"{cleaned[:4]}...{cleaned[-4:]}"
