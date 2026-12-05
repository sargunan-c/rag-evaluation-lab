"""Ragas evaluation runner for Context Precision, Faithfulness, and Answer Relevancy."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from ragas.embeddings import GoogleEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, Faithfulness

from rag_eval_lab.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_MAX_CONCURRENT_JUDGE_REQUESTS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    EvaluationConfig,
    WEAK_METRIC_THRESHOLD,
)
from rag_eval_lab.embeddings import create_genai_client
from rag_eval_lab.exceptions import (
    APIExecutionError,
    APITimeoutError,
    AuthenticationError,
    EvaluationError,
    MissingAPIKeyError,
    RAGEvalLabError,
    RateLimitError,
    TransientServiceError,
)
from rag_eval_lab.rag_pipeline import RAGSampleOutput
from rag_eval_lab.utils import (
    build_retry_exhausted_error,
    classify_api_error,
    compute_retry_delay,
    is_retryable_api_error,
    retry_with_backoff,
    sanitize_error_message,
)

logger = logging.getLogger(__name__)

METRIC_KEYS: tuple[str, ...] = (
    "context_precision",
    "faithfulness",
    "answer_relevancy",
)

METRIC_LABELS: dict[str, str] = {
    "context_precision": "Context Precision",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
}


@dataclass(frozen=True)
class QuestionEvaluationResult:
    """Detailed evaluation outcome for a single question, preserving failures explicitly."""

    sample_id: str
    question: str
    ground_truth: str
    answer: str
    contexts: tuple[str, ...]
    context_precision: float | None
    faithfulness: float | None
    answer_relevancy: float | None
    weak_metrics: tuple[str, ...] = field(default_factory=tuple)
    failed_metrics: tuple[str, ...] = field(default_factory=tuple)
    metric_errors: Mapping[str, str] = field(default_factory=dict)
    rag_error: str | None = None
    status: str = "Pass"
    diagnostic_note: str = ""

    @property
    def mean_score(self) -> float | None:
        scores = [
            val
            for val in (self.context_precision, self.faithfulness, self.answer_relevancy)
            if val is not None and math.isfinite(val)
        ]
        if not scores:
            return None
        return float(sum(scores) / len(scores))


@dataclass(frozen=True)
class EvaluationRunResult:
    """Aggregate and per-question results for a completed RAG evaluation run."""

    run_timestamp_utc: str
    config: EvaluationConfig
    aggregate_scores: Mapping[str, float | None]
    question_results: tuple[QuestionEvaluationResult, ...]
    weak_threshold: float
    total_questions: int
    passed_questions: int
    weak_questions: int
    partial_questions: int
    failed_questions: int
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dataframe(self) -> pd.DataFrame:
        """Format per-question results as a clean Pandas DataFrame (NaN for missing scores)."""
        rows: list[dict[str, Any]] = []
        for item in self.question_results:
            joined_contexts = "\n\n---\n\n".join(
                f"[{i}] {ctx}" for i, ctx in enumerate(item.contexts, start=1)
            )
            error_parts: list[str] = []
            if item.rag_error:
                error_parts.append(f"RAG: {item.rag_error}")
            for m_key, err_msg in item.metric_errors.items():
                error_parts.append(f"{METRIC_LABELS.get(m_key, m_key)}: {err_msg}")

            rows.append(
                {
                    "sample_id": item.sample_id,
                    "question": item.question,
                    "ground_truth": item.ground_truth,
                    "generated_answer": item.answer,
                    "retrieved_contexts": joined_contexts,
                    "context_precision": (
                        round(item.context_precision, 4)
                        if item.context_precision is not None
                        else np.nan
                    ),
                    "faithfulness": (
                        round(item.faithfulness, 4)
                        if item.faithfulness is not None
                        else np.nan
                    ),
                    "answer_relevancy": (
                        round(item.answer_relevancy, 4)
                        if item.answer_relevancy is not None
                        else np.nan
                    ),
                    "mean_score": (
                        round(item.mean_score, 4)
                        if item.mean_score is not None
                        else np.nan
                    ),
                    "status": item.status,
                    "weak_metrics": ", ".join(
                        METRIC_LABELS.get(m, m) for m in item.weak_metrics
                    ),
                    "failed_metrics": ", ".join(
                        METRIC_LABELS.get(m, m) for m in item.failed_metrics
                    ),
                    "diagnostic_note": item.diagnostic_note,
                    "errors": " | ".join(error_parts),
                }
            )
        return pd.DataFrame(rows)


def _normalize_metric_score(raw_result: Any) -> float | None:
    """Extract a finite float score in [0, 1] from MetricResult or numeric value."""
    value = getattr(raw_result, "value", raw_result)
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return max(0.0, min(1.0, numeric))


def _is_api_availability_failure(
    err: BaseException | None,
    err_msg: str = "",
) -> bool:
    """Return True when a failure reflects Gemini API availability/quota/network rather than RAG quality."""
    if isinstance(err, (TransientServiceError, RateLimitError, APITimeoutError, APIExecutionError)):
        if getattr(err, "retries_exhausted", False) or isinstance(
            err, (TransientServiceError, RateLimitError, APITimeoutError)
        ):
            return True
    lowered = (err_msg or "").lower()
    return any(
        marker in lowered
        for marker in (
            "retries exhausted",
            "transient server error",
            "http 503",
            "http 500",
            "http 429",
            "http 504",
            "rate limit",
            "quota",
            "network timeout",
            "unavailable",
        )
    )


def _build_diagnostic_note(
    *,
    rag_error: str | None,
    weak_metrics: Sequence[str],
    failed_metrics: Sequence[str],
    metric_errors: Mapping[str, str] | None = None,
    failed_exceptions: Mapping[str, BaseException] | None = None,
) -> str:
    """Create a concise actionable engineering note separating RAG quality from API failures."""
    if rag_error:
        if _is_api_availability_failure(None, rag_error):
            return (
                "RAG generation could not complete due to an API availability error "
                f"before Ragas scoring (not a RAG quality failure): {rag_error}"
            )
        return f"RAG generation/retrieval failed before Ragas scoring: {rag_error}"

    notes: list[str] = []
    if "context_precision" in weak_metrics:
        notes.append(
            "Low Context Precision: retrieval ranked noisy chunks high or missed relevant facts (adjust chunk_size, overlap, or top_k)."
        )
    if "faithfulness" in weak_metrics:
        notes.append(
            "Low Faithfulness: generated answer contains claims unsupported by retrieved contexts."
        )
    if "answer_relevancy" in weak_metrics:
        notes.append(
            "Low Answer Relevancy: generated answer drifted from or only partially addressed the question."
        )

    other_failed_labels: list[str] = []
    for metric_key in failed_metrics:
        label = METRIC_LABELS.get(metric_key, metric_key)
        err_obj = failed_exceptions.get(metric_key) if failed_exceptions else None
        err_msg = (metric_errors or {}).get(metric_key, "")
        if _is_api_availability_failure(err_obj, err_msg):
            exhausted = bool(getattr(err_obj, "retries_exhausted", False)) or (
                "retries exhausted" in err_msg.lower()
            )
            exhaustion_clause = " after transient API retries were exhausted" if exhausted else ""
            suffix = f": {err_msg}" if err_msg else "."
            notes.append(
                f"{label} could not be scored due to a Gemini API availability error"
                f"{exhaustion_clause} (not a RAG quality failure){suffix}"
            )
        elif err_msg:
            notes.append(f"{label} evaluation failed or returned NaN: {err_msg}")
        else:
            other_failed_labels.append(label)

    if other_failed_labels:
        notes.append(f"Evaluation failed or returned NaN for: {', '.join(other_failed_labels)}.")

    return " ".join(notes) if notes else "All evaluated metrics meet the quality threshold."


def _classify_status(
    *,
    rag_error: str | None,
    weak_metrics: Sequence[str],
    failed_metrics: Sequence[str],
) -> str:
    if rag_error or len(failed_metrics) == len(METRIC_KEYS):
        return "Failed"
    if failed_metrics:
        return "Partial"
    if weak_metrics:
        return "Weak"
    return "Pass"


def _run_async(coro: Any) -> Any:
    """Execute a coroutine synchronously whether or not an event loop is already running."""
    has_running_loop = False
    try:
        asyncio.get_running_loop()
        has_running_loop = True
    except RuntimeError:
        has_running_loop = False

    if not has_running_loop:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _sleep_for_retry(delay: float, sleep_fn: Callable[[float], None]) -> None:
    if sleep_fn is time.sleep:
        await asyncio.sleep(delay)
    else:
        sleep_fn(delay)


async def _score_with_timeout_and_retry(
    call_factory: Callable[[], Any],
    *,
    timeout_seconds: float,
    max_retries: int,
    secret: str,
    semaphore: asyncio.Semaphore | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rand_fn: Callable[[float, float], float] = random.uniform,
    sample_id: str | None = None,
    metric_name: str | None = None,
) -> float:
    """Score a single Ragas metric call with bounded concurrency, backoff, and Retry-After."""
    attempts = max(1, max_retries + 1)
    metric_label = METRIC_LABELS.get(metric_name, metric_name) if metric_name else None
    target_label = " / ".join(p for p in (sample_id, metric_label) if p) or "metric"

    for attempt in range(attempts):
        attempt_number = attempt + 1
        try:
            if semaphore is not None:
                async with semaphore:
                    raw = await asyncio.wait_for(call_factory(), timeout=timeout_seconds)
            else:
                raw = await asyncio.wait_for(call_factory(), timeout=timeout_seconds)

            score = _normalize_metric_score(raw)
            if score is None:
                raise EvaluationError(
                    "Ragas metric returned NaN or non-numeric score.",
                    guidance="Inspect the answer/contexts for empty statements or retry evaluation.",
                )
            if attempt > 0:
                logger.info(
                    "Evaluator %s succeeded on attempt %d/%d.",
                    target_label,
                    attempt_number,
                    attempts,
                )
            return score
        except Exception as exc:
            classified = classify_api_error(exc, secret=secret)
            if isinstance(classified, (AuthenticationError, MissingAPIKeyError)):
                logger.error(
                    "Evaluator %s aborted on attempt %d/%d due to authentication error: %s",
                    target_label,
                    attempt_number,
                    attempts,
                    sanitize_error_message(classified.message, secret=secret),
                )
                raise classified from exc

            if not is_retryable_api_error(classified):
                logger.error(
                    "Evaluator %s failed on attempt %d/%d (non-retryable %s): %s",
                    target_label,
                    attempt_number,
                    attempts,
                    type(classified).__name__,
                    sanitize_error_message(classified.message, secret=secret),
                )
                raise classified from exc

            if attempt >= attempts - 1:
                exhausted = build_retry_exhausted_error(
                    classified,
                    attempts_performed=attempt_number,
                    max_retries=max_retries,
                    secret=secret,
                )
                logger.error(
                    "Evaluator %s failed across %d/%d attempts (retries exhausted; any Instructor 'Total attempts: 1' log reflects one inner call, not total evaluator attempts): %s",
                    target_label,
                    attempt_number,
                    attempts,
                    exhausted.message,
                )
                raise exhausted from exc

            delay = compute_retry_delay(
                attempt,
                retry_after=classified.retry_after,
                rand_fn=rand_fn,
            )
            retry_after_note = (
                f" (Retry-After={classified.retry_after:.2f}s)"
                if classified.retry_after is not None
                else ""
            )
            logger.warning(
                "Evaluator %s attempt %d/%d failed with %s%s; retrying in %.2fs (inner Instructor 'Total attempts: 1' reflects one SDK call, not evaluator total): %s",
                target_label,
                attempt_number,
                attempts,
                type(classified).__name__,
                retry_after_note,
                delay,
                sanitize_error_message(classified.message, secret=secret),
            )
            await _sleep_for_retry(delay, sleep_fn)


def create_ragas_metrics(
    api_key: str,
    *,
    llm_model: str = DEFAULT_LLM_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Instantiate Ragas v2 metrics wired to official Google GenAI LLM & embeddings."""
    client = create_genai_client(api_key, timeout_seconds=timeout_seconds)
    evaluator_llm = llm_factory(
        llm_model,
        provider="google",
        client=client,
        max_tokens=4096,
        temperature=0.0,
    )
    evaluator_embeddings = GoogleEmbeddings(client=client, model=embedding_model)
    return {
        "context_precision": ContextPrecision(llm=evaluator_llm),
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            strictness=3,
        ),
    }


def evaluate_rag_outputs(
    rag_outputs: Sequence[RAGSampleOutput],
    *,
    api_key: str,
    config: EvaluationConfig | None = None,
    weak_threshold: float = WEAK_METRIC_THRESHOLD,
    metrics_override: Mapping[str, Any] | None = None,
    previous_result: EvaluationRunResult | None = None,
    max_concurrency: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rand_fn: Callable[[float, float], float] = random.uniform,
) -> EvaluationRunResult:
    """Run Context Precision, Faithfulness, and Answer Relevancy over RAG outputs.

    Missing or failed scores remain None/NaN and are never fabricated.
    Partial failures across metrics or questions are explicitly recorded.
    When `previous_result` is provided, only failed/missing metrics are re-evaluated.
    """
    if not rag_outputs:
        raise EvaluationError(
            "No RAG pipeline outputs provided for evaluation.",
            guidance="Run retrieval and generation before invoking Ragas evaluation.",
        )

    cfg = config or EvaluationConfig(weak_threshold=weak_threshold)
    cleaned_key = (api_key or "").strip()
    if metrics_override is None and not cleaned_key:
        raise MissingAPIKeyError()

    concurrency_limit = max(
        1,
        max_concurrency
        if max_concurrency is not None
        else getattr(cfg, "max_concurrent_judge_requests", DEFAULT_MAX_CONCURRENT_JUDGE_REQUESTS),
    )

    previous_by_id: dict[str, QuestionEvaluationResult] = (
        {qr.sample_id: qr for qr in previous_result.question_results}
        if previous_result is not None
        else {}
    )

    metrics = (
        dict(metrics_override)
        if metrics_override is not None
        else retry_with_backoff(
            lambda: create_ragas_metrics(
                cleaned_key,
                llm_model=cfg.llm_model,
                embedding_model=cfg.embedding_model,
                timeout_seconds=cfg.request_timeout_seconds,
            ),
            max_retries=cfg.max_retries,
            secret=cleaned_key,
            sleep_fn=sleep_fn,
            rand_fn=rand_fn,
        )
    )

    for required_key in METRIC_KEYS:
        if required_key not in metrics:
            raise EvaluationError(
                f"Missing required Ragas metric '{required_key}'.",
                guidance="Ensure Context Precision, Faithfulness, and Answer Relevancy are initialized.",
            )

    async def _run_all() -> tuple[list[QuestionEvaluationResult], list[str]]:
        results: list[QuestionEvaluationResult] = []
        run_warnings: list[str] = []
        total_steps = len(rag_outputs) * len(METRIC_KEYS)
        step = 0
        judge_semaphore = asyncio.Semaphore(concurrency_limit)

        for item in rag_outputs:
            if not item.succeeded or not item.contexts:
                step += len(METRIC_KEYS)
                if progress_callback is not None:
                    progress_callback(step, total_steps, f"{item.sample_id}: skipped (RAG error)")

                err_msg = item.error or "No generated answer or retrieved contexts available."
                failed = list(METRIC_KEYS)
                results.append(
                    QuestionEvaluationResult(
                        sample_id=item.sample_id,
                        question=item.question,
                        ground_truth=item.ground_truth,
                        answer=item.answer,
                        contexts=item.contexts,
                        context_precision=None,
                        faithfulness=None,
                        answer_relevancy=None,
                        weak_metrics=(),
                        failed_metrics=tuple(failed),
                        metric_errors={},
                        rag_error=err_msg,
                        status="Failed",
                        diagnostic_note=_build_diagnostic_note(
                            rag_error=err_msg,
                            weak_metrics=(),
                            failed_metrics=failed,
                        ),
                    )
                )
                continue

            metric_scores: dict[str, float | None] = {}
            metric_errors: dict[str, str] = {}
            metric_exceptions: dict[str, Exception] = {}
            prev_qr = previous_by_id.get(item.sample_id)

            metric_calls: list[tuple[str, Callable[[], Any]]] = [
                (
                    "context_precision",
                    lambda it=item: metrics["context_precision"].ascore(
                        user_input=it.question,
                        reference=it.ground_truth,
                        retrieved_contexts=list(it.contexts),
                    ),
                ),
                (
                    "faithfulness",
                    lambda it=item: metrics["faithfulness"].ascore(
                        user_input=it.question,
                        response=it.answer,
                        retrieved_contexts=list(it.contexts),
                    ),
                ),
                (
                    "answer_relevancy",
                    lambda it=item: metrics["answer_relevancy"].ascore(
                        user_input=it.question,
                        response=it.answer,
                    ),
                ),
            ]

            async def _evaluate_single_metric(
                metric_key: str,
                call_fn: Callable[[], Any],
            ) -> None:
                nonlocal step
                existing_score = (
                    getattr(prev_qr, metric_key, None) if prev_qr is not None else None
                )
                if existing_score is not None and math.isfinite(float(existing_score)):
                    metric_scores[metric_key] = float(existing_score)
                    step += 1
                    if progress_callback is not None:
                        label = METRIC_LABELS[metric_key]
                        progress_callback(step, total_steps, f"{item.sample_id}: {label} (reused)")
                    return

                try:
                    score = await _score_with_timeout_and_retry(
                        call_fn,
                        timeout_seconds=cfg.request_timeout_seconds,
                        max_retries=cfg.max_retries,
                        secret=cleaned_key,
                        semaphore=judge_semaphore,
                        sleep_fn=sleep_fn,
                        rand_fn=rand_fn,
                        sample_id=item.sample_id,
                        metric_name=metric_key,
                    )
                    metric_scores[metric_key] = score
                except (MissingAPIKeyError, AuthenticationError):
                    raise
                except RAGEvalLabError as exc:
                    metric_scores[metric_key] = None
                    metric_exceptions[metric_key] = exc
                    metric_errors[metric_key] = sanitize_error_message(
                        exc.message, secret=cleaned_key
                    )
                except Exception as exc:
                    metric_scores[metric_key] = None
                    metric_exceptions[metric_key] = exc
                    metric_errors[metric_key] = sanitize_error_message(
                        exc, secret=cleaned_key
                    )
                finally:
                    step += 1
                    if progress_callback is not None:
                        label = METRIC_LABELS[metric_key]
                        progress_callback(step, total_steps, f"{item.sample_id}: {label}")

            await asyncio.gather(
                *[
                    _evaluate_single_metric(metric_key, call_fn)
                    for metric_key, call_fn in metric_calls
                ]
            )

            failed = [k for k in METRIC_KEYS if metric_scores.get(k) is None]
            weak = [
                k
                for k in METRIC_KEYS
                if metric_scores.get(k) is not None and metric_scores[k] < weak_threshold
            ]
            status = _classify_status(
                rag_error=None,
                weak_metrics=weak,
                failed_metrics=failed,
            )
            note = _build_diagnostic_note(
                rag_error=None,
                weak_metrics=weak,
                failed_metrics=failed,
                metric_errors=metric_errors,
                failed_exceptions=metric_exceptions,
            )

            for m_key, err_msg in metric_errors.items():
                label = METRIC_LABELS.get(m_key, m_key)
                err_obj = metric_exceptions.get(m_key)
                if _is_api_availability_failure(err_obj, err_msg):
                    exhausted = bool(getattr(err_obj, "retries_exhausted", False)) or (
                        "retries exhausted" in err_msg.lower()
                    )
                    detail_kind = (
                        "transient API retries exhausted — API availability issue, not a RAG quality failure"
                        if exhausted
                        else "API availability issue, not a RAG quality failure"
                    )
                    run_warnings.append(f"{item.sample_id} ({label}): {detail_kind} — {err_msg}")
                else:
                    run_warnings.append(f"{item.sample_id} ({label}): {err_msg}")

            results.append(
                QuestionEvaluationResult(
                    sample_id=item.sample_id,
                    question=item.question,
                    ground_truth=item.ground_truth,
                    answer=item.answer,
                    contexts=item.contexts,
                    context_precision=metric_scores.get("context_precision"),
                    faithfulness=metric_scores.get("faithfulness"),
                    answer_relevancy=metric_scores.get("answer_relevancy"),
                    weak_metrics=tuple(weak),
                    failed_metrics=tuple(failed),
                    metric_errors=metric_errors,
                    rag_error=None,
                    status=status,
                    diagnostic_note=note,
                )
            )

        return results, run_warnings

    question_results, run_warnings = _run_async(_run_all())

    # Aggregate over valid numeric scores only (never substitute 0 for missing/NaN).
    aggregate: dict[str, float | None] = {}
    any_valid_score = False
    for key in METRIC_KEYS:
        vals = [
            getattr(qr, key)
            for qr in question_results
            if getattr(qr, key) is not None and math.isfinite(float(getattr(qr, key)))
        ]
        if vals:
            aggregate[key] = float(sum(vals) / len(vals))
            any_valid_score = True
        else:
            aggregate[key] = None

    if not any_valid_score:
        first_err = next(
            (
                next(iter(qr.metric_errors.values()), qr.rag_error)
                for qr in question_results
                if qr.metric_errors or qr.rag_error
            ),
            "All Ragas metric evaluations failed.",
        )
        raise EvaluationError(
            f"All Ragas metric evaluations failed: {first_err}",
            guidance=(
                "Check your GEMINI_API_KEY, model quota (HTTP 429), and network timeout, "
                "then retry with fewer questions or `gemini-3.5-flash-lite`."
            ),
        )

    passed_count = sum(1 for qr in question_results if qr.status == "Pass")
    weak_count = sum(1 for qr in question_results if qr.status == "Weak")
    partial_count = sum(1 for qr in question_results if qr.status == "Partial")
    failed_count = sum(1 for qr in question_results if qr.status == "Failed")

    return EvaluationRunResult(
        run_timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        config=cfg,
        aggregate_scores=aggregate,
        question_results=tuple(question_results),
        weak_threshold=weak_threshold,
        total_questions=len(question_results),
        passed_questions=passed_count,
        weak_questions=weak_count,
        partial_questions=partial_count,
        failed_questions=failed_count,
        warnings=tuple(run_warnings),
    )


def retry_failed_evaluations(
    previous_result: EvaluationRunResult,
    rag_outputs: Sequence[RAGSampleOutput],
    *,
    api_key: str,
    metrics_override: Mapping[str, Any] | None = None,
    max_concurrency: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rand_fn: Callable[[float, float], float] = random.uniform,
) -> EvaluationRunResult:
    """Retry only failed/missing metric evaluations from a previous partial run."""
    return evaluate_rag_outputs(
        rag_outputs,
        api_key=api_key,
        config=previous_result.config,
        weak_threshold=previous_result.weak_threshold,
        metrics_override=metrics_override,
        previous_result=previous_result,
        max_concurrency=max_concurrency,
        progress_callback=progress_callback,
        sleep_fn=sleep_fn,
        rand_fn=rand_fn,
    )
