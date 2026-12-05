"""Tests for Ragas evaluation orchestration, partial failures, NaN safety, and CSV formatting."""

from __future__ import annotations

import asyncio
import io
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rag_eval_lab.config import EvaluationConfig
from rag_eval_lab.document_processor import DocumentChunk
from rag_eval_lab.evaluator import (
    _score_with_timeout_and_retry,
    evaluate_rag_outputs,
    retry_failed_evaluations,
)
from rag_eval_lab.exceptions import (
    AuthenticationError,
    EvaluationError,
    TransientServiceError,
)
from rag_eval_lab.rag_pipeline import RAGSampleOutput
from rag_eval_lab.utils import dataframe_to_csv_bytes
from rag_eval_lab.vector_store import RetrievedChunk


class _FakeMetric:
    def __init__(self, behaviors: list) -> None:
        self._behaviors = list(behaviors)

    async def ascore(self, **kwargs):
        action = self._behaviors.pop(0)
        if isinstance(action, Exception):
            raise action
        return SimpleNamespace(value=action)


def _make_rag_output(
    sample_id: str,
    question: str,
    ground_truth: str,
    answer: str,
    context_text: str,
    *,
    error: str | None = None,
) -> RAGSampleOutput:
    chunk = DocumentChunk(f"{sample_id}::chunk_1", "doc.txt", 1, context_text, (1,))
    retrieved = (RetrievedChunk(chunk=chunk, score=0.88, rank=1),) if context_text else ()
    contexts = (context_text,) if context_text else ()
    return RAGSampleOutput(
        sample_id=sample_id,
        question=question,
        ground_truth=ground_truth,
        answer=answer,
        contexts=contexts,
        retrieved_chunks=retrieved,
        error=error,
    )


def test_evaluate_rag_outputs_computes_aggregates_and_weak_flags() -> None:
    rag_outputs = [
        _make_rag_output("Q1", "What is SLO?", "99.95%", "The SLO is 99.95%.", "SLO is 99.95%."),
        _make_rag_output("Q2", "What is TTL?", "300s", "Maybe check cache.", "Redis TTL is 300s."),
    ]
    metrics = {
        "context_precision": _FakeMetric([0.90, 0.40]),
        "faithfulness": _FakeMetric([1.00, 0.80]),
        "answer_relevancy": _FakeMetric([0.85, 0.50]),
    }

    result = evaluate_rag_outputs(
        rag_outputs,
        api_key="test-key",
        config=EvaluationConfig(weak_threshold=0.65, max_retries=0),
        weak_threshold=0.65,
        metrics_override=metrics,
        sleep_fn=lambda _: None,
    )

    assert result.total_questions == 2
    assert result.passed_questions == 1
    assert result.weak_questions == 1
    assert result.failed_questions == 0
    assert result.aggregate_scores["context_precision"] == pytest.approx(0.65)
    assert result.aggregate_scores["faithfulness"] == pytest.approx(0.90)
    assert result.aggregate_scores["answer_relevancy"] == pytest.approx(0.675)

    q1, q2 = result.question_results
    assert q1.status == "Pass"
    assert q2.status == "Weak"
    assert set(q2.weak_metrics) == {"context_precision", "answer_relevancy"}
    assert "Low Context Precision" in q2.diagnostic_note
    assert "Low Answer Relevancy" in q2.diagnostic_note


def test_evaluate_handles_partial_metric_nan_and_rag_failure_without_fabricating() -> None:
    rag_outputs = [
        _make_rag_output("Q1", "Question 1", "Truth 1", "Answer 1", "Context 1"),
        _make_rag_output("Q2", "Question 2", "Truth 2", "", "Context 2", error="HTTP 429 on generation"),
    ]
    # Q1: context_precision succeeds (0.8), faithfulness returns NaN, answer_relevancy times out
    metrics = {
        "context_precision": _FakeMetric([0.80]),
        "faithfulness": _FakeMetric([float("nan")]),
        "answer_relevancy": _FakeMetric([TimeoutError("request timed out")]),
    }

    result = evaluate_rag_outputs(
        rag_outputs,
        api_key="test-key",
        config=EvaluationConfig(weak_threshold=0.65, max_retries=0),
        weak_threshold=0.65,
        metrics_override=metrics,
        sleep_fn=lambda _: None,
    )

    q1, q2 = result.question_results
    assert q1.status == "Partial"
    assert q1.context_precision == pytest.approx(0.80)
    assert q1.faithfulness is None
    assert q1.answer_relevancy is None
    assert set(q1.failed_metrics) == {"faithfulness", "answer_relevancy"}

    assert q2.status == "Failed"
    assert q2.context_precision is None
    assert q2.rag_error == "HTTP 429 on generation"

    # Aggregate uses only finite valid scores, leaving completely failed metrics as None
    assert result.aggregate_scores["context_precision"] == pytest.approx(0.80)
    assert result.aggregate_scores["faithfulness"] is None
    assert result.aggregate_scores["answer_relevancy"] is None

    df = result.to_dataframe()
    assert pd.isna(df.loc[0, "faithfulness"])
    assert pd.isna(df.loc[1, "context_precision"])

    csv_bytes = dataframe_to_csv_bytes(df)
    reloaded = pd.read_csv(io.BytesIO(csv_bytes))
    assert list(reloaded["sample_id"]) == ["Q1", "Q2"]
    assert pd.isna(reloaded.loc[0, "faithfulness"])


def test_evaluate_raises_when_all_metrics_fail_and_fast_fails_auth() -> None:
    rag_outputs = [
        _make_rag_output("Q1", "Question 1", "Truth 1", "Answer 1", "Context 1"),
    ]

    all_fail_metrics = {
        "context_precision": _FakeMetric([RuntimeError("429 quota exceeded")]),
        "faithfulness": _FakeMetric([RuntimeError("429 quota exceeded")]),
        "answer_relevancy": _FakeMetric([RuntimeError("429 quota exceeded")]),
    }
    with pytest.raises(EvaluationError):
        evaluate_rag_outputs(
            rag_outputs,
            api_key="test-key",
            config=EvaluationConfig(max_retries=0),
            metrics_override=all_fail_metrics,
            sleep_fn=lambda _: None,
        )

    auth_fail_metrics = {
        "context_precision": _FakeMetric([RuntimeError("401 API_KEY_INVALID")]),
        "faithfulness": _FakeMetric([1.0]),
        "answer_relevancy": _FakeMetric([1.0]),
    }
    with pytest.raises(AuthenticationError):
        evaluate_rag_outputs(
            rag_outputs,
            api_key="bad-key",
            config=EvaluationConfig(max_retries=0),
            metrics_override=auth_fail_metrics,
            sleep_fn=lambda _: None,
        )


def test_evaluate_retries_transient_429_500_503_504_with_retry_after_and_jitter() -> None:
    rag_outputs = [
        _make_rag_output("Q1", "What is SLO?", "99.95%", "99.95%.", "SLO is 99.95%."),
    ]
    err_429 = RuntimeError("429 RESOURCE_EXHAUSTED")
    err_429.response = SimpleNamespace(status_code=429, headers={"Retry-After": "6"})
    err_500 = RuntimeError("500 INTERNAL error")
    err_503 = RuntimeError("503 UNAVAILABLE")
    err_504 = RuntimeError("504 DEADLINE_EXCEEDED")

    class _CountingMetric:
        def __init__(self, behaviors: list) -> None:
            self._behaviors = list(behaviors)
            self.calls = 0

        async def ascore(self, **kwargs):
            self.calls += 1
            action = self._behaviors.pop(0)
            if isinstance(action, Exception):
                raise action
            return SimpleNamespace(value=action)

    cp_metric = _CountingMetric([err_429, 0.91])
    faith_metric = _CountingMetric([err_500, err_503, 0.87])
    rel_metric = _CountingMetric([err_504, 0.93])
    sleeps: list[float] = []

    result = evaluate_rag_outputs(
        rag_outputs,
        api_key="test-key",
        config=EvaluationConfig(
            llm_model="gemini-3.5-flash-lite",
            max_retries=3,
            max_concurrent_judge_requests=1,
        ),
        metrics_override={
            "context_precision": cp_metric,
            "faithfulness": faith_metric,
            "answer_relevancy": rel_metric,
        },
        sleep_fn=sleeps.append,
        rand_fn=lambda lo, hi: hi,
    )

    assert cp_metric.calls == 2
    assert faith_metric.calls == 3
    assert rel_metric.calls == 2
    assert result.config.llm_model == "gemini-3.5-flash-lite"
    assert result.aggregate_scores["context_precision"] == pytest.approx(0.91)
    assert result.aggregate_scores["faithfulness"] == pytest.approx(0.87)
    assert result.aggregate_scores["answer_relevancy"] == pytest.approx(0.93)
    # Retry-After=6.0 from 429 must be respected, and jittered backoff values bounded <= 16.0
    assert any(s == pytest.approx(6.0) for s in sleeps)
    assert all(0.0 < s <= 16.0 for s in sleeps)


def test_evaluate_limits_concurrent_gemini_judge_requests() -> None:
    rag_outputs = [
        _make_rag_output("Q1", "Q1?", "T1", "A1", "C1"),
    ]
    tracker = {"active": 0, "peak": 0}

    class _ConcurrentFakeMetric:
        def __init__(self, score: float) -> None:
            self._score = score

        async def ascore(self, **kwargs):
            tracker["active"] += 1
            tracker["peak"] = max(tracker["peak"], tracker["active"])
            await asyncio.sleep(0.01)
            tracker["active"] -= 1
            return SimpleNamespace(value=self._score)

    result = evaluate_rag_outputs(
        rag_outputs,
        api_key="test-key",
        config=EvaluationConfig(max_retries=0, max_concurrent_judge_requests=2),
        metrics_override={
            "context_precision": _ConcurrentFakeMetric(0.9),
            "faithfulness": _ConcurrentFakeMetric(0.85),
            "answer_relevancy": _ConcurrentFakeMetric(0.8),
        },
        sleep_fn=lambda _: None,
    )
    assert result.passed_questions == 1
    assert tracker["peak"] <= 2

    tracker_seq = {"active": 0, "peak": 0}

    class _SeqFakeMetric:
        def __init__(self, score: float) -> None:
            self._score = score

        async def ascore(self, **kwargs):
            tracker_seq["active"] += 1
            tracker_seq["peak"] = max(tracker_seq["peak"], tracker_seq["active"])
            await asyncio.sleep(0.01)
            tracker_seq["active"] -= 1
            return SimpleNamespace(value=self._score)

    evaluate_rag_outputs(
        rag_outputs,
        api_key="test-key",
        config=EvaluationConfig(max_retries=0, max_concurrent_judge_requests=1),
        metrics_override={
            "context_precision": _SeqFakeMetric(0.9),
            "faithfulness": _SeqFakeMetric(0.85),
            "answer_relevancy": _SeqFakeMetric(0.8),
        },
        sleep_fn=lambda _: None,
    )
    assert tracker_seq["peak"] == 1


def test_retry_exhaustion_preserves_nan_and_retry_failed_skips_successful_metrics() -> None:
    rag_outputs = [
        _make_rag_output("Q1", "Q1?", "T1", "A1", "C1"),
        _make_rag_output("Q2", "Q2?", "T2", "A2", "C2"),
    ]

    class _TrackedMetric:
        def __init__(self, behaviors: list) -> None:
            self._behaviors = list(behaviors)
            self.calls = 0

        async def ascore(self, **kwargs):
            self.calls += 1
            action = self._behaviors.pop(0)
            if isinstance(action, Exception):
                raise action
            return SimpleNamespace(value=action)

    # First run: Q1 faithfulness exhausts 503 retries; all other metrics succeed
    cp_1 = _TrackedMetric([0.90, 0.88])
    faith_1 = _TrackedMetric([
        RuntimeError("503 UNAVAILABLE"),
        RuntimeError("503 UNAVAILABLE"),
        RuntimeError("503 UNAVAILABLE"),
        0.84,
    ])
    rel_1 = _TrackedMetric([0.85, 0.82])

    sleeps_1: list[float] = []
    partial_result = evaluate_rag_outputs(
        rag_outputs,
        api_key="test-key",
        config=EvaluationConfig(llm_model="gemini-3.5-flash-lite", max_retries=2),
        metrics_override={
            "context_precision": cp_1,
            "faithfulness": faith_1,
            "answer_relevancy": rel_1,
        },
        sleep_fn=sleeps_1.append,
    )

    assert len(sleeps_1) == 2
    assert partial_result.partial_questions == 1
    assert partial_result.question_results[0].faithfulness is None
    assert "503" in partial_result.question_results[0].metric_errors["faithfulness"]
    assert partial_result.question_results[1].faithfulness == pytest.approx(0.84)
    assert pd.isna(partial_result.to_dataframe().loc[0, "faithfulness"])
    assert partial_result.config.llm_model == "gemini-3.5-flash-lite"

    # Second run: retry only failed metrics; successful metrics must NOT be re-invoked
    cp_2 = _TrackedMetric([])
    faith_2 = _TrackedMetric([0.92])
    rel_2 = _TrackedMetric([])

    retried = retry_failed_evaluations(
        partial_result,
        rag_outputs,
        api_key="test-key",
        metrics_override={
            "context_precision": cp_2,
            "faithfulness": faith_2,
            "answer_relevancy": rel_2,
        },
        sleep_fn=lambda _: None,
    )

    assert cp_2.calls == 0
    assert rel_2.calls == 0
    assert faith_2.calls == 1
    assert retried.partial_questions == 0
    assert retried.passed_questions == 2
    assert retried.question_results[0].context_precision == pytest.approx(0.90)
    assert retried.question_results[0].faithfulness == pytest.approx(0.92)
    assert retried.question_results[0].answer_relevancy == pytest.approx(0.85)
    assert retried.question_results[1].faithfulness == pytest.approx(0.84)


def test_score_with_timeout_and_retry_reports_503_exhaustion_and_sanitized_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "AIzaSyFakeTestSecretKey1234567890ABCD"
    calls = {"count": 0}
    sleeps: list[float] = []

    class _InnerServerError503(Exception):
        def __init__(self) -> None:
            self.code = 503
            super().__init__(f"503 UNAVAILABLE. model overloaded for key={secret}")

    class _InstructorWrapperError(Exception):
        def __init__(self, inner: Exception) -> None:
            self.n_attempts = 1
            super().__init__(str(inner))
            self.__cause__ = inner

    async def _always_503():
        calls["count"] += 1
        raise _InstructorWrapperError(_InnerServerError503())

    with caplog.at_level(logging.WARNING, logger="rag_eval_lab.evaluator"):
        with pytest.raises(TransientServiceError) as exc_info:
            asyncio.run(
                _score_with_timeout_and_retry(
                    _always_503,
                    timeout_seconds=30.0,
                    max_retries=3,
                    secret=secret,
                    sleep_fn=sleeps.append,
                    rand_fn=lambda _lo, hi: hi,
                    sample_id="Q3",
                    metric_name="context_precision",
                )
            )

    err = exc_info.value
    assert calls["count"] == 4
    assert len(sleeps) == 3
    assert isinstance(err, TransientServiceError)
    assert err.status_code == 503
    assert err.attempts_performed == 4
    assert err.retries_exhausted is True
    assert "retries exhausted" in err.message.lower()
    assert "4 attempts" in err.message
    assert "HTTP 503" in err.message
    assert "503 UNAVAILABLE" in err.message
    assert "model overloaded" in err.message
    assert secret not in err.message

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "attempt 1/4" in combined_logs
    assert "attempt 2/4" in combined_logs
    assert "attempt 3/4" in combined_logs
    assert "4/4 attempts" in combined_logs
    assert "not total evaluator attempts" in combined_logs
    assert secret not in combined_logs


def test_q3_context_precision_503_exhaustion_preserves_diagnostics_and_other_metrics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rag_outputs = [
        _make_rag_output("Q1", "Q1?", "T1", "A1", "C1"),
        _make_rag_output("Q2", "Q2?", "T2", "A2", "C2"),
        _make_rag_output("Q3", "Q3?", "T3", "A3", "C3"),
    ]

    class _CountingMetric:
        def __init__(self, behaviors: list) -> None:
            self._behaviors = list(behaviors)
            self.calls = 0

        async def ascore(self, **kwargs):
            self.calls += 1
            action = self._behaviors.pop(0)
            if isinstance(action, Exception):
                raise action
            return SimpleNamespace(value=action)

    orig_msg = "503 UNAVAILABLE. High demand capacity spike"
    err_503 = RuntimeError(orig_msg)
    err_503.code = 503  # type: ignore[attr-defined]

    # Q1 & Q2 succeed cleanly; Q3 Context Precision fails all 4 attempts (1 + 3 retries)
    cp_metric = _CountingMetric([0.91, 0.89, err_503, err_503, err_503, err_503])
    faith_metric = _CountingMetric([0.95, 0.90, 0.87])
    rel_metric = _CountingMetric([0.93, 0.88, 0.84])
    sleeps: list[float] = []

    with caplog.at_level(logging.WARNING, logger="rag_eval_lab.evaluator"):
        result = evaluate_rag_outputs(
            rag_outputs,
            api_key="test-key",
            config=EvaluationConfig(llm_model="gemini-3.5-flash-lite", max_retries=3),
            metrics_override={
                "context_precision": cp_metric,
                "faithfulness": faith_metric,
                "answer_relevancy": rel_metric,
            },
            sleep_fn=sleeps.append,
            rand_fn=lambda lo, _hi: lo,
        )

    assert cp_metric.calls == 6  # 1 (Q1) + 1 (Q2) + 4 (Q3)
    assert faith_metric.calls == 3
    assert rel_metric.calls == 3
    assert len(sleeps) == 3

    q1, q2, q3 = result.question_results
    assert q1.status == "Pass"
    assert q2.status == "Pass"
    assert q3.status == "Partial"
    assert q3.context_precision is None
    assert q3.faithfulness == pytest.approx(0.87)
    assert q3.answer_relevancy == pytest.approx(0.84)
    assert result.aggregate_scores["context_precision"] == pytest.approx(0.90)
    assert result.aggregate_scores["faithfulness"] == pytest.approx((0.95 + 0.90 + 0.87) / 3.0)
    assert result.aggregate_scores["answer_relevancy"] == pytest.approx((0.93 + 0.88 + 0.84) / 3.0)

    cp_err = q3.metric_errors["context_precision"]
    assert "retries exhausted" in cp_err.lower()
    assert "4 attempts" in cp_err
    assert "HTTP 503" in cp_err
    assert orig_msg in cp_err

    assert len(result.warnings) == 1
    warning_text = result.warnings[0]
    assert "Q3" in warning_text
    assert "Context Precision" in warning_text
    assert "retries exhausted" in warning_text.lower()
    assert "not a rag quality failure" in warning_text.lower()
    assert "4 attempts" in warning_text
    assert "HTTP 503" in warning_text
    assert orig_msg in warning_text

    assert "Context Precision" in q3.diagnostic_note
    assert "retries were exhausted" in q3.diagnostic_note.lower()
    assert "not a rag quality failure" in q3.diagnostic_note.lower()
    assert "Low Context Precision" not in q3.diagnostic_note
    assert "4 attempts" in q3.diagnostic_note
    assert "HTTP 503" in q3.diagnostic_note
    assert orig_msg in q3.diagnostic_note

    df = result.to_dataframe()
    assert pd.isna(df.loc[2, "context_precision"])
    assert df.loc[2, "faithfulness"] == pytest.approx(0.87)
    assert df.loc[2, "errors"] == f"Context Precision: {cp_err}"
    assert df.loc[2, "diagnostic_note"] == q3.diagnostic_note

    reloaded = pd.read_csv(io.BytesIO(dataframe_to_csv_bytes(df)))
    assert pd.isna(reloaded.loc[2, "context_precision"])
    assert reloaded.loc[2, "errors"] == f"Context Precision: {cp_err}"
    assert reloaded.loc[2, "diagnostic_note"] == q3.diagnostic_note
