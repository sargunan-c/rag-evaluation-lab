"""Headless Streamlit UI integration tests using AppTest with mocked Gemini & Ragas."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from rag_eval_lab.config import EvaluationConfig
from rag_eval_lab.document_processor import DocumentChunk
from rag_eval_lab.evaluator import evaluate_rag_outputs
from rag_eval_lab.rag_pipeline import RAGSampleOutput
from rag_eval_lab.vector_store import RetrievedChunk

APP_PATH = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


class _MockEmbeddingsClient:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def embed_documents(self, texts):
        n = len(texts)
        vecs = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            vecs[i, i % 4] = 1.0
        return vecs

    def embed_query(self, text):
        return np.array([1.0, 0.2, 0.1, 0.0], dtype=np.float32)


class _MockRAGGenerator:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def generate_answer(self, question, retrieved_chunks):
        return f"Grounded answer for: {question}"


class _MockMetric:
    def __init__(self, score: float) -> None:
        self._score = score

    async def ascore(self, **kwargs):
        return SimpleNamespace(value=self._score)


def test_multipage_navigation_and_sample_kit_flow() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert at.sidebar.selectbox(key="llm_model").value == "gemini-3.5-flash-lite"
    assert at.sidebar.selectbox(key="embedding_model").value == "gemini-embedding-001"

    # Load built-in sample kit from Overview page
    at.button(key="load_sample_kit_btn").click().run()
    assert not at.exception
    assert len(at.session_state["documents"]) == 1
    assert len(at.session_state["chunks"]) >= 1
    assert len(at.session_state["eval_samples"]) == 4

    # Visit every page cleanly
    for page_path in (
        "app_pages/documents.py",
        "app_pages/dataset.py",
        "app_pages/run_evaluation.py",
        "app_pages/results.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception


def test_end_to_end_mocked_evaluation_and_results_dashboard() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    # Load sample documents & 4 Q&A pairs
    at.button(key="load_sample_kit_btn").click().run()
    assert not at.exception

    # Provide a synthetic key in session state and navigate to Run Evaluation
    at.session_state["api_key_input"] = "test-session-api-key"
    at.switch_page("app_pages/run_evaluation.py").run()
    assert not at.exception

    mock_metrics = {
        "context_precision": _MockMetric(0.92),
        "faithfulness": _MockMetric(0.88),
        "answer_relevancy": _MockMetric(0.84),
    }

    with (
        patch("rag_eval_lab.embeddings.GeminiEmbeddingsClient", _MockEmbeddingsClient),
        patch("rag_eval_lab.rag_pipeline.GeminiRAGGenerator", _MockRAGGenerator),
        patch("rag_eval_lab.evaluator.create_ragas_metrics", return_value=mock_metrics),
    ):
        at.button(key="run_eval_btn").click().run()
        assert not at.exception
        assert at.session_state["eval_result"] is not None

    # Switch to Results Dashboard and verify KPIs, chart, dataframe, and download
    at.switch_page("app_pages/results.py").run()
    assert not at.exception
    assert len(at.echarts_chart) == 1
    assert len(at.dataframe) >= 2
    assert len(at.download_button) == 1
    assert at.metric[0].value == "0.920"
    assert at.metric[1].value == "0.880"
    assert at.metric[2].value == "0.840"


def test_results_dashboard_displays_retry_exhausted_diagnostic_in_table_and_warnings() -> None:
    chunk = DocumentChunk("doc::1", "doc.txt", 1, "SLO context.", (1,))
    rag_outputs = [
        RAGSampleOutput(
            sample_id="Q1",
            question="Q1?",
            ground_truth="G1",
            answer="A1",
            contexts=("SLO context.",),
            retrieved_chunks=(RetrievedChunk(chunk, 0.9, 1),),
        ),
        RAGSampleOutput(
            sample_id="Q2",
            question="Q2?",
            ground_truth="G2",
            answer="A2",
            contexts=("SLO context.",),
            retrieved_chunks=(RetrievedChunk(chunk, 0.9, 1),),
        ),
        RAGSampleOutput(
            sample_id="Q3",
            question="Q3?",
            ground_truth="G3",
            answer="A3",
            contexts=("SLO context.",),
            retrieved_chunks=(RetrievedChunk(chunk, 0.9, 1),),
        ),
    ]

    class _CountingMetric:
        def __init__(self, behaviors: list) -> None:
            self._behaviors = list(behaviors)

        async def ascore(self, **kwargs):
            action = self._behaviors.pop(0)
            if isinstance(action, Exception):
                raise action
            return SimpleNamespace(value=action)

    err_503 = RuntimeError("503 UNAVAILABLE: upstream overloaded")
    err_503.code = 503  # type: ignore[attr-defined]
    partial_result = evaluate_rag_outputs(
        rag_outputs,
        api_key="test-key",
        config=EvaluationConfig(max_retries=3),
        metrics_override={
            "context_precision": _CountingMetric([0.90, 0.88, err_503, err_503, err_503, err_503]),
            "faithfulness": _CountingMetric([0.92, 0.91, 0.89]),
            "answer_relevancy": _CountingMetric([0.85, 0.86, 0.87]),
        },
        sleep_fn=lambda _: None,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    at.session_state["eval_result"] = partial_result
    at.switch_page("app_pages/results.py").run()
    assert not at.exception

    warning_text = " ".join(w.value for w in at.warning)
    assert "Q3" in warning_text
    assert "Context Precision" in warning_text
    assert "4 attempts" in warning_text
    assert "HTTP 503" in warning_text

    table_df = at.dataframe[1].value
    q3_row = table_df.loc[table_df["sample_id"] == "Q3"].iloc[0]
    assert "Retries exhausted after 4 attempts" in q3_row["errors"]
    assert "HTTP 503" in q3_row["errors"]
    assert "503 UNAVAILABLE: upstream overloaded" in q3_row["errors"]
    assert "Low Context Precision" not in q3_row["diagnostic_note"]
    assert "not a RAG quality failure" in q3_row["diagnostic_note"]
