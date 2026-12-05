"""Evaluation dataset parsing, validation, and built-in sample inputs."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from rag_eval_lab.config import MAX_EVAL_QUESTIONS
from rag_eval_lab.exceptions import DatasetValidationError

QUESTION_ALIASES = ("question", "user_input", "query", "prompt")
GROUND_TRUTH_ALIASES = ("ground_truth", "reference", "expected_answer", "ground_truths")


@dataclass(frozen=True)
class EvalSample:
    """Single evaluation case with question and reference ground truth."""

    sample_id: str
    question: str
    ground_truth: str


def validate_eval_samples(
    raw_items: Sequence[EvalSample | Mapping[str, Any]],
    *,
    max_questions: int = MAX_EVAL_QUESTIONS,
) -> list[EvalSample]:
    """Validate evaluation questions and ground truths, returning normalized samples."""
    if not raw_items:
        raise DatasetValidationError(
            "Evaluation dataset is empty.",
            guidance="Add at least one evaluation question and ground-truth answer.",
        )

    if len(raw_items) > max_questions:
        raise DatasetValidationError(
            f"Evaluation dataset contains {len(raw_items)} questions, exceeding the limit of {max_questions}.",
            guidance=f"Limit each evaluation run to at most {max_questions} questions.",
        )

    validated: list[EvalSample] = []
    seen_questions: set[str] = set()

    for idx, item in enumerate(raw_items, start=1):
        if isinstance(item, EvalSample):
            question = item.question.strip()
            ground_truth = item.ground_truth.strip()
            sample_id = item.sample_id.strip() or f"Q{idx}"
        else:
            question = str(item.get("question", "") or "").strip()
            ground_truth = str(item.get("ground_truth", "") or "").strip()
            sample_id = str(item.get("sample_id", "") or f"Q{idx}").strip()

        if not question or question.lower() == "nan":
            raise DatasetValidationError(
                f"Row {idx} has an empty question.",
                guidance="Provide a non-empty question for every evaluation row.",
            )

        if not ground_truth or ground_truth.lower() == "nan":
            raise DatasetValidationError(
                f"Row {idx} ('{question[:50]}') is missing a ground-truth answer.",
                guidance=(
                    "Context Precision requires a reference ground-truth answer for every row. "
                    "Fill in ground_truth or remove incomplete rows."
                ),
            )

        normalized_q = " ".join(question.lower().split())
        if normalized_q in seen_questions:
            raise DatasetValidationError(
                f"Duplicate question detected at row {idx}: '{question[:70]}'.",
                guidance="Remove duplicate evaluation questions so aggregate metrics are unbiased.",
            )
        seen_questions.add(normalized_q)

        validated.append(
            EvalSample(
                sample_id=sample_id,
                question=question,
                ground_truth=ground_truth,
            )
        )

    return validated


def _resolve_column(columns: Sequence[str], aliases: tuple[str, ...]) -> str | None:
    lower_map = {col.strip().lower(): col for col in columns}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    return None


def parse_dataset_bytes(
    content: bytes,
    filename: str,
    *,
    max_questions: int = MAX_EVAL_QUESTIONS,
) -> list[EvalSample]:
    """Parse and validate a CSV or JSON evaluation dataset file."""
    if not content:
        raise DatasetValidationError(
            f"Dataset file '{filename}' is empty.",
            guidance="Upload a non-empty CSV or JSON file with 'question' and 'ground_truth' fields.",
        )

    ext = Path(filename.strip()).suffix.lower()
    if ext not in (".csv", ".json"):
        raise DatasetValidationError(
            f"Unsupported dataset file format '{ext or 'unknown'}'.",
            guidance="Upload a .csv or .json dataset file.",
        )

    if ext == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
        except Exception as exc:
            raise DatasetValidationError(
                f"Unable to parse CSV dataset '{filename}': {exc}",
                guidance="Ensure the CSV uses standard comma separation and UTF-8 encoding.",
            ) from exc

        if df.empty:
            raise DatasetValidationError(
                f"CSV dataset '{filename}' contains no rows.",
                guidance="Add at least one row with 'question' and 'ground_truth' values.",
            )

        q_col = _resolve_column(list(df.columns), QUESTION_ALIASES)
        gt_col = _resolve_column(list(df.columns), GROUND_TRUTH_ALIASES)
        if not q_col or not gt_col:
            raise DatasetValidationError(
                "CSV dataset must include 'question' and 'ground_truth' columns.",
                guidance=(
                    f"Found columns: {list(df.columns)}. Rename columns to 'question' and "
                    "'ground_truth' (or download the CSV template)."
                ),
            )

        rows = [
            {
                "sample_id": f"Q{idx}",
                "question": row[q_col],
                "ground_truth": row[gt_col],
            }
            for idx, (_, row) in enumerate(df.iterrows(), start=1)
        ]
        return validate_eval_samples(rows, max_questions=max_questions)

    try:
        parsed = json.loads(content.decode("utf-8-sig"))
    except Exception as exc:
        raise DatasetValidationError(
            f"Unable to parse JSON dataset '{filename}': {exc}",
            guidance="Provide a valid UTF-8 JSON array of objects with 'question' and 'ground_truth'.",
        ) from exc

    if isinstance(parsed, dict) and "samples" in parsed:
        parsed = parsed["samples"]

    if not isinstance(parsed, list):
        raise DatasetValidationError(
            "JSON dataset must be a list of objects (or an object containing a 'samples' list).",
            guidance='Example: [{"question": "...", "ground_truth": "..."}]',
        )

    rows = []
    for idx, entry in enumerate(parsed, start=1):
        if not isinstance(entry, dict):
            raise DatasetValidationError(
                f"JSON item {idx} is not an object.",
                guidance="Each entry must be a JSON object with 'question' and 'ground_truth' keys.",
            )
        q_key = _resolve_column(list(entry.keys()), QUESTION_ALIASES)
        gt_key = _resolve_column(list(entry.keys()), GROUND_TRUTH_ALIASES)
        rows.append(
            {
                "sample_id": entry.get("sample_id") or f"Q{idx}",
                "question": entry.get(q_key, "") if q_key else "",
                "ground_truth": entry.get(gt_key, "") if gt_key else "",
            }
        )

    return validate_eval_samples(rows, max_questions=max_questions)


def samples_to_dataframe(samples: Sequence[EvalSample]) -> pd.DataFrame:
    """Convert validated EvalSample objects to an editable/display DataFrame."""
    return pd.DataFrame(
        [
            {
                "sample_id": sample.sample_id,
                "question": sample.question,
                "ground_truth": sample.ground_truth,
            }
            for sample in samples
        ]
    )


def get_template_csv_bytes() -> bytes:
    """Return a clean CSV template for evaluation dataset uploads."""
    df = pd.DataFrame(
        [
            {
                "question": "What is the primary goal of the document's retention policy?",
                "ground_truth": "Data retention limits storage duration to operational and legal requirements.",
            },
            {
                "question": "Which team is responsible for approving production deployments?",
                "ground_truth": "The platform engineering lead and service owner must sign off before release.",
            },
        ]
    )
    return df.to_csv(index=False).encode("utf-8")


def get_sample_kit() -> tuple[str, bytes, list[EvalSample]]:
    """Return a realistic sample text document and corresponding evaluation dataset.

    Note: This provides input corpus + reference Q&A pairs only; all RAG outputs
    and Ragas scores are computed live via Gemini and Ragas.
    """
    sample_doc = (
        "ACME Cloud Platform Reliability & Incident Runbook (v2.4)\n\n"
        "1. Service Level Objectives (SLOs)\n"
        "The ACME Checkout API maintains a monthly availability SLO of 99.95% and a "
        "p95 latency target of 220 milliseconds under normal load. Error budgets are "
        "computed over a rolling 30-day window. When more than 50% of the monthly error "
        "budget is consumed within 7 days, non-critical feature deployments are frozen "
        "until postmortem remediation items are completed.\n\n"
        "2. Vector Retrieval & Caching Tier\n"
        "Product catalog lookups use a read-through Redis cluster with a 300-second TTL "
        "and a FAISS-backed semantic search fallback. Embedding index refreshes run every "
        "6 hours via a scheduled worker. Stale cache entries are invalidated immediately on "
        "inventory SKU updates through Kafka change-data-capture events.\n\n"
        "3. Incident Escalation & On-Call Policy\n"
        "Severity 1 (SEV-1) incidents indicate complete customer-facing checkout outage or "
        "data corruption and require acknowledgment within 5 minutes by the primary on-call "
        "engineer. If unacknowledged after 10 minutes, PagerDuty escalates automatically to "
        "the secondary engineer and the Engineering Manager. All SEV-1 incidents require a "
        "blameless postmortem published within 48 hours of resolution.\n\n"
        "4. Secret Management & Deployment Guardrails\n"
        "Production API keys must never be stored in source repositories or container images. "
        "All credentials are injected at runtime via Vault-backed environment variables and "
        "rotated every 90 days. Production rollouts use canary deployments starting at 5% "
        "traffic for 15 minutes before progressing to 25% and 100%.\n"
    ).encode("utf-8")

    sample_questions = [
        EvalSample(
            sample_id="Q1",
            question="What is the monthly availability SLO and p95 latency target for the ACME Checkout API?",
            ground_truth="The ACME Checkout API has a 99.95% monthly availability SLO and a 220 ms p95 latency target.",
        ),
        EvalSample(
            sample_id="Q2",
            question="Within how many minutes must a SEV-1 incident be acknowledged, and what happens if it is missed?",
            ground_truth="A SEV-1 incident must be acknowledged within 5 minutes; if unacknowledged after 10 minutes, PagerDuty escalates to the secondary engineer and the Engineering Manager.",
        ),
        EvalSample(
            sample_id="Q3",
            question="How often are embedding indexes refreshed and how are stale Redis cache entries invalidated?",
            ground_truth="Embedding indexes refresh every 6 hours, and stale Redis cache entries are invalidated immediately on SKU updates via Kafka CDC events.",
        ),
        EvalSample(
            sample_id="Q4",
            question="What canary rollout traffic percentages are used for production deployments?",
            ground_truth="Canary deployments start at 5% traffic for 15 minutes before progressing to 25% and then 100%.",
        ),
    ]

    return "acme_reliability_runbook.txt", sample_doc, sample_questions
