"""Tests for evaluation dataset parsing, validation, and sample kit helpers."""

from __future__ import annotations

import json

import pytest

from rag_eval_lab.dataset import (
    EvalSample,
    get_sample_kit,
    get_template_csv_bytes,
    parse_dataset_bytes,
    samples_to_dataframe,
    validate_eval_samples,
)
from rag_eval_lab.exceptions import DatasetValidationError


def test_validate_eval_samples_accepts_valid_items() -> None:
    samples = validate_eval_samples(
        [
            {"question": "What is SLO?", "ground_truth": "99.95% availability."},
            EvalSample("Q2", "What is TTL?", "300 seconds."),
        ]
    )
    assert len(samples) == 2
    assert samples[0].sample_id == "Q1"
    assert samples[1].sample_id == "Q2"


def test_validate_eval_samples_rejects_empty_missing_and_duplicates() -> None:
    with pytest.raises(DatasetValidationError):
        validate_eval_samples([])

    with pytest.raises(DatasetValidationError, match="empty question"):
        validate_eval_samples([{"question": "  ", "ground_truth": "Answer"}])

    with pytest.raises(DatasetValidationError, match="ground-truth"):
        validate_eval_samples([{"question": "Valid question?", "ground_truth": ""}])

    with pytest.raises(DatasetValidationError, match="Duplicate question"):
        validate_eval_samples(
            [
                {"question": "What is the SLO?", "ground_truth": "99.95%"},
                {"question": "what  is the   slo?", "ground_truth": "99.95%"},
            ]
        )


def test_validate_eval_samples_enforces_max_questions() -> None:
    items = [
        {"question": f"Question {i}?", "ground_truth": f"Answer {i}"}
        for i in range(5)
    ]
    with pytest.raises(DatasetValidationError, match="limit"):
        validate_eval_samples(items, max_questions=3)


def test_parse_csv_and_json_datasets_including_aliases() -> None:
    csv_bytes = (
        "user_input,reference\n"
        "What is the latency target?,220 ms p95 latency.\n"
        "Who escalates SEV-1?,PagerDuty escalates after 10 minutes.\n"
    ).encode("utf-8")
    csv_samples = parse_dataset_bytes(csv_bytes, "eval.csv")
    assert len(csv_samples) == 2
    assert csv_samples[0].question == "What is the latency target?"

    json_bytes = json.dumps(
        {
            "samples": [
                {
                    "sample_id": "CUSTOM-1",
                    "query": "Where are secrets stored?",
                    "expected_answer": "Vault-backed environment variables.",
                }
            ]
        }
    ).encode("utf-8")
    json_samples = parse_dataset_bytes(json_bytes, "eval.json")
    assert len(json_samples) == 1
    assert json_samples[0].sample_id == "CUSTOM-1"


def test_parse_dataset_rejects_bad_formats_and_missing_columns() -> None:
    with pytest.raises(DatasetValidationError):
        parse_dataset_bytes(b"", "empty.csv")

    with pytest.raises(DatasetValidationError):
        parse_dataset_bytes(b"col1,col2\na,b\n", "bad.txt")

    with pytest.raises(DatasetValidationError, match="columns"):
        parse_dataset_bytes(b"prompt_only,other\nhi,there\n", "missing_cols.csv")

    with pytest.raises(DatasetValidationError):
        parse_dataset_bytes(b"{not valid json", "broken.json")


def test_template_csv_and_sample_kit_roundtrip() -> None:
    template = get_template_csv_bytes()
    parsed = parse_dataset_bytes(template, "template.csv")
    assert len(parsed) == 2

    filename, doc_bytes, kit_samples = get_sample_kit()
    assert filename.endswith(".txt")
    assert len(doc_bytes) > 100
    assert len(kit_samples) == 4
    df = samples_to_dataframe(kit_samples)
    assert list(df.columns) == ["sample_id", "question", "ground_truth"]
