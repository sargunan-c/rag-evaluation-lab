"""Evaluation dataset upload, interactive editing, and strict validation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from rag_eval_lab.config import MAX_EVAL_QUESTIONS
from rag_eval_lab.dataset import (
    EvalSample,
    get_sample_kit,
    get_template_csv_bytes,
    parse_dataset_bytes,
    samples_to_dataframe,
    validate_eval_samples,
)
from rag_eval_lab.exceptions import DatasetValidationError

if "dataset_editor_version" not in st.session_state:
    st.session_state.dataset_editor_version = 0

st.subheader("1. Import evaluation dataset (CSV or JSON)", anchor=False)
st.caption(
    f"Provide evaluation questions and reference ground-truth answers (up to {MAX_EVAL_QUESTIONS} "
    "rows). Ground truths are required to evaluate Context Precision."
)

with st.container(horizontal=True, vertical_alignment="bottom"):
    dataset_file = st.file_uploader(
        "Upload CSV or JSON dataset",
        type=["csv", "json"],
        key="dataset_file_uploader",
        help="Required columns/keys: 'question' and 'ground_truth'.",
    )
    st.download_button(
        "Download CSV template",
        data=get_template_csv_bytes(),
        file_name="rag_eval_dataset_template.csv",
        mime="text/csv",
        icon=":material/download:",
        key="download_template_btn",
    )

with st.container(horizontal=True):
    if st.button(
        "Import uploaded file",
        type="primary",
        icon=":material/upload_file:",
        key="import_dataset_btn",
        disabled=dataset_file is None,
    ):
        if dataset_file is not None:
            try:
                parsed = parse_dataset_bytes(dataset_file.getvalue(), dataset_file.name)
                st.session_state.eval_samples = parsed
                st.session_state.dataset_editor_version += 1
                st.session_state.rag_outputs = []
                st.session_state.eval_result = None
                st.success(
                    f"Validated and imported {len(parsed)} evaluation row(s) from {dataset_file.name}.",
                    icon=":material/check_circle:",
                )
            except DatasetValidationError as exc:
                st.error(
                    f"{exc.message}\n\nGuidance: {exc.guidance}" if exc.guidance else exc.message,
                    title="Dataset validation failed",
                    icon=":material/error:",
                )

    if st.button(
        "Load sample Q&A pairs",
        icon=":material/science:",
        key="load_sample_questions_btn",
    ):
        _, _, sample_questions = get_sample_kit()
        st.session_state.eval_samples = sample_questions
        st.session_state.dataset_editor_version += 1
        st.session_state.rag_outputs = []
        st.session_state.eval_result = None
        st.rerun()

    if st.button(
        "Clear dataset",
        icon=":material/delete:",
        key="clear_dataset_btn",
        disabled=not st.session_state.get("eval_samples"),
    ):
        st.session_state.eval_samples = []
        st.session_state.dataset_editor_version += 1
        st.session_state.rag_outputs = []
        st.session_state.eval_result = None
        st.rerun()

st.divider()
st.subheader("2. Edit & validate questions and ground truths", anchor=False)

current_samples: list[EvalSample] = st.session_state.get("eval_samples", [])
if current_samples:
    base_df = samples_to_dataframe(current_samples)
else:
    base_df = pd.DataFrame(
        {
            "sample_id": pd.Series(dtype="string"),
            "question": pd.Series(dtype="string"),
            "ground_truth": pd.Series(dtype="string"),
        }
    )

editor_key = f"dataset_editor_v{st.session_state.dataset_editor_version}"
edited_df = st.data_editor(
    base_df,
    key=editor_key,
    num_rows="dynamic",
    hide_index=True,
    column_config={
        "sample_id": st.column_config.TextColumn(
            "ID",
            width="small",
            help="Optional identifier (auto-filled as Q1, Q2... if blank).",
        ),
        "question": st.column_config.TextColumn(
            "Question",
            width="large",
            required=True,
        ),
        "ground_truth": st.column_config.TextColumn(
            "Ground truth answer",
            width="large",
            required=True,
        ),
    },
    alt="Editable table of evaluation questions and reference ground-truth answers",
)

if st.button(
    "Save & validate dataset",
    type="primary",
    icon=":material/fact_check:",
    key="save_dataset_btn",
):
    rows = []
    for idx, (_, row) in enumerate(edited_df.fillna("").iterrows(), start=1):
        q_val = str(row.get("question", "")).strip()
        gt_val = str(row.get("ground_truth", "")).strip()
        sid_val = str(row.get("sample_id", "")).strip() or f"Q{idx}"
        if not q_val and not gt_val:
            continue
        rows.append(
            {
                "sample_id": sid_val,
                "question": q_val,
                "ground_truth": gt_val,
            }
        )

    try:
        validated = validate_eval_samples(rows)
        st.session_state.eval_samples = validated
        st.session_state.dataset_editor_version += 1
        st.session_state.rag_outputs = []
        st.session_state.eval_result = None
        st.success(
            f"Saved {len(validated)} validated evaluation sample(s).",
            icon=":material/check_circle:",
        )
    except DatasetValidationError as exc:
        st.error(
            f"{exc.message}\n\nGuidance: {exc.guidance}" if exc.guidance else exc.message,
            title="Validation failed",
            icon=":material/error:",
        )

if st.session_state.get("eval_samples"):
    st.caption(f"Active validated dataset: {len(st.session_state.eval_samples)} question(s).")
    st.page_link(
        "app_pages/run_evaluation.py",
        label="Proceed to Run Evaluation",
        icon=":material/play_circle:",
    )
else:
    st.info(
        "Add rows directly in the table above, import a CSV/JSON file, or click "
        "`Load sample Q&A pairs` to get started.",
        title="No active evaluation questions",
        icon=":material/info:",
    )
