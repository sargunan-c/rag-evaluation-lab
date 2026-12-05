"""Results Dashboard: aggregate metrics, comparisons, diagnostics, drill-down, and CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from rag_eval_lab.evaluator import (
    EvaluationRunResult,
    METRIC_KEYS,
    METRIC_LABELS,
    QuestionEvaluationResult,
)
from rag_eval_lab.utils import dataframe_to_csv_bytes

result: EvaluationRunResult | None = st.session_state.get("eval_result")

if result is None:
    st.info(
        "No evaluation results are available in this session yet. Run the RAG + Ragas "
        "evaluation pipeline to inspect aggregate scores, diagnostics, and per-question traces.",
        title="No evaluation results yet",
        icon=":material/info:",
    )
    with st.container(horizontal=True):
        st.page_link("app_pages/overview.py", label="Go to Overview", icon=":material/dashboard:")
        st.page_link(
            "app_pages/run_evaluation.py",
            label="Go to Run Evaluation",
            icon=":material/play_circle:",
        )
    st.stop()

full_df = result.to_dataframe()
csv_bytes = dataframe_to_csv_bytes(full_df)

with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(
        f"Evaluated {result.total_questions} question(s) at {result.run_timestamp_utc} | "
        f"LLM: `{result.config.llm_model}` | Embeddings: `{result.config.embedding_model}` | "
        f"Top-K: `{result.config.top_k}` | Weak threshold: `{result.weak_threshold:.2f}`"
    )
    st.download_button(
        "Download CSV results",
        data=csv_bytes,
        file_name=f"rag_evaluation_{result.run_timestamp_utc.replace(' ', '_').replace(':', '-')}.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
        key="download_results_csv_btn",
    )

# 1. Aggregate metric KPIs
st.subheader("Overall metric scores", anchor=False)

with st.container(horizontal=True):
    for key in METRIC_KEYS:
        label = METRIC_LABELS[key]
        score = result.aggregate_scores.get(key)
        if score is None:
            value_str = "N/A"
            delta_str = "Failed (all rows)"
            delta_color = "off"
        elif score >= result.weak_threshold:
            value_str = f"{score:.3f}"
            delta_str = f"Pass (>= {result.weak_threshold:.2f})"
            delta_color = "normal"
        else:
            value_str = f"{score:.3f}"
            delta_str = f"Weak (< {result.weak_threshold:.2f})"
            delta_color = "inverse"

        st.metric(
            label,
            value_str,
            delta=delta_str,
            delta_color=delta_color,
            border=True,
            height="stretch",
        )

    pass_rate = (
        f"{result.passed_questions}/{result.total_questions}"
        if result.total_questions
        else "0/0"
    )
    issue_count = result.weak_questions + result.partial_questions + result.failed_questions
    st.metric(
        "Passing questions",
        pass_rate,
        delta=(
            "All questions pass"
            if issue_count == 0
            else f"{result.weak_questions} weak, {result.partial_questions} partial, {result.failed_questions} failed"
        ),
        delta_color="normal" if issue_count == 0 else "inverse",
        border=True,
        height="stretch",
    )

if result.warnings or result.partial_questions or result.failed_questions:
    warning_lines = "\n".join(f"- {w}" for w in result.warnings[:8])
    st.warning(
        f"Some metrics or questions did not complete cleanly and remain N/A (never fabricated):\n"
        f"{warning_lines}" if warning_lines else "Some questions failed during execution.",
        title="Partial or failed evaluations detected",
        icon=":material/warning:",
    )

# 2. Metric comparison chart + weak/failed dimension diagnosis
st.subheader("Metric comparison & weakness identification", anchor=False)

chart_col, diag_col = st.columns([2, 1])

with chart_col:
    with st.container(border=True):
        st.markdown("**Per-question metric comparison**")
        chart_df = pd.DataFrame(
            [
                {
                    "sample_id": qr.sample_id,
                    "Context Precision": qr.context_precision,
                    "Faithfulness": qr.faithfulness,
                    "Answer Relevancy": qr.answer_relevancy,
                }
                for qr in result.question_results
            ]
        )
        agg_parts = []
        for k in METRIC_KEYS:
            v = result.aggregate_scores.get(k)
            agg_parts.append(f"{METRIC_LABELS[k]} {v:.2f}" if v is not None else f"{METRIC_LABELS[k]} N/A")
        chart_alt = (
            "Grouped bar comparison of Context Precision, Faithfulness, and Answer Relevancy "
            f"across {result.total_questions} questions; averages: {', '.join(agg_parts)}"
        )

        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {
                        "type": "bar",
                        "name": "Context Precision",
                        "encode": {"x": "sample_id", "y": "Context Precision"},
                        "markLine": {
                            "silent": True,
                            "symbol": "none",
                            "lineStyle": {"type": "dashed"},
                            "data": [
                                {
                                    "yAxis": result.weak_threshold,
                                    "name": f"Threshold ({result.weak_threshold:.2f})",
                                }
                            ],
                        },
                    },
                    {
                        "type": "bar",
                        "name": "Faithfulness",
                        "encode": {"x": "sample_id", "y": "Faithfulness"},
                    },
                    {
                        "type": "bar",
                        "name": "Answer Relevancy",
                        "encode": {"x": "sample_id", "y": "Answer Relevancy"},
                    },
                ],
            },
            alt=chart_alt,
            height=340,
        )

with diag_col:
    with st.container(border=True, height="stretch"):
        st.markdown("**Weak & failed metric diagnosis**")
        valid_agg = {
            k: v for k, v in result.aggregate_scores.items() if v is not None
        }
        if valid_agg:
            weakest_key = min(valid_agg, key=lambda k: valid_agg[k])
            st.caption(
                f"Lowest aggregate dimension: **{METRIC_LABELS[weakest_key]}** "
                f"({valid_agg[weakest_key]:.3f})"
            )

        dim_rows = []
        for key in METRIC_KEYS:
            weak_qs = [qr.sample_id for qr in result.question_results if key in qr.weak_metrics]
            fail_qs = [qr.sample_id for qr in result.question_results if key in qr.failed_metrics]
            avg = result.aggregate_scores.get(key)
            dim_rows.append(
                {
                    "Metric": METRIC_LABELS[key],
                    "Mean": f"{avg:.3f}" if avg is not None else "N/A",
                    "Weak rows": ", ".join(weak_qs) if weak_qs else "None",
                    "Failed rows": ", ".join(fail_qs) if fail_qs else "None",
                }
            )
        st.dataframe(
            pd.DataFrame(dim_rows),
            hide_index=True,
            alt="Summary of weak and failed questions grouped by Ragas metric",
        )

# 3. Per-question evaluation table
st.subheader("Per-question evaluation table", anchor=False)

status_filter = st.segmented_control(
    "Filter rows by evaluation status",
    ["All", "Pass", "Weak", "Partial", "Failed"],
    default="All",
    required=True,
    key="results_status_filter",
)

filtered_df = (
    full_df
    if status_filter == "All"
    else full_df[full_df["status"] == status_filter]
)

if filtered_df.empty:
    st.info(
        f"No questions match status '{status_filter}'.",
        icon=":material/info:",
    )
else:
    display_cols = [
        "sample_id",
        "question",
        "context_precision",
        "faithfulness",
        "answer_relevancy",
        "mean_score",
        "status",
        "weak_metrics",
        "failed_metrics",
        "diagnostic_note",
        "errors",
    ]
    st.dataframe(
        filtered_df[display_cols],
        hide_index=True,
        column_config={
            "sample_id": st.column_config.TextColumn("ID", width="small", pinned=True),
            "question": st.column_config.TextColumn("Question", width="large"),
            "context_precision": st.column_config.NumberColumn(
                "Context Precision", format="%.3f"
            ),
            "faithfulness": st.column_config.NumberColumn("Faithfulness", format="%.3f"),
            "answer_relevancy": st.column_config.NumberColumn(
                "Answer Relevancy", format="%.3f"
            ),
            "mean_score": st.column_config.NumberColumn("Mean", format="%.3f"),
            "status": st.column_config.TextColumn("Status", width="small"),
            "weak_metrics": st.column_config.TextColumn("Weak metrics", width="medium"),
            "failed_metrics": st.column_config.TextColumn("Failed metrics", width="medium"),
            "diagnostic_note": st.column_config.TextColumn("Diagnosis", width="large"),
            "errors": st.column_config.TextColumn("Errors", width="large"),
        },
        alt="Per-question Ragas evaluation scores, statuses, and weak or failed metric flags",
    )

# 4. Detailed per-question inspector
st.subheader("Detailed question inspection", anchor=False)

visible_results: list[QuestionEvaluationResult] = (
    list(result.question_results)
    if status_filter == "All"
    else [qr for qr in result.question_results if qr.status == status_filter]
)

if visible_results:
    result_map = {qr.sample_id: qr for qr in visible_results}
    selected_id = st.selectbox(
        "Select question to inspect",
        options=[qr.sample_id for qr in visible_results],
        format_func=lambda sid: f"{sid} [{result_map[sid].status}] — {result_map[sid].question[:90]}",
        key="inspect_sample_id",
    )
    selected = result_map[selected_id]

    with st.container(horizontal=True):
        for key in METRIC_KEYS:
            val = getattr(selected, key)
            label = METRIC_LABELS[key]
            if val is None:
                st.metric(label, "N/A", delta="Failed", delta_color="off", border=True)
            elif val >= result.weak_threshold:
                st.metric(label, f"{val:.3f}", delta="Pass", delta_color="normal", border=True)
            else:
                st.metric(label, f"{val:.3f}", delta="Weak", delta_color="inverse", border=True)
        st.metric(
            "Row status",
            selected.status,
            delta=f"{len(selected.contexts)} context(s)",
            delta_color="off",
            border=True,
        )

    if selected.rag_error:
        st.error(selected.rag_error, title="RAG pipeline error", icon=":material/error:")
    if selected.metric_errors:
        err_text = "\n".join(
            f"- **{METRIC_LABELS.get(k, k)}:** {v}" for k, v in selected.metric_errors.items()
        )
        st.error(err_text, title="Metric evaluation error(s)", icon=":material/error:")

    st.info(selected.diagnostic_note, title="Diagnostic summary", icon=":material/info:")

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Question**")
            st.write(selected.question)
            st.markdown("**Ground-truth answer**")
            st.write(selected.ground_truth)

    with col_right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Generated answer**")
            if selected.answer.strip():
                st.write(selected.answer)
            else:
                st.caption("No generated answer available due to pipeline error.")

    st.markdown("**Retrieved contexts**")
    if selected.contexts:
        for rank_idx, ctx in enumerate(selected.contexts, start=1):
            with st.container(border=True):
                st.caption(f"Retrieved Context #{rank_idx}")
                st.write(ctx)
    else:
        st.caption("No contexts were retrieved for this question.")
