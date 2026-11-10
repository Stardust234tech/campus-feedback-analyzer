"""Module 5: Streamlit Frontend & Dashboard.

Goal:
    Provide the Student Input form and Admin Dashboard tying together
    Modules 1-4 (local LLM analysis, multilingual embeddings, SQLite/ChromaDB
    persistence, semantic search, human verification, and F1/bias evaluation).
"""

from __future__ import annotations

from contextlib import closing
import os
import re
from typing import Any

from dotenv import load_dotenv
from langdetect import DetectorFactory, LangDetectException, detect
import pandas as pd
import streamlit as st

from src.db_manager import (
    get_all_feedback,
    init_relational_db,
    mark_feedback_verified,
    search_similar_feedback,
    store_feedback,
)
from src.embedding_engine import DEFAULT_EMBEDDING_MODEL, get_embedding
from src.evaluation import DEFAULT_TEST_DATASET_PATH, evaluate_csv
from src.llm_engine import ASPECTS, DEFAULT_OLLAMA_MODEL, SENTIMENTS, URGENCY_LEVELS, analyze_feedback

DetectorFactory.seed = 0

_TAMIL_SCRIPT_RE = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI_SCRIPT_RE = re.compile(r"[\u0900-\u097F]")


def detect_language(text: str) -> str:
    """Detect feedback language reliably across English, Hindi, and Tamil."""
    if not isinstance(text, str) or not text.strip():
        return "unknown"

    cleaned = text.strip()
    if _TAMIL_SCRIPT_RE.search(cleaned):
        return "ta"
    if _DEVANAGARI_SCRIPT_RE.search(cleaned):
        return "hi"

    try:
        return detect(cleaned)
    except LangDetectException:
        return "unknown"


def process_feedback_submission(feedback_text: str) -> tuple[int, str, dict[str, str]]:
    """Run Modules 1-3 for a single student feedback submission.

    Returns:
        (row_id, detected_language, ai_results)

    Raises:
        ValueError: If input text is empty or LLM analysis returns an error payload.
    """
    if not isinstance(feedback_text, str) or not feedback_text.strip():
        raise ValueError("Please enter feedback text before submitting.")

    cleaned = feedback_text.strip()
    language = detect_language(cleaned)
    ai_results = analyze_feedback(cleaned)
    if "error" in ai_results:
        raise ValueError(f"Local LLM analysis failed: {ai_results['error']}")

    vector = get_embedding(cleaned)
    row_id = store_feedback(cleaned, language, ai_results, vector)
    return row_id, language, ai_results


def _render_sidebar() -> None:
    """Render privacy notice and active local model configuration in the sidebar."""
    load_dotenv()
    ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    embedding_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    with st.sidebar:
        st.header("Local Privacy Stack")
        st.success("100% Local Inference — No Cloud APIs")
        st.caption(f"**LLM:** `{ollama_model}` (Ollama)")
        st.caption(f"**Embeddings:** `{embedding_model}`")
        st.caption("**Storage:** SQLite + ChromaDB")
        st.divider()
        st.markdown(
            "**Supported Languages**\n"
            "- English (`en`)\n"
            "- Hindi (`hi`)\n"
            "- Tamil (`ta`)"
        )


def _render_student_tab() -> None:
    """Render the Student Feedback Submission workflow."""
    st.subheader("Submit Feedback")
    st.write("Share campus feedback in English, Hindi, or Tamil. All analysis runs locally.")

    user_text = st.text_area(
        "Write your feedback in English, Hindi, or Tamil:",
        height=140,
        placeholder="e.g., The hostel Wi-Fi has been down for three days before exams.",
        key="student_feedback_input",
    )

    if st.button("Submit", type="primary", key="submit_feedback_btn"):
        if not user_text or not user_text.strip():
            st.warning("Please enter some feedback text before submitting.")
            return

        with st.spinner("Analyzing securely on local CPU..."):
            try:
                row_id, lang, ai_results = process_feedback_submission(user_text)
            except Exception as exc:
                st.error(
                    f"{exc}\n\nIf Ollama is not running, start it locally with "
                    "`ollama serve` and ensure `qwen2.5:1.5b` is available."
                )
                return

        st.success(f"Feedback #{row_id} submitted successfully! (Detected language: `{lang}`)")
        col1, col2, col3 = st.columns(3)
        col1.metric("Sentiment", ai_results.get("sentiment", "N/A"))
        col2.metric("Aspect", ai_results.get("aspect", "N/A"))
        col3.metric("Urgency", ai_results.get("urgency", "N/A"))
        st.info(f"**Actionable Theme:** {ai_results.get('theme', '')}")
        with st.expander("Raw Extracted JSON"):
            st.json(ai_results)


def _render_admin_tab() -> None:
    """Render Admin Dashboard visualizations, semantic search, verification, and bias metrics."""
    st.subheader("Admin Dashboard")

    records = get_all_feedback()
    df = pd.DataFrame(records) if records else pd.DataFrame()

    # 1. KPI Overview & Bar Charts
    if df.empty:
        st.info("No feedback records stored yet. Submit feedback in the Student Input tab to populate charts.")
    else:
        total_count = len(df)
        high_urgency_count = int((df["urgency"] == "High").sum())
        negative_pct = (df["sentiment"] == "Negative").mean() * 100.0
        verified_count = int(df["human_verified"].sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Feedback", total_count)
        k2.metric("High Urgency", high_urgency_count)
        k3.metric("Negative Share", f"{negative_pct:.0f}%")
        k4.metric("Human Verified", f"{verified_count}/{total_count}")

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("**Feedback by Aspect**")
            st.bar_chart(df["aspect"].value_counts())
        with chart_col2:
            st.markdown("**Feedback by Sentiment**")
            st.bar_chart(df["sentiment"].value_counts())

        chart_col3, chart_col4 = st.columns(2)
        with chart_col3:
            st.markdown("**Feedback by Language**")
            st.bar_chart(df["language"].value_counts())
        with chart_col4:
            st.markdown("**Feedback by Urgency**")
            st.bar_chart(df["urgency"].value_counts())

        st.markdown("**Recent Feedback Records**")
        st.dataframe(
            df[["id", "timestamp", "language", "sentiment", "aspect", "urgency", "theme", "human_verified", "raw_text"]],
            use_container_width=True,
            hide_index=True,
        )

        # Human-in-the-loop verification
        with st.expander("Verify or Correct Labels (Human-in-the-Loop)"):
            selected_id = st.selectbox(
                "Feedback ID",
                options=df["id"].tolist(),
                key="verify_feedback_id",
            )
            current_row = df[df["id"] == selected_id].iloc[0]
            v_col1, v_col2, v_col3 = st.columns(3)
            new_sentiment = v_col1.selectbox(
                "Sentiment",
                options=SENTIMENTS,
                index=SENTIMENTS.index(current_row["sentiment"]) if current_row["sentiment"] in SENTIMENTS else 0,
                key="verify_sentiment",
            )
            new_aspect = v_col2.selectbox(
                "Aspect",
                options=ASPECTS,
                index=ASPECTS.index(current_row["aspect"]) if current_row["aspect"] in ASPECTS else 0,
                key="verify_aspect",
            )
            new_urgency = v_col3.selectbox(
                "Urgency",
                options=URGENCY_LEVELS,
                index=URGENCY_LEVELS.index(current_row["urgency"]) if current_row["urgency"] in URGENCY_LEVELS else 0,
                key="verify_urgency",
            )
            if st.button("Verify & Save", key="verify_feedback_btn"):
                ok = mark_feedback_verified(
                    int(selected_id),
                    verified=True,
                    sentiment=new_sentiment,
                    aspect=new_aspect,
                    urgency=new_urgency,
                )
                if ok:
                    st.success(f"Record #{selected_id} verified and synced.")
                    st.rerun()
                else:
                    st.error(f"Record #{selected_id} not found.")

    st.divider()

    # 2. Cross-Language Semantic Search (ChromaDB)
    st.markdown("### Cross-Language Semantic Search")
    search_col1, search_col2, search_col3 = st.columns([3, 1, 1])
    search_query = search_col1.text_input(
        "Search similar feedback (English, Hindi, or Tamil):",
        placeholder="e.g., hostel internet issue",
        key="semantic_search_query",
    )
    aspect_filter = search_col2.selectbox(
        "Aspect Filter",
        options=("All", *ASPECTS),
        key="semantic_aspect_filter",
    )
    top_k = search_col3.number_input(
        "Results",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
        key="semantic_top_k",
    )

    if st.button("Search", key="semantic_search_btn"):
        if not search_query or not search_query.strip():
            st.warning("Enter a search query first.")
        else:
            with st.spinner("Searching multilingual vector index..."):
                query_vec = get_embedding(search_query.strip())
                where_clause = None if aspect_filter == "All" else {"aspect": aspect_filter}
                matches = search_similar_feedback(
                    query_vec,
                    n_results=int(top_k),
                    where=where_clause,
                )
            if not matches:
                st.info("No matching feedback found in the vector database.")
            else:
                for match in matches:
                    meta = match.get("metadata", {})
                    similarity = match.get("similarity")
                    sim_label = f"{similarity:.2f}" if similarity is not None else "N/A"
                    st.markdown(
                        f"**#{match['id']}** (Similarity: `{sim_label}` | "
                        f"Lang: `{meta.get('language', 'unknown')}` | "
                        f"Aspect: `{meta.get('aspect', 'N/A')}` | "
                        f"Sentiment: `{meta.get('sentiment', 'N/A')}` | "
                        f"Urgency: `{meta.get('urgency', 'N/A')}`)\n\n"
                        f"> {match['text']}"
                    )

    st.divider()

    # 3. Model Accountability & Cross-Language Bias Metrics (Module 4)
    st.markdown("### Evaluation & Cross-Language Bias Tracking")
    st.caption(f"Ground-truth benchmark: `{DEFAULT_TEST_DATASET_PATH}`")

    if st.button("Run Benchmark Evaluation", key="run_eval_btn"):
        with st.spinner("Evaluating local LLM across English, Hindi, and Tamil ground truth..."):
            try:
                report = evaluate_csv(DEFAULT_TEST_DATASET_PATH)
                st.session_state["last_eval_report"] = report
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

    report = st.session_state.get("last_eval_report")
    if report:
        sent_m = report["sentiment"]
        asp_m = report["aspect"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sentiment Macro F1", f"{sent_m['global_f1']:.2f}")
        m2.metric("Aspect Macro F1", f"{asp_m['global_f1']:.2f}")
        m3.metric("Sentiment Lang Gap", f"{sent_m['max_language_gap']:.2f}")
        m4.metric("LLM Errors", report["error_count"])

        if sent_m["max_language_gap"] > 0.15 or asp_m["max_language_gap"] > 0.15:
            st.warning(
                f"Cross-language performance gap detected — lowest Sentiment F1 on "
                f"`{sent_m['worst_language']}` ({sent_m['language_breakdown'][sent_m['worst_language']]:.2f}) "
                f"vs `{sent_m['best_language']}` ({sent_m['language_breakdown'][sent_m['best_language']]:.2f})."
            )
        else:
            st.success("Balanced performance across evaluated languages (language gap <= 0.15).")

        bias_df = pd.DataFrame(
            {
                "Sentiment F1": sent_m["language_breakdown"],
                "Aspect F1": asp_m["language_breakdown"],
            }
        )
        st.bar_chart(bias_df)


def main() -> None:
    """Configure and render the Multilingual Campus Feedback Analyzer Streamlit app."""
    st.set_page_config(
        page_title="Multilingual Campus Feedback Analyzer",
        page_icon="🎓",
        layout="wide",
    )

    with closing(init_relational_db()):
        pass

    st.title("Multilingual Campus Feedback Analyzer")
    st.caption("Privacy-first local AI feedback classification, semantic search, and fairness auditing.")

    _render_sidebar()

    tab1, tab2 = st.tabs(["Student Input", "Admin Dashboard"])
    with tab1:
        _render_student_tab()
    with tab2:
        _render_admin_tab()


if __name__ == "__main__":
    main()
