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
    search_feedback_faiss,
    search_similar_feedback,
    store_feedback,
)
from src.embedding_engine import DEFAULT_EMBEDDING_MODEL, get_embedding
from src.evaluation import (
    DEFAULT_TEST_DATASET_PATH,
    clear_eval_cache,
    compare_engines_evaluation,
    evaluate_csv,
    evaluate_engine,
    get_combined_evaluation_dataset,
    load_eval_cache,
)
from src.jev_engine import (
    DEFAULT_JEV_ENDPOINT,
    DEFAULT_OPENCODE_ENDPOINT,
    analyze_feedback_jev,
)
from src.llm_engine import (
    ASPECTS,
    DEFAULT_OLLAMA_MODEL,
    SENTIMENTS,
    URGENCY_LEVELS,
    analyze_feedback,
    analyze_feedback_multimode,
)

DetectorFactory.seed = 0

_TAMIL_SCRIPT_RE = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI_SCRIPT_RE = re.compile(r"[\u0900-\u097F]")

# Common English words/stopwords to prevent collision with Hinglish/Tanglish tokens
_ENGLISH_COMMON_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on",
    "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we",
    "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when",
    "make", "can", "like", "time", "no", "just", "him", "know", "take", "people", "into",
    "year", "your", "good", "some", "could", "them", "see", "other", "than", "then", "now",
    "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two",
    "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any",
    "these", "give", "day", "most", "us", "is", "are", "was", "were", "been", "has", "had",
    "food", "hostel", "mess", "library", "exam", "exams", "class", "classes", "teacher",
    "teachers", "professor", "professors", "water", "room", "rooms", "wifi", "internet",
    "clean", "dirty", "bad", "worst", "great", "excellent", "admin", "office", "student",
    "students", "college", "campus", "complaint", "issue", "problem", "days", "down", "completely"
}

# Unambiguous Tanglish (Tamil in Roman script) words & markers
_TANGLISH_WORDS = {
    # Food & campus living
    "sapadu", "saapadu", "saapaadu", "thanni", "thani", "satham", "saatham", "kaapi", "chappathi",
    # Evaluative / adjectives
    "nalla", "nallave", "nallathu", "mosam", "mosama", "paravala", "paravalla", "azhaga", "azhagana",
    "kevalam", "kevalama", "sariya", "sariyilla", "kashtam", "kashtama", "pothum", "pothuma",
    # Negations & verbs
    "ille", "illa", "illai", "irukku", "iruku", "irukanga", "irukkanga", "irundhathu", "irundhadhu",
    "kedaikila", "kedaikala", "kedaikkala", "varala", "varudhu", "varuthu", "vara", "varum",
    "aagala", "aagalai", "aaguthu", "aagiduchu", "aachu", "mudiyala", "mudiyum", "theriyala", "theriyum",
    "odanjuduchu", "odanjiduchu", "odanchiduchu", "odanchuduchu", "odanji", "udanjuduchu", "udanjiduchu", "odanja",
    "panranga", "pannunga", "pannanga", "panna", "solranga", "solla", "solruru",
    "valikuthu", "venum", "vendaam", "vendam", "podunga", "vaanga", "ponga", "kudunga",
    # Adverbs, pronouns, particles
    "romba", "konjam", "neraiya", "neraya", "avlo", "ivlo", "evalo",
    "enga", "inga", "anga", "unga", "ungala", "avanga", "ivanga", "adhu", "idhu", "enna", "ennada",
    "ennathu", "ethu", "eppadi", "ippadi", "appadi", "aana", "aanal", "aanaal", "kooda",
    "mattam", "mattum", "pasanga", "thambi", "anna", "akka"
}

# Unambiguous Hinglish (Hindi in Roman script) words & markers
_HINGLISH_WORDS = {
    # Food & campus living
    "khana", "khaana", "pani", "paani", "kamra", "bijli", "sadak", "sarak", "roti", "chai",
    # Evaluative / adjectives
    "acha", "achha", "achhi", "achhe", "accha", "acchi", "acche", "theek", "thik", "sahi",
    "kharab", "bekar", "bakwas", "ganda", "gandi", "mushkil", "aasan", "sasta", "mehenga",
    # Negations, verbs, auxiliaries
    "nahi", "nhi", "nhii", "hain", "hai", "tha", "thi", "hoga", "hogi", "hoge",
    "raha", "rahi", "rahe", "hota", "hoti", "hote", "aata", "aati", "aate", "karta", "karti", "karte",
    "karna", "karo", "kijiye", "padhate", "padhai", "padha", "samjhaya", "samajh", "aaya", "aayi", "aaye",
    "gaya", "gayi", "gaye", "diya", "chahiye", "mila", "mili", "mile",
    "chalu", "chal", "tut", "toot", "toota", "tooti", "toote",
    # Adverbs, pronouns, particles, conjunctions
    "bahut", "bohot", "bhot", "bilkul", "thoda", "jyada", "zyada", "kuch", "kyun", "kyu",
    "kaise", "kaisa", "kaisi", "kahan", "kaha", "idhar", "udhar",
    "yeh", "woh", "mera", "meri", "mere", "tera", "teri", "tere", "apna", "apni", "apne",
    "hum", "hume", "humare", "aap", "aapka", "aapke", "unka", "inka",
    "aur", "bhi", "toh", "lekin", "magar", "mein", "zaroorat"
}

_TANGLISH_PHRASES = (
    "nalla ille", "nalla illa", "slow ah", "romba slow", "work aagala",
    "sapadu nalla", "nalla teach", "irukku", "ille", "illa", "odanjuduchu", "odanjiruchu"
)

_HINGLISH_PHRASES = (
    "nhi hain", "nahi hai", "nhi hai", "nahi aa", "acha nhi",
    "acha nahi", "bilkul kharab", "acha padhate", "khana acha", "tut gaya", "toot gaya"
)


def detect_language(text: str) -> str:
    """Detect feedback language reliably across English (en), Hindi (hi), Tamil (ta), Hinglish (he), and Tanglish (te)."""
    if not isinstance(text, str) or not text.strip():
        return "unknown"

    cleaned = text.strip()

    # 1. Native script detection
    if _TAMIL_SCRIPT_RE.search(cleaned):
        return "ta"
    if _DEVANAGARI_SCRIPT_RE.search(cleaned):
        return "hi"

    # 2. Tokenize Roman / Latin text into lower-case words
    tokens = re.findall(r"[a-zA-Z]+", cleaned.lower())
    if not tokens:
        return "unknown"

    tanglish_score = 0
    hinglish_score = 0

    for tok in tokens:
        if tok in _TANGLISH_WORDS:
            tanglish_score += 2
        elif len(tok) > 4 and (tok.endswith("la") or tok.endswith("nga") or tok.endswith("aagala")):
            tanglish_score += 1

        if tok in _HINGLISH_WORDS:
            hinglish_score += 2

    cleaned_lower = cleaned.lower()
    for phrase in _TANGLISH_PHRASES:
        if phrase in cleaned_lower:
            tanglish_score += 3

    for phrase in _HINGLISH_PHRASES:
        if phrase in cleaned_lower:
            hinglish_score += 3

    if tanglish_score > 0 and tanglish_score > hinglish_score:
        return "te"

    if hinglish_score > 0 and hinglish_score >= tanglish_score:
        return "he"

    # 3. For standard Latin text on campus, avoid random languages (e.g. hr, sw, af)
    try:
        detected = detect(cleaned)
        if detected == "en":
            return "en"
    except LangDetectException:
        pass

    # Default to 'en' for English/Romanized text rather than random non-campus languages
    return "en"


def process_feedback_submission(
    feedback_text: str,
    *,
    mode: str = "llm",
    api_key: str | None = None,
    endpoint: str | None = None,
) -> tuple[int, str, dict[str, Any]]:
    """Run pipeline for a single student feedback submission.

    Supports both 'llm' (local Ollama) and 'jev' (OpenCode Zen System One) modes.

    Returns:
        (row_id, detected_language, ai_results)

    Raises:
        ValueError: If input text is empty or analysis returns an error payload.
    """
    if not isinstance(feedback_text, str) or not feedback_text.strip():
        raise ValueError("Please enter feedback text before submitting.")

    cleaned = feedback_text.strip()
    language = detect_language(cleaned)
    chosen_mode = str(mode).strip().lower()

    if chosen_mode == "jev":
        ai_results = analyze_feedback_jev(cleaned, api_key=api_key, endpoint=endpoint)
    else:
        ai_results = analyze_feedback(cleaned)
        if isinstance(ai_results, dict) and "error" not in ai_results:
            ai_results.setdefault("engine", "llm")

    if "error" in ai_results:
        prefix = "JEV analysis" if chosen_mode == "jev" else "Local LLM analysis"
        raise ValueError(f"{prefix} failed: {ai_results['error']}")

    vector = get_embedding(cleaned)
    row_id = store_feedback(cleaned, language, ai_results, vector, engine=chosen_mode)
    return row_id, language, ai_results


def _render_sidebar() -> None:
    """Render analysis mode controls, JEV settings, and active stack configuration."""
    load_dotenv()
    ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    embedding_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    current_mode = st.session_state.get("analysis_mode", "llm")

    with st.sidebar:
        st.header("Analysis Engine")
        st.caption("Switch between local LLM and JEV decision engines:")

        mode_col1, mode_col2 = st.columns(2)
        with mode_col1:
            if st.button("🤖 LLM", key="sidebar_mode_llm_btn", use_container_width=True,
                         type="primary" if current_mode == "llm" else "secondary"):
                st.session_state["analysis_mode"] = "llm"
                st.rerun()
        with mode_col2:
            if st.button("⚡ JEV", key="sidebar_mode_jev_btn", use_container_width=True,
                         type="primary" if current_mode == "jev" else "secondary"):
                st.session_state["analysis_mode"] = "jev"
                st.rerun()

        if current_mode == "jev":
            st.info("⚡ **JEV Mode Active**\n\nFast typed decisions via OpenCode Zen System One.")
            with st.expander("⚡ JEV / OpenCode Settings", expanded=False):
                env_key = os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY") or ""
                if env_key:
                    st.success("API Key: Configured in `.env` (hidden for privacy)")

                jev_key = st.text_input(
                    "Override API Key (Optional):",
                    value="",
                    type="password",
                    key="sidebar_jev_api_key_input",
                    placeholder="Leave blank to use key from .env",
                    help="Free-tier OpenCode / TypeSafe AI API key.",
                )
                if jev_key and jev_key.strip():
                    st.session_state["jev_api_key"] = jev_key.strip()
                elif env_key:
                    st.session_state["jev_api_key"] = env_key.strip()

                endpoint_choice = st.selectbox(
                    "API Endpoint:",
                    options=[
                        DEFAULT_OPENCODE_ENDPOINT,
                        DEFAULT_JEV_ENDPOINT,
                        "Custom",
                    ],
                    index=0,
                    key="sidebar_jev_endpoint_select",
                )
                if endpoint_choice == "Custom":
                    custom_endpoint = st.text_input(
                        "Custom JEV URL:",
                        value=st.session_state.get("jev_endpoint") or DEFAULT_OPENCODE_ENDPOINT,
                        key="sidebar_custom_jev_endpoint",
                    )
                    st.session_state["jev_endpoint"] = custom_endpoint
                else:
                    st.session_state["jev_endpoint"] = endpoint_choice
        else:
            st.success("🤖 **LLM Mode Active**\n\n100% local CPU inference via Ollama.")

        st.divider()
        st.header("Stack Architecture")
        st.caption(f"**LLM:** `{ollama_model}` (Ollama)")
        st.caption(f"**Embeddings:** `{embedding_model}`")
        st.caption("**Storage:** SQLite + FAISS (Vector Search)")
        st.divider()
        st.markdown(
            "**Supported Languages**\n"
            "- English (`en`)\n"
            "- Hindi (`hi`)\n"
            "- Tamil (`ta`)\n"
            "- Hinglish (`he`)\n"
            "- Tanglish (`te`)"
        )


def _render_student_tab() -> None:
    """Render the Student Feedback Submission workflow supporting both LLM and JEV modes."""
    current_mode = st.session_state.get("analysis_mode", "llm")

    st.subheader("Submit Campus Feedback")
    st.write(
        "Share campus feedback in English, Hindi, Tamil, Hinglish, or Tanglish. "
        "Activate your preferred analysis engine below."
    )

    mode_col1, mode_col2, mode_status = st.columns([1, 1, 2])
    with mode_col1:
        if st.button("🤖 LLM Mode", key="tab_mode_llm_btn", use_container_width=True,
                     type="primary" if current_mode == "llm" else "secondary"):
            st.session_state["analysis_mode"] = "llm"
            st.rerun()
    with mode_col2:
        if st.button("⚡ JEV Mode", key="tab_mode_jev_btn", use_container_width=True,
                     type="primary" if current_mode == "jev" else "secondary"):
            st.session_state["analysis_mode"] = "jev"
            st.rerun()
    with mode_status:
        if current_mode == "jev":
            st.info("⚡ **JEV Mode Active** (OpenCode Zen System One)")
        else:
            st.success("🤖 **LLM Mode Active** (Local Ollama CPU)")

    user_text = st.text_area(
        "Write your feedback in English, Hindi, Tamil, Hinglish, or Tanglish:",
        height=140,
        placeholder="e.g., sapadu nalla ille / khana acha nhi hain / The hostel Wi-Fi is down.",
        key="student_feedback_input",
    )

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        submit_llm = st.button(
            "🤖 Submit (LLM Mode)",
            key="submit_llm_btn",
            use_container_width=True,
            type="primary" if current_mode == "llm" else "secondary",
        )
    with col_btn2:
        submit_jev = st.button(
            "⚡ Submit (JEV Mode)",
            key="submit_jev_btn",
            use_container_width=True,
            type="primary" if current_mode == "jev" else "secondary",
        )

    submit_default = st.button("Submit", key="submit_feedback_btn")

    target_mode: str | None = None
    if submit_llm:
        target_mode = "llm"
    elif submit_jev:
        target_mode = "jev"
    elif submit_default:
        target_mode = current_mode

    if target_mode:
        if not user_text or not user_text.strip():
            st.warning("Please enter some feedback text before submitting.")
            return

        spinner_text = (
            "Analyzing with JEV System One..."
            if target_mode == "jev"
            else "Analyzing securely on local CPU..."
        )
        with st.spinner(spinner_text):
            try:
                api_key = st.session_state.get("jev_api_key") or os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY")
                endpoint = st.session_state.get("jev_endpoint") or os.getenv("JEV_ENDPOINT") or DEFAULT_OPENCODE_ENDPOINT
                row_id, lang, ai_results = process_feedback_submission(
                    user_text,
                    mode=target_mode,
                    api_key=api_key,
                    endpoint=endpoint,
                )
            except Exception as exc:
                if target_mode == "jev":
                    st.error(
                        f"{exc}\n\nPlease check your JEV / OpenCode API key and endpoint in the sidebar."
                    )
                else:
                    st.error(
                        f"{exc}\n\nIf Ollama is not running, start it locally with "
                        "`ollama serve` and ensure `qwen2.5:1.5b` is available."
                    )
                return

        engine_label = "⚡ JEV Mode" if target_mode == "jev" else "🤖 LLM Mode"
        st.success(f"Feedback #{row_id} submitted successfully via **{engine_label}**! (Detected language: `{lang}`)")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Sentiment", ai_results.get("sentiment", "N/A"))
        col2.metric("Aspect", ai_results.get("aspect", "N/A"))
        col3.metric("Urgency", ai_results.get("urgency", "N/A"))
        col4.metric("Engine", engine_label)
        st.info(f"**Actionable Theme:** {ai_results.get('theme', '')}")
        with st.expander("Raw Extracted JSON"):
            st.json(ai_results)


def _render_single_eval_report(report: dict[str, Any]) -> None:
    """Render metrics, language disparity alert, and charts for a single engine evaluation."""
    sent_m = report["sentiment"]
    asp_m = report["aspect"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sentiment Macro F1", f"{sent_m['global_f1']:.2f}")
    m2.metric("Aspect Macro F1", f"{asp_m['global_f1']:.2f}")
    m3.metric("Sentiment Lang Gap", f"{sent_m['max_language_gap']:.2f}")
    cache_hits = report.get("cache_hits", 0)
    m4.metric("Errors / Cache Hits", f"{report.get('error_count', 0)} / {cache_hits}")

    if sent_m["max_language_gap"] > 0.15 or asp_m["max_language_gap"] > 0.15:
        st.warning(
            f"Cross-language performance gap detected — lowest Sentiment F1 on "
            f"`{sent_m['worst_language']}` ({sent_m['language_breakdown'][sent_m['worst_language']]:.2f}) "
            f"vs `{sent_m['best_language']}` ({sent_m['language_breakdown'][sent_m['best_language']]:.2f})."
        )
    else:
        st.success("Balanced performance across evaluated languages (language gap <= 0.15).")

    st.markdown("**Per-Language Macro F1**")
    bias_df = pd.DataFrame(
        {
            "Sentiment F1": sent_m["language_breakdown"],
            "Aspect F1": asp_m["language_breakdown"],
        }
    )
    st.bar_chart(bias_df)

    if "class_breakdown" in asp_m:
        with st.expander("Aspect Per-Class F1 Breakdown"):
            st.json(asp_m["class_breakdown"])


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
        table_cols = ["id", "timestamp"]
        if "engine" in df.columns:
            table_cols.append("engine")
        table_cols.extend(["language", "sentiment", "aspect", "urgency", "theme", "human_verified", "raw_text"])
        st.dataframe(
            df[table_cols],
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

    # 2. Cross-Language Semantic Search (Powered by FAISS)
    st.markdown("### Cross-Language Semantic Search")
    st.caption("Powered by FAISS Vector Index & Multilingual Embeddings")
    search_col1, search_col2, search_col3 = st.columns([3, 1, 1])
    search_query = search_col1.text_input(
        "Search in any language (English, Hindi, Tamil, Hinglish, Tanglish):",
        placeholder="e.g., hostel internet issue / sapadu nalla ille / khana acha nhi",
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
            with st.spinner("Searching FAISS vector index across languages..."):
                query_vec = get_embedding(search_query.strip())
                target_aspect = None if aspect_filter == "All" else aspect_filter
                matches = search_feedback_faiss(
                    query_vec,
                    n_results=int(top_k),
                    aspect=target_aspect,
                )
            if not matches:
                st.info("No matching feedback found in the vector database.")
            else:
                st.write(f"Found **{len(matches)}** matching records:")
                for match in matches:
                    meta = match.get("metadata", {})
                    similarity = match.get("similarity")
                    sim_pct = f"{similarity * 100:.1f}%" if similarity is not None else "N/A"
                    verified_badge = "✅ Verified" if meta.get("human_verified") else "🤖 AI Predicted"
                    engine_badge = "⚡ JEV" if meta.get("engine") == "jev" else "🤖 LLM"
                    theme_str = f" | Theme: *{meta.get('theme')}*" if meta.get("theme") else ""
                    st.markdown(
                        f"**#{match['id']}** (Match: `{sim_pct}` | "
                        f"Engine: `{engine_badge}` | "
                        f"Lang: `{meta.get('language', 'unknown')}` | "
                        f"Aspect: `{meta.get('aspect', 'N/A')}` | "
                        f"Sentiment: `{meta.get('sentiment', 'N/A')}` | "
                        f"Urgency: `{meta.get('urgency', 'N/A')}` | "
                        f"`{verified_badge}`{theme_str})\n\n"
                        f"> {match['text']}"
                    )

    st.divider()

    # 3. Model Accountability & Cross-Language Bias Metrics (Module 4)
    st.markdown("### Evaluation & Cross-Language Fairness")
    st.caption("Benchmark local LLM vs JEV System One across English, Hindi, Tamil, Hinglish, and Tanglish.")

    eval_c1, eval_c2 = st.columns(2)
    with eval_c1:
        eval_engine_choice = st.radio(
            "Evaluation Engine",
            options=["🤖 LLM Mode", "⚡ JEV Mode", "⚖️ Compare Both (LLM vs JEV)"],
            index=0,
            key="eval_engine_choice",
        )
    with eval_c2:
        include_db = st.checkbox(
            "Include Live Human-Verified DB Records",
            value=False,
            key="eval_include_db_verified",
            help="Merges verified records from SQLite with the base benchmark dataset.",
        )
        use_cache = st.checkbox(
            "Use Local Prediction Cache (Saves JEV credits)",
            value=True,
            key="eval_use_cache",
            help="Reuses saved predictions so repeated tests spend 0 API calls.",
        )

    combined_dataset = get_combined_evaluation_dataset(include_verified_db=include_db)
    total_dataset_rows = len(combined_dataset)

    slider_col1, slider_col2 = st.columns([2, 1])
    with slider_col1:
        sample_limit = st.slider(
            "Number of Samples to Evaluate",
            min_value=1,
            max_value=total_dataset_rows,
            value=min(15, total_dataset_rows),
            key="eval_sample_limit",
        )
    with slider_col2:
        st.caption(f"Total available: **{total_dataset_rows} samples**\n(Base: 25 | DB Verified: {total_dataset_rows - 25})")

    cache_info = load_eval_cache()
    if cache_info:
        st.caption(f"💾 Local prediction cache: **{len(cache_info)}** pre-computed result(s).")
        if st.button("Clear Prediction Cache", key="clear_cache_btn"):
            clear_eval_cache()
            st.success("Evaluation cache cleared.")
            st.rerun()

    if st.button("Run Benchmark Evaluation", key="run_eval_btn", type="primary"):
        with st.spinner("Evaluating models across multilingual benchmark..."):
            try:
                api_key = st.session_state.get("jev_api_key") or os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY")
                endpoint = st.session_state.get("jev_endpoint") or os.getenv("JEV_ENDPOINT") or DEFAULT_OPENCODE_ENDPOINT

                if "Compare Both" in eval_engine_choice:
                    report = compare_engines_evaluation(
                        combined_dataset,
                        use_cache=use_cache,
                        api_key=api_key,
                        endpoint=endpoint,
                        limit=int(sample_limit),
                    )
                    st.session_state["last_eval_report"] = report
                    st.session_state["eval_mode"] = "comparison"
                elif "JEV" in eval_engine_choice:
                    report = evaluate_engine(
                        combined_dataset,
                        engine="jev",
                        use_cache=use_cache,
                        api_key=api_key,
                        endpoint=endpoint,
                        limit=int(sample_limit),
                    )
                    st.session_state["last_eval_report"] = report
                    st.session_state["eval_mode"] = "single"
                else:
                    if not include_db:
                        try:
                            report = evaluate_csv(DEFAULT_TEST_DATASET_PATH, limit=int(sample_limit))
                        except TypeError:
                            report = evaluate_csv(DEFAULT_TEST_DATASET_PATH)
                    else:
                        report = evaluate_engine(
                            combined_dataset,
                            engine="llm",
                            use_cache=use_cache,
                            limit=int(sample_limit),
                        )
                    st.session_state["last_eval_report"] = report
                    st.session_state["eval_mode"] = "single"
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

    report = st.session_state.get("last_eval_report")
    if report:
        if "comparison" in report:
            comp = report["comparison"]
            st.markdown("#### ⚖️ Head-to-Head Comparison: LLM vs JEV")

            sent_c = comp["sentiment_f1"]
            asp_c = comp["aspect_f1"]
            lat_c = comp["latency"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Sentiment F1 (LLM ➔ JEV)",
                f"{sent_c['llm']:.2f} ➔ {sent_c['jev']:.2f}",
                delta=f"{sent_c['delta']:+.2f}",
            )
            c2.metric(
                "Aspect F1 (LLM ➔ JEV)",
                f"{asp_c['llm']:.2f} ➔ {asp_c['jev']:.2f}",
                delta=f"{asp_c['delta']:+.2f}",
            )
            if "urgency_f1" in comp:
                urg_c = comp["urgency_f1"]
                c3.metric(
                    "Urgency F1 (LLM ➔ JEV)",
                    f"{urg_c['llm']:.2f} ➔ {urg_c['jev']:.2f}",
                    delta=f"{urg_c['delta']:+.2f}",
                )
            else:
                c3.metric("Evaluated Samples", comp.get("total_samples", 0))

            c4.metric(
                "Avg Latency",
                f"LLM: {lat_c['llm_avg']}s | JEV: {lat_c['jev_avg']}s",
            )

            comp_df = pd.DataFrame(
                {
                    "LLM Macro F1": [sent_c["llm"], asp_c["llm"]],
                    "JEV Macro F1": [sent_c["jev"], asp_c["jev"]],
                },
                index=["Sentiment", "Aspect"],
            )
            st.markdown("**Macro F1: LLM vs JEV**")
            st.bar_chart(comp_df)

            llm_tab, jev_tab = st.tabs(["🤖 LLM Breakdown", "⚡ JEV Breakdown"])
            with llm_tab:
                _render_single_eval_report(report["llm"])
            with jev_tab:
                _render_single_eval_report(report["jev"])
        else:
            _render_single_eval_report(report)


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
