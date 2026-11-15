"""Module 5: Streamlit Frontend & Dashboard.

Goal:
    Provide the Student Input form and Admin Dashboard tying together
    Modules 1-4 (local LLM analysis, multilingual embeddings, SQLite/ChromaDB
    persistence, semantic search, human verification, and F1/bias evaluation).
"""

from __future__ import annotations

from contextlib import closing
import json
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
    CAMPUS_HOSTELS,
    DEFAULT_OLLAMA_MODEL,
    OCCURRENCE_TIMEFRAME_OPTIONS,
    SENTIMENTS,
    URGENCY_LEVELS,
    analyze_feedback,
    analyze_feedback_multimode,
    get_aspect_followup_questions,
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
    name: str = "",
    roll_number: str = "",
    department: str = "",
    confirmed_aspect: str | None = None,
    details: dict[str, Any] | None = None,
    mode: str = "llm",
    api_key: str | None = None,
    endpoint: str | None = None,
) -> tuple[int, str, dict[str, Any]]:
    """Run pipeline for a single student feedback submission.

    Supports both 'llm' (local Ollama) and 'jev' (OpenCode Zen System One) modes.
    Enriches embeddings with verified aspect and questionnaire details.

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

    if confirmed_aspect and str(confirmed_aspect).strip():
        ai_results["aspect"] = confirmed_aspect.strip()

    # Build an enriched text embedding that includes the confirmed aspect and details
    details_blob = ""
    if isinstance(details, dict) and details:
        details_blob = " ".join(f"{k}: {v}" for k, v in details.items() if v)
    combined_embed_text = f"{cleaned} | {ai_results.get('aspect', '')} | {details_blob}".strip()

    vector = get_embedding(combined_embed_text)
    row_id = store_feedback(
        cleaned,
        language,
        ai_results,
        vector,
        name=name,
        roll_number=roll_number,
        department=department,
        details=details,
        engine=chosen_mode,
    )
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
    """Render Student Ticket Intake form with 200-word limit and 5-6 question clarification workflow."""
    current_mode = st.session_state.get("analysis_mode", "llm")

    st.subheader("🎓 Student Portal: Raise a Campus Ticket")
    st.write(
        "Enter your student details and describe your issue (up to 200 words). "
        "Our AI assistant will analyze the complaint and formulate 5 to 6 clarifying questions "
        "to ensure 100% accurate classification and fast resolution."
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

    # Step 1: Student Information
    st.markdown("#### 1️⃣ Student Details")
    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        student_name = st.text_input("Full Name*", key="student_name_input", placeholder="e.g. Rahul Sharma")
    with s_col2:
        student_roll = st.text_input("Roll / Registration Number*", key="student_roll_input", placeholder="e.g. RA2411003010123")
    with s_col3:
        student_dept = st.selectbox(
            "Department*",
            options=[
                "Computer Science & Engineering (CSE)",
                "Electronics & Communication (ECE)",
                "Electrical & Electronics (EEE)",
                "Mechanical Engineering",
                "Civil Engineering",
                "Information Technology (IT)",
                "Biotechnology",
                "Management & Business (MBA/BBA)",
                "Science & Humanities",
                "Other Department",
            ],
            key="student_dept_input",
        )

    # Step 2: Problem Query (Max 200 words)
    st.markdown("#### 2️⃣ Complaint / Grievance Description")
    user_text = st.text_area(
        "Describe your query / issue in English, Hindi, Tamil, Hinglish, or Tanglish (Max 200 words)*:",
        height=130,
        placeholder="e.g., table odanjuduchu in room 402 / khana acha nhi hain / faculty is rude during doubt clearing...",
        key="student_feedback_input",
    )

    words = user_text.strip().split() if user_text and user_text.strip() else []
    word_count = len(words)
    exceeds_limit = word_count > 200
    if exceeds_limit:
        st.error(f"⚠️ Query exceeds the 200-word limit ({word_count} / 200 words). Please shorten your description to proceed.")
    else:
        st.caption(f"📝 Word count: **{word_count}** / 200 words")

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        analyze_clicked = st.button(
            "🔍 Step 1: Analyze Query & Generate Questions",
            key="submit_feedback_btn",
            type="primary",
            use_container_width=True,
            disabled=exceeds_limit,
        )
    with col_btn2:
        if st.button("🔄 Reset / Clear Form", key="reset_form_btn", use_container_width=True):
            st.session_state.pop("ticket_draft", None)
            st.session_state.pop("ticket_submitted", None)
            st.rerun()

    col_q1, col_q2 = st.columns(2)
    with col_q1:
        submit_llm = st.button("🤖 Quick Submit (LLM)", key="submit_llm_btn", use_container_width=True)
    with col_q2:
        submit_jev = st.button("⚡ Quick Submit (JEV)", key="submit_jev_btn", use_container_width=True)

    quick_mode: str | None = None
    if submit_llm:
        quick_mode = "llm"
    elif submit_jev:
        quick_mode = "jev"

    if quick_mode:
        if not user_text or not user_text.strip():
            st.warning("Please enter some feedback text before submitting.")
            return
        res_name = student_name.strip() if student_name and student_name.strip() else "Student"
        res_roll = student_roll.strip() if student_roll and student_roll.strip() else "N/A"
        with st.spinner("Submitting ticket directly..."):
            try:
                api_key = st.session_state.get("jev_api_key") or os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY")
                endpoint = st.session_state.get("jev_endpoint") or os.getenv("JEV_ENDPOINT") or DEFAULT_OPENCODE_ENDPOINT
                row_id, lang, ai_results = process_feedback_submission(
                    user_text.strip(),
                    name=res_name,
                    roll_number=res_roll,
                    department=student_dept,
                    mode=quick_mode,
                    api_key=api_key,
                    endpoint=endpoint,
                )
                engine_label = "⚡ JEV Mode" if quick_mode == "jev" else "🤖 LLM Mode"
                st.success(f"Feedback #{row_id} submitted successfully via **{engine_label}**! (Detected language: `{lang}`)")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Sentiment", ai_results.get("sentiment", "N/A"))
                c2.metric("Aspect", ai_results.get("aspect", "N/A"))
                c3.metric("Urgency", ai_results.get("urgency", "N/A"))
                c4.metric("Engine", engine_label)
                st.info(f"**Actionable Theme:** {ai_results.get('theme', '')}")
                return
            except Exception as exc:
                st.error(f"Submission failed: {exc}")
                if quick_mode == "jev":
                    st.warning(
                        "⚡ **JEV Mode requires an active internet connection and reachable cloud endpoint**.\n\n"
                        "Click below to switch to **🤖 LLM Mode (Local Ollama)** to submit using 100% offline local inference."
                    )
                    if st.button("🤖 Switch to Local LLM Mode", key="fallback_quick_llm_btn"):
                        st.session_state["analysis_mode"] = "llm"
                        st.rerun()
                return

    if analyze_clicked:
        if not user_text.strip():
            st.warning("Please enter some feedback text before submitting.")
            return

        res_name = student_name.strip() if student_name and student_name.strip() else "Student"
        res_roll = student_roll.strip() if student_roll and student_roll.strip() else "N/A"

        with st.spinner("Analyzing query and preparing contextual questions..."):
            try:
                api_key = st.session_state.get("jev_api_key") or os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY")
                endpoint = st.session_state.get("jev_endpoint") or os.getenv("JEV_ENDPOINT") or DEFAULT_OPENCODE_ENDPOINT
                ai_results = analyze_feedback_multimode(
                    user_text.strip(),
                    mode=current_mode,
                    api_key=api_key,
                    endpoint=endpoint,
                )
                if "error" in ai_results:
                    st.error(f"Analysis failed: {ai_results['error']}")
                    if current_mode == "jev":
                        st.warning(
                            "⚡ **JEV Mode requires an active internet connection and reachable cloud endpoint** (`opencode.ai`).\n\n"
                            "Click below to switch to **🤖 LLM Mode (Local Ollama)** to run 100% offline without internet or external API calls."
                        )
                        if st.button("🤖 Switch to Local LLM Mode & Proceed", key="fallback_step1_llm_btn", type="primary"):
                            st.session_state["analysis_mode"] = "llm"
                            st.rerun()
                    return

                st.session_state["ticket_draft"] = {
                    "name": res_name,
                    "roll_number": res_roll,
                    "department": student_dept,
                    "raw_text": user_text.strip(),
                    "analysis": ai_results,
                    "predicted_aspect": ai_results.get("aspect", "Infrastructure"),
                    "mode": current_mode,
                }
                st.session_state.pop("ticket_submitted", None)
                st.rerun()
            except Exception as exc:
                st.error(f"Analysis error: {exc}")
                return

    # Step 3: Interactive Clarification Questions Form
    draft = st.session_state.get("ticket_draft")
    if draft:
        st.divider()
        st.markdown("### 📋 Step 2: Confirm Aspect & Answer Follow-up Questions")
        pred_aspect = draft["predicted_aspect"]
        st.info(
            f"🤖 **Initial AI Prediction**: Aspect = **`{pred_aspect}`** | "
            f"Sentiment = **`{draft['analysis'].get('sentiment')}`** | "
            f"Urgency = **`{draft['analysis'].get('urgency')}`**"
        )

        with st.container():
            aspect_idx = ASPECTS.index(pred_aspect) if pred_aspect in ASPECTS else 0
            confirmed_aspect = st.selectbox(
                "1. Confirm Complaint Aspect (AI Predicted — edit dropdown if incorrect)*",
                options=ASPECTS,
                index=aspect_idx,
                key="confirmed_aspect_selectbox",
                help="Crucial question: establishing the exact aspect ensures 100% accurate search and department routing.",
            )

            followup_questions = get_aspect_followup_questions(confirmed_aspect)
            st.markdown(f"**Specific details for `{confirmed_aspect}`:**")

            answers: dict[str, Any] = {}
            for q in followup_questions:
                q_key = f"form_q_{confirmed_aspect}_{q['key']}"
                if q["type"] == "select":
                    val = st.selectbox(f"{q['label']}*", options=q["options"], key=q_key)
                else:
                    val = st.text_input(f"{q['label']}*", placeholder=q.get("placeholder", ""), key=q_key)
                answers[q["label"]] = val

            submit_final = st.button("🚀 Submit Final Ticket", key="submit_final_ticket_btn", type="primary", use_container_width=True)

        if submit_final:
            with st.spinner("Submitting ticket and indexing for administrative search..."):
                try:
                    api_key = st.session_state.get("jev_api_key") or os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY")
                    endpoint = st.session_state.get("jev_endpoint") or os.getenv("JEV_ENDPOINT") or DEFAULT_OPENCODE_ENDPOINT
                    row_id, lang, final_results = process_feedback_submission(
                        draft["raw_text"],
                        name=draft["name"],
                        roll_number=draft["roll_number"],
                        department=draft["department"],
                        confirmed_aspect=confirmed_aspect,
                        details=answers,
                        mode=draft["mode"],
                        api_key=api_key,
                        endpoint=endpoint,
                    )
                    st.session_state["ticket_submitted"] = {
                        "ticket_id": row_id,
                        "name": draft["name"],
                        "roll_number": draft["roll_number"],
                        "department": draft["department"],
                        "aspect": confirmed_aspect,
                        "urgency": final_results.get("urgency"),
                        "theme": final_results.get("theme"),
                        "engine": draft["mode"].upper(),
                        "details": answers,
                        "language": lang,
                    }
                    st.session_state.pop("ticket_draft", None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Submission failed: {exc}")

    # Success Receipt Display
    receipt = st.session_state.get("ticket_submitted")
    if receipt:
        st.success(f"🎉 **Ticket #{receipt['ticket_id']} registered successfully!** (Language: `{receipt.get('language')}`)")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Student", receipt["name"])
        r2.metric("Confirmed Aspect", receipt["aspect"])
        r3.metric("Urgency", receipt["urgency"])
        r4.metric("Engine", receipt["engine"])
        st.info(f"**Actionable Theme:** {receipt.get('theme', '')}")
        with st.expander("📋 View Submitted Questionnaire Details", expanded=True):
            st.json(receipt["details"])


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
        for col_name in ["name", "roll_number", "department", "engine"]:
            if col_name in df.columns:
                table_cols.append(col_name)
        table_cols.extend(["aspect", "urgency", "sentiment", "theme", "human_verified", "raw_text"])
        st.dataframe(
            df[table_cols],
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("🔍 View Ticket Questionnaire Details"):
            ticket_sel = st.selectbox(
                "Select Ticket ID to view full student responses:",
                options=df["id"].tolist(),
                key="view_ticket_detail_id",
            )
            t_row = df[df["id"] == ticket_sel].iloc[0]
            st.markdown(
                f"**Ticket #{ticket_sel}** — "
                f"**{t_row.get('name', 'Anonymous')}** (`{t_row.get('roll_number', 'N/A')}`) | "
                f"Dept: `{t_row.get('department', 'N/A')}` | "
                f"Aspect: `{t_row.get('aspect', 'N/A')}`"
            )
            st.write(f"**Initial Query:** {t_row.get('raw_text', '')}")
            d_dict = t_row.get("details_dict", {})
            if d_dict:
                st.markdown("**Clarification Answers:**")
                st.json(d_dict)
            else:
                st.caption("No additional questionnaire details recorded.")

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
                    name_info = f" | Student: **{meta.get('name')}** ({meta.get('roll_number')})" if meta.get("name") else ""
                    dept_info = f" | Dept: `{meta.get('department')}`" if meta.get("department") else ""
                    st.markdown(
                        f"**Ticket #{match['id']}** (Match: `{sim_pct}` | "
                        f"Engine: `{engine_badge}`{name_info}{dept_info} | "
                        f"Aspect: `{meta.get('aspect', 'N/A')}` | "
                        f"Sentiment: `{meta.get('sentiment', 'N/A')}` | "
                        f"Urgency: `{meta.get('urgency', 'N/A')}` | "
                        f"`{verified_badge}`{theme_str})\n\n"
                        f"> **Query:** {match['text']}"
                    )
                    details_raw = meta.get("details", "{}")
                    if details_raw and details_raw != "{}":
                        try:
                            d_parsed = json.loads(details_raw) if isinstance(details_raw, str) else details_raw
                            if d_parsed:
                                with st.expander(f"View Questionnaire Answers for Ticket #{match['id']}"):
                                    st.json(d_parsed)
                        except Exception:
                            pass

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
