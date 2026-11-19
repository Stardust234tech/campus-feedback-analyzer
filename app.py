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
import streamlit_shadcn_ui as ui

from src.db_manager import (
    delete_feedback_record,
    get_all_feedback,
    init_relational_db,
    mark_feedback_verified,
    predict_aspect_sentiment_knn,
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
    load_labelled_dataset,
)
from src.jev_engine import (
    DEFAULT_JEV_ENDPOINT,
    DEFAULT_OPENCODE_ENDPOINT,
    analyze_feedback_jev,
)
from src.llm_engine import (
    ASPECTS,
    CAMPUS_DEPARTMENTS,
    CAMPUS_HOSTELS,
    DEFAULT_OLLAMA_MODEL,
    OCCURRENCE_TIMEFRAME_OPTIONS,
    SENTIMENTS,
    URGENCY_LEVELS,
    analyze_feedback,
    analyze_feedback_multimode,
    anchor_aspect_by_keywords,
    audit_classification,
    detect_explicit_keyword_aspects,
    get_aspect_followup_questions,
    get_subjects_for_department,
    DEPARTMENT_SUBJECTS,
    parse_aspect_list,
    predict_hybrid_pipeline,
    validate_feedback_query,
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


def _inject_shadcn_css() -> None:
    """Inject clean, minimalist Shadcn UI (Zinc palette) styling and suppress left sidebar."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Global typography & background */
        html, body, [data-testid="stAppViewContainer"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
            background-color: #09090b !important;
            color: #f4f4f5 !important;
        }

        /* Suppress left sidebar and toggle buttons completely */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        section[data-testid="stSidebar"] {
            display: none !important;
        }

        /* Suppress default Streamlit header bar decoration */
        header[data-testid="stHeader"] {
            background-color: transparent !important;
        }
        #MainMenu, footer {
            visibility: hidden !important;
        }

        /* Main container layout */
        .main .block-container {
            max-width: 1060px !important;
            padding-top: 2rem !important;
            padding-bottom: 4rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }

        /* Headings */
        h1, h2, h3, h4, h5, h6 {
            color: #f4f4f5 !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em !important;
        }
        h1 { font-size: 1.875rem !important; margin-bottom: 0.25rem !important; }
        h2 { font-size: 1.5rem !important; margin-top: 1.5rem !important; }
        h3 { font-size: 1.25rem !important; margin-top: 1.25rem !important; }
        h4 { font-size: 1rem !important; font-weight: 600 !important; }

        /* Muted captions */
        .stCaption, [data-testid="stCaptionContainer"] {
            color: #a1a1aa !important;
            font-size: 0.875rem !important;
        }

        /* Shadcn Cards for Metrics */
        div[data-testid="stMetric"] {
            background-color: #18181b !important;
            border: 1px solid #27272a !important;
            border-radius: 8px !important;
            padding: 1rem 1.25rem !important;
            box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.2) !important;
        }
        div[data-testid="stMetric"] label {
            font-size: 0.8125rem !important;
            font-weight: 500 !important;
            color: #a1a1aa !important;
            text-transform: none !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            font-size: 1.5rem !important;
            font-weight: 700 !important;
            color: #fafafa !important;
            letter-spacing: -0.02em !important;
        }

        /* Inputs & Textareas */
        input[type="text"], input[type="password"], textarea {
            background-color: #18181b !important;
            border: 1px solid #27272a !important;
            border-radius: 6px !important;
            color: #f4f4f5 !important;
            font-size: 0.875rem !important;
            padding: 0.5rem 0.75rem !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
        }
        input[type="text"]:focus, input[type="password"]:focus, textarea:focus {
            border-color: #71717a !important;
            box-shadow: 0 0 0 1px #71717a !important;
            outline: none !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #18181b !important;
            border: 1px solid #27272a !important;
            border-radius: 6px !important;
            color: #f4f4f5 !important;
        }

        /* Buttons: Shadcn clean styling */
        button[kind="primary"], button[data-testid="baseButton-primary"] {
            background-color: #fafafa !important;
            color: #18181b !important;
            border: 1px solid #fafafa !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
            font-size: 0.875rem !important;
            padding: 0.5rem 1rem !important;
            transition: all 0.15s ease !important;
        }
        button[kind="primary"]:hover, button[data-testid="baseButton-primary"]:hover {
            background-color: #e4e4e7 !important;
            color: #18181b !important;
            border-color: #e4e4e7 !important;
        }
        button[kind="secondary"], button[data-testid="baseButton-secondary"] {
            background-color: #18181b !important;
            color: #f4f4f5 !important;
            border: 1px solid #27272a !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
            font-size: 0.875rem !important;
            padding: 0.5rem 1rem !important;
            transition: all 0.15s ease !important;
        }
        button[kind="secondary"]:hover, button[data-testid="baseButton-secondary"]:hover {
            background-color: #27272a !important;
            border-color: #3f3f46 !important;
        }

        /* Tabs: Shadcn minimalist border design */
        div[data-baseweb="tab-list"] {
            background-color: transparent !important;
            border-bottom: 1px solid #27272a !important;
            gap: 1.5rem !important;
            padding-bottom: 0px !important;
        }
        button[data-baseweb="tab"] {
            font-size: 0.9375rem !important;
            font-weight: 500 !important;
            color: #71717a !important;
            background-color: transparent !important;
            border: none !important;
            padding: 0.5rem 0 !important;
            border-bottom: 2px solid transparent !important;
            transition: color 0.15s ease !important;
        }
        button[data-baseweb="tab"]:hover {
            color: #f4f4f5 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #f4f4f5 !important;
            border-bottom: 2px solid #f4f4f5 !important;
            background-color: transparent !important;
        }

        /* Dividers */
        hr {
            border: 0 !important;
            border-top: 1px solid #27272a !important;
            margin: 1.5rem 0 !important;
        }

        /* Expanders: Shadcn Collapsible Card Style */
        div[data-testid="stExpander"] {
            background-color: #18181b !important;
            border: 1px solid #27272a !important;
            border-radius: 8px !important;
            margin-bottom: 0.75rem !important;
        }
        div[data-testid="stExpander"] details summary {
            font-size: 0.875rem !important;
            font-weight: 500 !important;
            color: #f4f4f5 !important;
        }

        /* Alert notifications: clean minimal border */
        div[data-testid="stAlert"] {
            background-color: #18181b !important;
            border: 1px solid #27272a !important;
            border-radius: 8px !important;
            color: #f4f4f5 !important;
            font-size: 0.875rem !important;
        }

        /* Data tables: keep overflow visible so fullscreen/search/download toolbar is never clipped */
        div[data-testid="stDataFrame"] {
            border: 1px solid #27272a !important;
            border-radius: 8px !important;
            overflow: visible !important;
        }
        [data-testid="stElementToolbar"] {
            z-index: 100 !important;
            background-color: #18181b !important;
            border: 1px solid #27272a !important;
            border-radius: 6px !important;
        }
        div[data-testid="stDataFrame"] [data-testid="stElementToolbar"] {
            opacity: 1 !important;
            visibility: visible !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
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
    classified_correctly: int | bool = 1,
    wrong_classification_reason: str = "",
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
    elif chosen_mode in ("hybrid", "auto"):
        ai_results = analyze_feedback_multimode(cleaned, mode=chosen_mode, api_key=api_key, endpoint=endpoint)
    else:
        ai_results = analyze_feedback(cleaned)
        if isinstance(ai_results, dict) and "error" not in ai_results:
            ai_results.setdefault("engine", "llm")

    if "error" in ai_results:
        prefix = "JEV analysis" if chosen_mode == "jev" else "Local LLM analysis"
        raise ValueError(f"{prefix} failed: {ai_results['error']}")

    if confirmed_aspect:
        from src.llm_engine import parse_aspect_list
        parsed_asps = parse_aspect_list(confirmed_aspect)
        ai_results["aspect"] = parsed_asps[0]
        ai_results["aspects"] = parsed_asps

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
        classified_correctly=classified_correctly,
        wrong_classification_reason=wrong_classification_reason,
        engine=chosen_mode,
    )
    return row_id, language, ai_results


def _render_student_tab() -> None:
    """Render Student Ticket Intake form with 200-word limit and clarification workflow."""
    st.subheader("Student Portal: Raise a Campus Ticket")
    st.write(
        "Enter your student details and describe your issue (up to 200 words). "
        "The system analyzes the query and generates targeted follow-up questions for accurate department routing."
    )

    # Step 1: Student Information
    st.markdown("#### 1. Student Details")
    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        student_name = st.text_input("Full Name*", key="student_name_input", placeholder="e.g. Rahul Sharma")
    with s_col2:
        student_roll = st.text_input("Roll / Registration Number*", key="student_roll_input", placeholder="e.g. RA2411003010123")
    with s_col3:
        student_dept = st.selectbox(
            "Department*",
            options=CAMPUS_DEPARTMENTS,
            key="student_dept_input",
        )

    # Step 2: Problem Query (Max 200 words)
    st.markdown("#### 2. Grievance Description")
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
        st.error(f"Query exceeds the 200-word limit ({word_count} / 200 words). Please shorten your description to proceed.")
    else:
        st.caption(f"Word count: **{word_count}** / 200 words")

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        analyze_clicked = st.button(
            "Analyze Query",
            key="submit_feedback_btn",
            type="primary",
            use_container_width=True,
            disabled=exceeds_limit,
        )
    with col_btn2:
        if st.button("Reset Form", key="reset_form_btn", use_container_width=True):
            st.session_state.pop("ticket_draft", None)
            st.session_state.pop("ticket_submitted", None)
            st.rerun()

    if analyze_clicked:
        clean_query = user_text.strip()
        if not clean_query:
            st.warning("Please enter some feedback text before submitting.")
            return

        res_name = student_name.strip() if student_name and student_name.strip() else "Student"
        res_roll = student_roll.strip() if student_roll and student_roll.strip() else "N/A"

        # Pre-validate query for Keystroke Gibberish & Out-of-Domain noise
        validation = validate_feedback_query(clean_query)
        if not validation["is_valid"]:
            st.session_state.pop("ticket_draft", None)
            err_type = validation.get("error_type")
            err_msg = validation.get("message", "Invalid input.")
            if err_type == "GIBBERISH":
                st.error(
                    f"**Unintelligible Input / Keystroke Noise Detected**\n\n"
                    f"{err_msg}\n\n"
                    "Please describe your issue using meaningful words in English, Hindi, Tamil, Hinglish, or Tanglish."
                )
            elif err_type == "OUT_OF_DOMAIN":
                st.warning(
                    f"**Off-Topic / Non-Campus Query Detected**\n\n"
                    f"{err_msg}\n\n"
                    "This portal is reserved for campus grievances and queries "
                    "(e.g., Hostel, Academics, Mess/Food, Wi-Fi & IT, Electrical & Plumbing, Faculty, Transport, Admin & Fees, Classroom). "
                    "Please submit an issue related to college or campus facilities."
                )
            else:
                st.error(err_msg)
            return

        with st.spinner("Analyzing query and preparing contextual questions..."):
            try:
                api_key = st.session_state.get("jev_api_key") or os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY")
                endpoint = st.session_state.get("jev_endpoint") or os.getenv("JEV_ENDPOINT") or DEFAULT_OPENCODE_ENDPOINT

                # Unified Hybrid Pipeline: k-NN semantic memory + Multimode AI + Keyword anchoring
                ai_results = predict_hybrid_pipeline(
                    clean_query,
                    api_key=api_key,
                    endpoint=endpoint,
                )
                if not isinstance(ai_results, dict) or "error" in ai_results:
                    err_type = ai_results.get("error_type") if isinstance(ai_results, dict) else None
                    err_msg = ai_results.get("error", "Unknown error") if isinstance(ai_results, dict) else "Failed"
                    if err_type == "GIBBERISH":
                        st.error(f"**Unintelligible Input**: {err_msg}")
                    elif err_type == "OUT_OF_DOMAIN":
                        st.warning(f"**Off-Topic / Non-Campus Query**: {err_msg}")
                    else:
                        st.error(f"Analysis failed: {err_msg}")
                    return

                st.session_state["ticket_draft"] = {
                    "name": res_name,
                    "roll_number": res_roll,
                    "department": student_dept,
                    "raw_text": clean_query,
                    "analysis": ai_results,
                    "predicted_aspect": ai_results.get("aspect", "Infrastructure"),
                    "mode": "hybrid",
                }
                st.session_state.pop("ticket_submitted", None)
                st.rerun()
            except Exception as exc:
                st.error(f"Analysis error: {exc}")
                return

    # Step 2: Interactive Clarification Questions Form
    draft = st.session_state.get("ticket_draft")
    if draft:
        st.divider()
        st.markdown("### Step 2: Confirm Aspect & Answer Follow-up Questions")
        pred_aspect = draft["predicted_aspect"]
        pred_aspects_display = ", ".join(draft["analysis"].get("aspects") or [pred_aspect])

        # Render Shadcn badges for clean, modern categorization
        ui.badges(
            items=[
                {"text": f"Aspect: {pred_aspects_display}", "variant": "default"},
                {"text": f"Sentiment: {draft['analysis'].get('sentiment')}", "variant": "secondary"},
                {"text": f"Urgency: {draft['analysis'].get('urgency')}", "variant": "outline"},
            ],
            key="ticket_pred_badges",
        )
        st.caption(
            f"Initial Prediction: Aspect(s) = **{pred_aspects_display}** | "
            f"Sentiment = **{draft['analysis'].get('sentiment')}** | "
            f"Urgency = **{draft['analysis'].get('urgency')}**"
        )

        with st.container():
            aspect_idx = ASPECTS.index(pred_aspect) if pred_aspect in ASPECTS else 0
            confirmed_aspect = st.selectbox(
                "1. Confirm Primary Aspect (AI Predicted — edit dropdown if incorrect)*",
                options=ASPECTS,
                index=aspect_idx,
                key="confirmed_aspect_selectbox",
                help="Establishing the exact aspect ensures accurate search indexing and department routing.",
            )

            # Optional multi-aspect selection (up to 2 additional aspects for max 3 total)
            pred_aspects_list = draft["analysis"].get("aspects") or [pred_aspect]
            sec_defaults = [a for a in pred_aspects_list if a != confirmed_aspect and a in ASPECTS][:2]
            confirmed_secondary = st.multiselect(
                "Additional Related Aspects (optional, max 2):",
                options=[a for a in ASPECTS if a != confirmed_aspect],
                default=sec_defaults,
                max_selections=2,
                key="confirmed_secondary_aspects",
                help="Select additional aspects if this complaint touches multiple domains (e.g., Hostel + Wi-Fi).",
            )
            all_confirmed_aspects = [confirmed_aspect] + [a for a in confirmed_secondary if a != confirmed_aspect]

            student_department = draft.get("department")
            followup_questions = get_aspect_followup_questions(confirmed_aspect, department=student_department)
            st.markdown(f"**Specific details for `{confirmed_aspect}`:**")

            answers: dict[str, Any] = {}
            for q in followup_questions:
                q_key = f"form_q_{confirmed_aspect}_{q['key']}"
                if q["type"] == "select":
                    opts = list(q.get("options", []))
                    # Ensure subjects are given strictly in the dropdown of the respective department alone
                    if q.get("key") == "subject_name":
                        selected_faculty_dept = st.session_state.get(f"form_q_{confirmed_aspect}_faculty_dept")
                        active_dept = (
                            selected_faculty_dept
                            if (selected_faculty_dept and selected_faculty_dept in DEPARTMENT_SUBJECTS)
                            else student_department
                        )
                        dept_subjects = get_subjects_for_department(active_dept)
                        opts = [*dept_subjects, "N/A - Not Subject Specific / General"]
                        if q_key in st.session_state and st.session_state[q_key] not in opts:
                            st.session_state.pop(q_key, None)
                    elif q.get("key") == "course_affected":
                        dept_subjects = get_subjects_for_department(student_department)
                        opts = [*dept_subjects, "N/A - Not Course Specific / General Academic Issue"]
                        if q_key in st.session_state and st.session_state[q_key] not in opts:
                            st.session_state.pop(q_key, None)

                    val = st.selectbox(f"{q['label']}", options=opts, key=q_key)
                else:
                    val = st.text_input(f"{q['label']} (or N/A)", placeholder=q.get("placeholder", "N/A if not applicable"), key=q_key)
                answers[q["label"]] = val.strip() if (val and str(val).strip()) else "N/A"

            submit_final = st.button("Submit Final Ticket", key="submit_final_ticket_btn", type="primary", use_container_width=True)

        if submit_final:
            with st.spinner("Submitting ticket and indexing for administrative search..."):
                try:
                    api_key = st.session_state.get("jev_api_key") or os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY")
                    endpoint = st.session_state.get("jev_endpoint") or os.getenv("JEV_ENDPOINT") or DEFAULT_OPENCODE_ENDPOINT

                    # Audit classification: check if student modified aspect from initial prediction
                    pred_asps = draft["analysis"].get("aspects") or [draft["predicted_aspect"]]
                    classified_correctly, wrong_classification_reason = audit_classification(
                        draft["raw_text"],
                        pred_asps,
                        all_confirmed_aspects,
                        details=answers,
                    )

                    row_id, lang, final_results = process_feedback_submission(
                        draft["raw_text"],
                        name=draft["name"],
                        roll_number=draft["roll_number"],
                        department=draft["department"],
                        confirmed_aspect=all_confirmed_aspects,
                        details=answers,
                        mode=draft["mode"],
                        api_key=api_key,
                        endpoint=endpoint,
                        classified_correctly=classified_correctly,
                        wrong_classification_reason=wrong_classification_reason,
                    )
                    st.session_state["ticket_submitted"] = {
                        "ticket_id": row_id,
                        "name": draft["name"],
                        "roll_number": draft["roll_number"],
                        "department": draft["department"],
                        "aspect": ", ".join(final_results.get("aspects") or [confirmed_aspect]),
                        "urgency": final_results.get("urgency"),
                        "theme": final_results.get("theme"),
                        "engine": draft["mode"].upper(),
                        "details": answers,
                        "language": lang,
                        "classified_correctly": bool(classified_correctly),
                        "wrong_classification_reason": wrong_classification_reason,
                    }
                    st.session_state.pop("ticket_draft", None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Submission failed: {exc}")

    # Success Receipt Display
    receipt = st.session_state.get("ticket_submitted")
    if receipt:
        st.success(f"Ticket #{receipt['ticket_id']} registered successfully. (Language: `{receipt.get('language')}`)")
        if not receipt.get("classified_correctly", True):
            st.warning(
                f"Aspect Misclassification Logged: Category updated to **`{receipt.get('aspect')}`**.\n\n"
                f"Audit Note: {receipt.get('wrong_classification_reason')}"
            )
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Student", receipt["name"])
        r2.metric("Confirmed Aspect", receipt["aspect"])
        r3.metric("Urgency", receipt["urgency"])
        r4.metric("Engine", receipt["engine"])
        st.info(f"Actionable Theme: {receipt.get('theme', '')}")
        with st.expander("View Submitted Questionnaire Details", expanded=True):
            st.json(receipt["details"])


def _render_single_eval_report(report: dict[str, Any]) -> None:
    """Render metrics, language disparity alert, F1 score table, and charts for a single engine evaluation."""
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
            f"`{sent_m['worst_language']}` ({sent_m['language_breakdown'].get(sent_m['worst_language'], 0.0):.2f}) "
            f"vs `{sent_m['best_language']}` ({sent_m['language_breakdown'].get(sent_m['best_language'], 0.0):.2f})."
        )
    else:
        st.success("Balanced performance across evaluated languages (language gap <= 0.15).")

    lang_display_names = {
        "en": "English (en)",
        "hi": "Hindi (hi - Devanagari script)",
        "ta": "Tamil (ta - Tamil script)",
        "he": "Hinglish (he - Romanized Hindi)",
        "te": "Tanglish (te - Romanized Tamil)",
    }
    all_eval_langs = sorted(list(set(sent_m.get("language_breakdown", {}).keys()).union(asp_m.get("language_breakdown", {}).keys())))
    lang_rows = []
    for l_code in all_eval_langs:
        s_val = float(sent_m.get("language_breakdown", {}).get(l_code, 0.0))
        a_val = float(asp_m.get("language_breakdown", {}).get(l_code, 0.0))
        lang_rows.append({
            "Language / Script": lang_display_names.get(l_code, f"`{l_code}`"),
            "Aspect F1": f"{a_val:.2f}",
            "Sentiment F1": f"{s_val:.2f}",
            "Composite F1": f"{(a_val + s_val) / 2:.2f}",
            "Processing Note": "Native Dravidian script tokenization" if l_code == "ta" else ("Devanagari Indic script tokenization" if l_code == "hi" else ("Colloquial Romanized dialect" if l_code in ("he", "te") else "Standard English syntax")),
        })

    if lang_rows:
        st.markdown("#### Cross-Language Performance & F1 Score Breakdown")
        st.caption("Demonstrating how the model processes each language and dialect format differently:")
        st.dataframe(pd.DataFrame(lang_rows), use_container_width=True, hide_index=True)

    st.markdown("**Per-Language Macro F1 Visualization**")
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

    misc = report.get("misclassifications", [])
    if misc:
        with st.expander(f"Error Analysis: Misclassifications ({len(misc)} sample{'s' if len(misc) != 1 else ''})", expanded=False):
            st.caption("Detailed view of benchmark instances where model predictions deviated from human ground truth:")
            st.dataframe(pd.DataFrame(misc), use_container_width=True, hide_index=True)

    with st.expander("Responsible-Use Guide & Fairness Protocol", expanded=False):
        st.markdown(
            """
            **Ethical Guidelines for Campus Administrators:**
            - **Human-in-the-Loop Requirement**: Never base disciplinary, grading, or resource-allocation actions solely on automated classifications.
            - **Language Parity Threshold**: If the performance gap between any two languages exceeds **15% (0.15)**, administrators must prioritize human review for tickets from the lower-scoring language to prevent linguistic bias.
            - **Privacy First**: Raw queries are processed locally without third-party data tracking. Retain student identities only when strictly necessary for grievance redressal.
            - **Grievance Context**: Intense student wording (e.g. *worst*, *kharab*, *kevalam*, *slow*) represents emotional grievance rather than toxic abuse; verify context before moderation.
            """
        )


def _render_admin_tab() -> None:
    """Render Admin Dashboard visualizations, semantic search, verification, and bias metrics."""
    st.subheader("Admin Dashboard")

    records = get_all_feedback()
    df = pd.DataFrame(records) if records else pd.DataFrame()

    # Optional Cloud Configuration
    with st.expander("Cloud API Configuration (Optional)", expanded=False):
        st.caption("Configure optional cloud routing endpoints and credentials.")
        load_dotenv()
        cfg_c1, cfg_c2 = st.columns(2)
        with cfg_c1:
            env_key = os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY") or ""
            jev_key = st.text_input(
                "Override JEV API Key (Optional):",
                value="",
                type="password",
                key="admin_jev_api_key_input",
                placeholder="Configured in .env" if env_key else "Enter API key",
                help="OpenCode / TypeSafe AI API key.",
            )
            if jev_key and jev_key.strip():
                st.session_state["jev_api_key"] = jev_key.strip()
            elif env_key:
                st.session_state["jev_api_key"] = env_key.strip()
        with cfg_c2:
            endpoint_choice = st.selectbox(
                "API Endpoint:",
                options=[
                    DEFAULT_OPENCODE_ENDPOINT,
                    DEFAULT_JEV_ENDPOINT,
                    "Custom",
                ],
                index=0,
                key="admin_jev_endpoint_select",
            )
            if endpoint_choice == "Custom":
                custom_endpoint = st.text_input(
                    "Custom Endpoint URL:",
                    value=st.session_state.get("jev_endpoint") or DEFAULT_OPENCODE_ENDPOINT,
                    key="admin_custom_jev_endpoint",
                )
                st.session_state["jev_endpoint"] = custom_endpoint
            else:
                st.session_state["jev_endpoint"] = endpoint_choice

    # 1. KPI Overview & Charts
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
            st.markdown("**Feedback by Aspect (Multi-Aspect Distribution)**")
            aspect_series = df["aspect"].apply(lambda x: list(x) if isinstance(x, (list, tuple)) else [str(x)]).explode()
            st.bar_chart(aspect_series.value_counts())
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
        table_cols.extend(["aspect", "urgency", "sentiment", "theme", "human_verified"])
        if "classified_correctly" in df.columns:
            table_cols.append("classified_correctly")
        if "wrong_classification_reason" in df.columns:
            table_cols.append("wrong_classification_reason")
        table_cols.append("raw_text")
        display_df = df[table_cols].copy()
        if "aspect" in display_df.columns:
            display_df["aspect"] = display_df["aspect"].apply(
                lambda x: ", ".join(x) if isinstance(x, (list, tuple)) else str(x)
            )
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("View Ticket Questionnaire Details"):
            ticket_sel = st.selectbox(
                "Select Ticket ID to view full student responses:",
                options=df["id"].tolist(),
                key="view_ticket_detail_id",
            )
            t_row = df[df["id"] == ticket_sel].iloc[0]
            aspect_str = ", ".join(t_row["aspect"]) if isinstance(t_row.get("aspect"), (list, tuple)) else str(t_row.get("aspect", "N/A"))
            st.markdown(
                f"**Ticket #{ticket_sel}** — "
                f"**{t_row.get('name', 'Anonymous')}** (`{t_row.get('roll_number', 'N/A')}`) | "
                f"Dept: `{t_row.get('department', 'N/A')}` | "
                f"Aspect(s): `{aspect_str}`"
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
            db_misclassified = not bool(current_row.get("classified_correctly", True))
            misclass_reason = str(current_row.get("wrong_classification_reason") or "")

            st.markdown(
                f"**Ticket #{selected_id}** — "
                f"**{current_row.get('name', 'Anonymous')}** (`{current_row.get('roll_number', 'N/A')}`) | "
                f"Dept: `{current_row.get('department', 'N/A')}` | "
                f"Language: `{current_row.get('language', 'Unknown')}`"
            )
            st.info(f"Student Query: \"{current_row.get('raw_text', '')}\"")

            curr_sent_idx = SENTIMENTS.index(current_row["sentiment"]) if current_row["sentiment"] in SENTIMENTS else 0
            curr_asp_val = current_row["aspect"][0] if isinstance(current_row.get("aspect"), (list, tuple)) and current_row["aspect"] else current_row.get("aspect")
            curr_asp_idx = ASPECTS.index(curr_asp_val) if curr_asp_val in ASPECTS else 0
            curr_urg_idx = URGENCY_LEVELS.index(current_row["urgency"]) if current_row["urgency"] in URGENCY_LEVELS else 0

            # Reset widget state keys whenever a different ticket ID is selected to ensure clean DB defaults
            last_id_key = "_last_human_verify_selected_id"
            if st.session_state.get(last_id_key) != selected_id:
                st.session_state[last_id_key] = selected_id
                for k in (f"verify_sentiment_{selected_id}", f"verify_aspect_{selected_id}", f"verify_urgency_{selected_id}"):
                    st.session_state.pop(k, None)

            v_col1, v_col2, v_col3 = st.columns(3)
            new_sentiment = v_col1.selectbox(
                "Sentiment",
                options=SENTIMENTS,
                index=curr_sent_idx,
                key=f"verify_sentiment_{selected_id}",
            )
            new_aspect = v_col2.selectbox(
                "Primary Aspect",
                options=ASPECTS,
                index=curr_asp_idx,
                key=f"verify_aspect_{selected_id}",
            )
            new_urgency = v_col3.selectbox(
                "Urgency",
                options=URGENCY_LEVELS,
                index=curr_urg_idx,
                key=f"verify_urgency_{selected_id}",
            )

            existing_asps = list(current_row["aspect"]) if isinstance(current_row.get("aspect"), (list, tuple)) else parse_aspect_list(current_row.get("aspects") or current_row.get("aspect"))
            sec_admin_defaults = [a for a in existing_asps if a != new_aspect][:2]
            new_secondary = st.multiselect(
                "Additional Aspects (optional, max 2):",
                options=[a for a in ASPECTS if a != new_aspect],
                default=sec_admin_defaults,
                max_selections=2,
                key=f"verify_secondary_aspects_{selected_id}",
            )
            verified_aspects_all = [new_aspect] + [a for a in new_secondary if a != new_aspect]

            # Live consistency check: flag if selected primary aspect contradicts explicit query keywords
            explicit_expected = detect_explicit_keyword_aspects(str(current_row.get("raw_text", "")))
            live_mismatch = bool(explicit_expected) and (new_aspect not in explicit_expected)
            effective_reason = misclass_reason
            if live_mismatch:
                expected_str = ", ".join(explicit_expected)
                live_msg = (
                    f"Selected Primary Aspect '{new_aspect}' does not match explicit campus context "
                    f"detected in the student query (expected: {expected_str})."
                )
                effective_reason = f"{misclass_reason} | {live_msg}".strip(" |") if misclass_reason else live_msg

            is_misclassified = db_misclassified or live_mismatch
            if is_misclassified:
                st.warning(
                    f"**Misclassification Alert**: This ticket has a flagged aspect classification mismatch.\n\n"
                    f"**Reason**: {effective_reason}"
                )
                ack_misclass = st.checkbox(
                    "I acknowledge this ticket was flagged as misclassified and confirm approval.",
                    key=f"ack_misclass_{selected_id}",
                )
            else:
                ack_misclass = True

            if not ack_misclass:
                st.info("Please check the acknowledgment box above (or correct the Primary Aspect) to approve this flagged ticket.")

            v_btn_col1, v_btn_col2 = st.columns([1, 1])
            with v_btn_col1:
                if st.button("Verify & Save", key="verify_feedback_btn", disabled=not ack_misclass):
                    final_classified_ok = 0 if live_mismatch else 1
                    ok = mark_feedback_verified(
                        int(selected_id),
                        verified=True,
                        sentiment=new_sentiment,
                        aspect=verified_aspects_all,
                        urgency=new_urgency,
                        classified_correctly=final_classified_ok,
                        wrong_classification_reason=effective_reason if live_mismatch else misclass_reason,
                    )
                    if ok:
                        st.success(f"Record #{selected_id} verified and synced.")
                        st.rerun()
                    else:
                        st.error(f"Record #{selected_id} not found.")

            with v_btn_col2:
                if st.button("Delete Record", key="delete_feedback_btn", help=f"Permanently remove Ticket #{selected_id} from SQLite, ChromaDB, and FAISS."):
                    deleted = delete_feedback_record(int(selected_id))
                    if deleted:
                        st.success(f"Record #{selected_id} deleted permanently.")
                        st.rerun()
                    else:
                        st.error(f"Record #{selected_id} not found.")

    st.divider()

    # 2. Cross-Language Semantic Search (Powered by FAISS)
    st.markdown("### Cross-Language Semantic Search")
    st.caption("Vector similarity search across English, Hindi, Tamil, Hinglish, and Tanglish.")
    search_col1, search_col2, search_col3 = st.columns([2, 1, 1])
    search_query = search_col1.text_input(
        "Search in any language (English, Hindi, Tamil, Hinglish, Tanglish):",
        placeholder="e.g., good food / bad food / sapadu nalla ille / khana acha nhi",
        key="semantic_search_query",
    )
    aspect_filter = search_col2.selectbox(
        "Aspect Filter",
        options=("All", *ASPECTS),
        key="semantic_aspect_filter",
    )
    sentiment_filter = search_col3.selectbox(
        "Sentiment Filter",
        options=("All", "Positive", "Negative", "Neutral"),
        key="semantic_sentiment_filter",
        help="Filter by sentiment or leave as 'All' for automatic polarity matching.",
    )

    if st.button("Search", key="semantic_search_btn"):
        if not search_query or not search_query.strip():
            st.warning("Enter a search query first.")
        else:
            with st.spinner("Searching FAISS vector index across languages..."):
                query_vec = get_embedding(search_query.strip())
                target_aspect = None if aspect_filter == "All" else aspect_filter
                target_sentiment = None if sentiment_filter == "All" else sentiment_filter
                matches = search_feedback_faiss(
                    query_vec,
                    n_results=20,
                    aspect=target_aspect,
                    sentiment=target_sentiment,
                    query_text=search_query.strip(),
                    sort_by="similarity",
                )
            if not matches:
                st.info("No matching feedback found in the vector database.")
            else:
                st.write(f"Found **{len(matches)}** matching records (highest match percentage first):")
                for match in matches:
                    meta = match.get("metadata", {})
                    similarity = match.get("similarity")
                    sim_pct = f"{similarity * 100:.1f}%" if similarity is not None else "N/A"
                    verified_badge = "Verified" if meta.get("human_verified") else "AI Predicted"
                    engine_badge = "JEV" if meta.get("engine") == "jev" else "LLM"
                    theme_str = f" | Theme: *{meta.get('theme')}*" if meta.get("theme") else ""
                    name_info = f" | Student: **{meta.get('name')}** ({meta.get('roll_number')})" if meta.get("name") else ""
                    dept_info = f" | Dept: `{meta.get('department')}`" if meta.get("department") else ""
                    raw_asp = meta.get("aspect", "N/A")
                    aspect_display = ", ".join(raw_asp) if isinstance(raw_asp, (list, tuple)) else str(raw_asp)
                    st.markdown(
                        f"**Ticket / Token #{match['id']}** — **Match: `{sim_pct}`** | "
                        f"Language: `{meta.get('language')}` | "
                        f"Engine: `{engine_badge}`{name_info}{dept_info} | "
                        f"Aspect(s): `{aspect_display}` | "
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
    st.caption("Benchmark the unified Hybrid Decision Engine across English, Hindi, Tamil, Hinglish, and Tanglish.")

    eval_c1, eval_c2 = st.columns(2)
    with eval_c1:
        st.info("**Centralized Hybrid Workflow**: Evaluates the identical production pipeline used during student ingestion — unifying cross-lingual k-NN vector memory, multi-aspect detection, and keyword anchoring.")
    with eval_c2:
        include_db = st.checkbox(
            "Include Live Human-Verified DB Records",
            value=False,
            key="eval_include_db_verified",
            help="Merges verified records from SQLite with the base benchmark dataset so k-NN evaluates against live campus corrections.",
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
            value=min(25, total_dataset_rows),
            key="eval_sample_limit",
            help="Evaluates a balanced multilingual sample across English, Hindi, Tamil, Hinglish, and Tanglish.",
        )
    with slider_col2:
        base_count = len(load_labelled_dataset())
        st.caption(f"Total available: **{total_dataset_rows} samples**\n(Base: {base_count} | DB Verified: {total_dataset_rows - base_count})")

    cache_info = load_eval_cache()
    if cache_info:
        st.caption(f"Local prediction cache: **{len(cache_info)}** pre-computed result(s).")
        if st.button("Clear Prediction Cache", key="clear_cache_btn"):
            clear_eval_cache()
            st.success("Evaluation cache cleared.")
            st.rerun()

    if st.button("Run Benchmark Evaluation", key="run_eval_btn", type="primary"):
        with st.spinner("Evaluating models across multilingual benchmark..."):
            try:
                api_key = st.session_state.get("jev_api_key") or os.getenv("JEV_API_KEY") or os.getenv("OPENCODE_API_KEY")
                endpoint = st.session_state.get("jev_endpoint") or os.getenv("JEV_ENDPOINT") or DEFAULT_OPENCODE_ENDPOINT

                report = evaluate_engine(
                    combined_dataset,
                    engine="hybrid",
                    use_cache=use_cache,
                    api_key=api_key,
                    endpoint=endpoint,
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
            st.markdown("#### Head-to-Head Comparison: LLM vs JEV")

            sent_c = comp["sentiment_f1"]
            asp_c = comp["aspect_f1"]
            lat_c = comp["latency"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Sentiment F1 (LLM -> JEV)",
                f"{sent_c['llm']:.2f} -> {sent_c['jev']:.2f}",
                delta=f"{sent_c['delta']:+.2f}",
            )
            c2.metric(
                "Aspect F1 (LLM -> JEV)",
                f"{asp_c['llm']:.2f} -> {asp_c['jev']:.2f}",
                delta=f"{asp_c['delta']:+.2f}",
            )
            if "urgency_f1" in comp:
                urg_c = comp["urgency_f1"]
                c3.metric(
                    "Urgency F1 (LLM -> JEV)",
                    f"{urg_c['llm']:.2f} -> {urg_c['jev']:.2f}",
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

            llm_tab, jev_tab = st.tabs(["LLM Breakdown", "JEV Breakdown"])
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
        page_icon=None,
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    _inject_shadcn_css()

    with closing(init_relational_db()):
        pass

    st.title("Multilingual Campus Feedback Analyzer")
    st.caption("Privacy-first feedback classification, semantic search, and fairness auditing.")

    tab1, tab2 = st.tabs(["Student Input", "Admin Dashboard"])
    with tab1:
        _render_student_tab()
    with tab2:
        _render_admin_tab()


if __name__ == "__main__":
    main()
