"""Tests for Module 1: Local LLM Engine."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import ollama
import pytest

from src.llm_engine import (
    ASPECTS,
    CAMPUS_HOSTELS,
    FeedbackAnalysis,
    OCCURRENCE_TIMEFRAME_OPTIONS,
    SENTIMENTS,
    URGENCY_LEVELS,
    analyze_feedback,
    anchor_aspect_by_keywords,
    get_aspect_followup_questions,
    parse_aspect_list,
    refine_sentiment_by_linguistic_cues,
)


def _ollama_is_ready(model: str, host: str) -> bool:
    """Return True if a local Ollama server is reachable and has the target model."""
    try:
        client = ollama.Client(host=host)
        models_response = client.list()
        available = [m.model for m in getattr(models_response, "models", [])]
        return any(name == model or name.startswith(f"{model}:") for name in available)
    except Exception:
        return False


def test_analyze_feedback_valid_english():
    mock_client = MagicMock()
    mock_client.chat.return_value = {
        "message": {
            "content": (
                '{"sentiment": "Negative", "aspect": "Hostel", '
                '"urgency": "High", "theme": "Restore hostel Wi-Fi quickly"}'
            )
        }
    }

    result = analyze_feedback(
        "The hostel Wi-Fi has been down for three days.",
        client=mock_client,
    )

    assert result == {
        "sentiment": "Negative",
        "aspect": "Hostel",
        "aspects": ["Hostel"],
        "urgency": "High",
        "theme": "Restore hostel Wi-Fi quickly",
    }
    mock_client.chat.assert_called_once()
    call_kwargs = mock_client.chat.call_args.kwargs
    assert call_kwargs["format"] == FeedbackAnalysis.model_json_schema()
    assert call_kwargs["options"] == {"temperature": 0.1}


def test_analyze_feedback_normalizes_casing_and_fences():
    mock_client = MagicMock()
    mock_client.chat.return_value = {
        "message": {
            "content": (
                "```json\n"
                '{"sentiment": "positive", "aspect": "academics", '
                '"urgency": "low", "theme": "  Praise   engaging   lectures  "}\n'
                "```"
            )
        }
    }

    result = analyze_feedback("The new data structures lectures are super clear!", client=mock_client)

    assert result == {
        "sentiment": "Positive",
        "aspect": "Academics",
        "aspects": ["Academics"],
        "urgency": "Low",
        "theme": "Praise engaging lectures",
    }


def test_analyze_feedback_supports_sdk_response_object():
    mock_client = MagicMock()
    mock_client.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(
            content=(
                '{"sentiment": "Neutral", "aspect": "Admin & Accounts", '
                '"urgency": "Medium", "theme": "Clarify exam registration deadline"}'
            )
        )
    )

    result = analyze_feedback("When does exam registration close?", client=mock_client)

    assert result == {
        "sentiment": "Neutral",
        "aspect": "Admin & Accounts",
        "aspects": ["Admin & Accounts"],
        "urgency": "Medium",
        "theme": "Clarify exam registration deadline",
    }


def test_analyze_feedback_supports_multi_aspect_array():
    mock_client = MagicMock()
    mock_client.chat.return_value = {
        "message": {
            "content": (
                '{"sentiment": "Positive", "aspects": ["Faculty", "Academics"], '
                '"urgency": "Low", "theme": "Appreciate clear teaching"}'
            )
        }
    }

    result = analyze_feedback("Professor teaches very clearly.", client=mock_client)

    assert result["aspect"] == "Faculty"
    assert result["aspects"] == ["Faculty", "Academics"]
    assert result["sentiment"] == "Positive"


def test_analyze_feedback_reads_env_config(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")

    mock_client_instance = MagicMock()
    mock_client_instance.chat.return_value = {
        "message": {
            "content": (
                '{"sentiment": "Negative", "aspect": "Food", '
                '"urgency": "High", "theme": "Improve mess food hygiene"}'
            )
        }
    }
    mock_client_cls = MagicMock(return_value=mock_client_instance)
    monkeypatch.setattr("src.llm_engine.ollama.Client", mock_client_cls)

    result = analyze_feedback("The mess food was stale today.")

    mock_client_cls.assert_called_once_with(host="http://127.0.0.1:11434")
    assert mock_client_instance.chat.call_args.kwargs["model"] == "qwen2.5:1.5b"
    assert result["aspect"] == "Food"


@pytest.mark.parametrize("bad_input", ["", "   \n\t ", None, 123])
def test_analyze_feedback_rejects_empty_or_non_string(bad_input):
    mock_client = MagicMock()

    result = analyze_feedback(bad_input, client=mock_client)

    assert "error" in result
    mock_client.chat.assert_not_called()


def test_analyze_feedback_handles_invalid_json():
    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "not valid json"}}

    result = analyze_feedback("Broken ceiling fan in room 204.", client=mock_client)

    assert "error" in result


def test_analyze_feedback_handles_invalid_enum_value():
    mock_client = MagicMock()
    mock_client.chat.return_value = {
        "message": {
            "content": (
                '{"sentiment": "Furious", "aspect": "Hostel", '
                '"urgency": "High", "theme": "Fix broken water cooler"}'
            )
        }
    }

    result = analyze_feedback("No drinking water in hostel block B.", client=mock_client)

    assert "error" in result


def test_analyze_feedback_handles_client_exception():
    mock_client = MagicMock()
    mock_client.chat.side_effect = ConnectionError("Could not connect to Ollama")

    result = analyze_feedback("Library AC is not working.", client=mock_client)

    assert result == {"error": "Could not connect to Ollama"}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("feedback_text", "expected_sentiment", "allowed_aspects"),
    [
        (
            "The hostel Wi-Fi has been completely down for three days before final exams.",
            "Negative",
            {"Hostel", "Infrastructure", "Internet & IT", "Electrical & Plumbing"},
        ),
        (
            "मेस का खाना बहुत खराब और बासी है, कई छात्र बीमार पड़ गए हैं।",
            "Negative",
            {"Food"},
        ),
        (
            "பேராசிரியர்கள் பாடங்களை மிகவும் தெளிவாகவும் பொறுமையாகவும் கற்பிக்கிறார்கள்.",
            "Positive",
            {"Academics", "Faculty"},
        ),
        (
            "sapadu nalla ille",
            "Negative",
            {"Food"},
        ),
        (
            "khana acha nhi hain",
            "Negative",
            {"Food"},
        ),
        (
            "table odanjuduchu",
            "Negative",
            {"Infrastructure", "Hostel"},
        ),
    ],
)
def test_analyze_feedback_live_multilingual(feedback_text, expected_sentiment, allowed_aspects):
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    force_live = os.getenv("RUN_OLLAMA_INTEGRATION") == "1"

    if not force_live and not _ollama_is_ready(model=model, host=host):
        pytest.skip(
            f"Ollama server with model '{model}' not reachable at {host}; "
            "set RUN_OLLAMA_INTEGRATION=1 to require live execution."
        )

    result = analyze_feedback(feedback_text, model=model, host=host)

    assert "error" not in result, f"Unexpected error from Ollama: {result}"
    assert result["sentiment"] in SENTIMENTS
    assert result["aspect"] in ASPECTS
    assert result["urgency"] in URGENCY_LEVELS
    if feedback_text.isascii():
        assert result["sentiment"] == expected_sentiment
    assert result["aspect"] in allowed_aspects
    assert isinstance(result["theme"], str) and len(result["theme"].split()) >= 2


def test_campus_hostels_dropdown_in_followup_questions():
    expected_hostels = {
        "Paari",
        "Kaari",
        "Oori",
        "Adhiyaman",
        "Agasthiyar",
        "Sannasi A",
        "Began",
        "N Block",
        "Nelson Mandela",
        "Pierre Fauchard",
        "Manoranjitham",
        "Green Pearl",
        "JA Block 2",
        "Kalpana Chawla",
        "Kopperundevi (M Block)",
        "Meenakshi",
        "Sannasi C",
        "Malligai",
        "Thamarai",
        "Mullai",
        "Senbagam",
        "Engineering Staff Quarters (ESQ – A & B)",
        "Dr. B.C. Roy Hostel",
        "Nightingale Hostel",
    }
    assert len(CAMPUS_HOSTELS) == 24
    assert set(CAMPUS_HOSTELS) == expected_hostels

    # Check Hostel aspect follow-up questions
    hostel_qs = get_aspect_followup_questions("Hostel")
    hostel_select = [q for q in hostel_qs if q.get("type") == "select" and "options" in q]
    assert any(set(CAMPUS_HOSTELS).issubset(set(q["options"])) for q in hostel_select)

    # Check Food aspect follow-up questions
    food_qs = get_aspect_followup_questions("Food")
    food_select = [q for q in food_qs if q.get("type") == "select" and "options" in q]
    assert any(set(CAMPUS_HOSTELS).issubset(set(q["options"])) for q in food_select)

    # Check Electrical & Plumbing aspect follow-up questions
    ep_qs = get_aspect_followup_questions("Electrical & Plumbing")
    ep_select = [q for q in ep_qs if q.get("type") == "select" and "options" in q]
    assert any(set(CAMPUS_HOSTELS).issubset(set(q["options"])) for q in ep_select)


def test_occurrence_timeframe_options_in_all_aspects():
    expected_options = [
        "Happened the first time",
        "Today / Just started",
        "From the past 2 days",
        "From the past 5 days",
        "1 week",
        "2 weeks",
        "3 weeks",
        "A month",
        "More than a month",
        "Everyday / Daily recurring",
        "Frequently",
        "Once in a while",
        "Not frequently (but occasionally)",
        "From when semester began",
    ]
    assert OCCURRENCE_TIMEFRAME_OPTIONS == expected_options

    # Verify every one of the 10 aspects contains the timeframe dropdown
    for aspect in ASPECTS:
        qs = get_aspect_followup_questions(aspect)
        assert len(qs) == 5, f"Aspect {aspect} should have exactly 5 follow-up questions"
        timeframe_q = [q for q in qs if q.get("options") == OCCURRENCE_TIMEFRAME_OPTIONS]
        assert len(timeframe_q) >= 1, f"Aspect {aspect} is missing the timeframe dropdown"
        assert timeframe_q[0]["type"] == "select"


def test_campus_departments_and_tailored_subjects():
    from src.llm_engine import (
        CAMPUS_DEPARTMENTS,
        DEPARTMENT_SUBJECTS,
        get_subjects_for_department,
    )
    assert len(CAMPUS_DEPARTMENTS) == 9
    assert "Computer Science & Engineering (CSE)" in CAMPUS_DEPARTMENTS
    assert "Civil Engineering" in CAMPUS_DEPARTMENTS

    # Verify Civil Engineering subjects do not include AI/ML and include Concrete Technology
    civil_subjects = get_subjects_for_department("Civil Engineering")
    assert "Concrete Technology & Cement Chemistry" in civil_subjects
    assert "Machine Learning & Artificial Intelligence" not in civil_subjects

    # Verify CSE subjects do not include Concrete Technology and include Data Structures
    cse_subjects = get_subjects_for_department("Computer Science & Engineering (CSE)")
    assert "Data Structures & Algorithms" in cse_subjects
    assert "Concrete Technology & Cement Chemistry" not in cse_subjects

    # Verify get_aspect_followup_questions injects department-specific subjects for Faculty & Academics
    civil_faculty_qs = get_aspect_followup_questions("Faculty", department="Civil Engineering")
    subj_q = [q for q in civil_faculty_qs if q["key"] == "subject_name"][0]
    assert "Concrete Technology & Cement Chemistry" in subj_q["options"]
    assert "Machine Learning & Artificial Intelligence" not in subj_q["options"]

    cse_acad_qs = get_aspect_followup_questions("Academics", department="Computer Science & Engineering (CSE)")
    course_q = [q for q in cse_acad_qs if q["key"] == "course_affected"][0]
    assert "Data Structures & Algorithms" in course_q["options"]
    assert "Concrete Technology & Cement Chemistry" not in course_q["options"]

    # Verify that get_subjects_for_department never returns general subjects when department is None
    default_subjs = get_subjects_for_department(None)
    assert default_subjs == list(DEPARTMENT_SUBJECTS[CAMPUS_DEPARTMENTS[0]])
    assert "Concrete Technology & Cement Chemistry" not in default_subjs

    # Verify every department returns only its own subjects
    for dept in CAMPUS_DEPARTMENTS:
        dept_subjs = get_subjects_for_department(dept)
        assert dept_subjs == list(DEPARTMENT_SUBJECTS[dept])
        assert len(dept_subjs) > 0
        # Subject list must not be the combined campus subjects
        assert len(dept_subjs) < sum(len(s) for s in DEPARTMENT_SUBJECTS.values())

    # Verify follow-up questions when department is None still defaults to a single department, not general subjects
    unspec_faculty_qs = get_aspect_followup_questions("Faculty", department=None)
    unspec_subj_q = [q for q in unspec_faculty_qs if q["key"] == "subject_name"][0]
    assert "Concrete Technology & Cement Chemistry" not in unspec_subj_q["options"]
    assert "Data Structures & Algorithms" in unspec_subj_q["options"]

    unspec_acad_qs = get_aspect_followup_questions("Academics", department=None)
    unspec_course_q = [q for q in unspec_acad_qs if q["key"] == "course_affected"][0]
    assert "Concrete Technology & Cement Chemistry" not in unspec_course_q["options"]
    assert "Data Structures & Algorithms" in unspec_course_q["options"]


def test_audit_classification_matching_and_conflict():
    from src.llm_engine import audit_classification

    # 1. Matching aspects -> correct classification (1, "")
    c_corr, reason = audit_classification("The rice is cold", "Food", "Food")
    assert c_corr == 1
    assert reason == ""

    # Case-insensitive match
    c_corr2, reason2 = audit_classification("The rice is cold", "food", "Food")
    assert c_corr2 == 1
    assert reason2 == ""

    # 2. Conflicting aspects with mock client
    mock_client = MagicMock()
    mock_client.chat.return_value = {
        "message": {"content": "The query specifically describes plumbing and tap leakage rather than general hostel rooms."}
    }
    c_corr3, reason3 = audit_classification(
        "Water leaking from bathroom tap",
        "Hostel",
        "Electrical & Plumbing",
        client=mock_client,
    )
    assert c_corr3 == 0
    assert "plumbing" in reason3.lower()

    # 3. Fallback when client raises an exception
    bad_client = MagicMock()
    bad_client.chat.side_effect = RuntimeError("Ollama connection failed")
    c_corr4, reason4 = audit_classification(
        "Water leaking from bathroom tap",
        "Hostel",
        "Electrical & Plumbing",
        client=bad_client,
    )
    assert c_corr4 == 0
    assert "Initial AI classified this query as 'Hostel'" in reason4
    assert "Electrical & Plumbing" in reason4


def test_new_campus_aspects_and_classroom_multi_aspect():
    assert "Classroom" in ASPECTS
    assert "Sports & Gymnasium" in ASPECTS
    assert "Medical & Health" in ASPECTS
    assert "Security & Safety" in ASPECTS
    assert len(ASPECTS) == 14

    # Test alias and multi-aspect parsing
    assert parse_aspect_list("classroom") == ["Classroom"]
    assert parse_aspect_list(["classroom", "infra"]) == ["Classroom", "Infrastructure"]
    assert parse_aspect_list(["gym", "sports"]) == ["Sports & Gymnasium"]
    assert parse_aspect_list(["clinic", "doctor"]) == ["Medical & Health"]
    assert parse_aspect_list(["security", "cctv"]) == ["Security & Safety"]

    # Verify each new aspect has 5 questions with timeframe
    for new_asp in ("Classroom", "Sports & Gymnasium", "Medical & Health", "Security & Safety"):
        qs = get_aspect_followup_questions(new_asp)
        assert len(qs) == 5
        tf = [q for q in qs if q.get("options") == OCCURRENCE_TIMEFRAME_OPTIONS]
        assert len(tf) == 1


def test_na_options_available_in_followup_question_dropdowns():
    """Verify that every aspect's questions provide N/A or Not Applicable options where relevant."""
    for aspect in ASPECTS:
        qs = get_aspect_followup_questions(aspect)
        assert len(qs) == 5
        select_qs = [q for q in qs if q.get("type") == "select" and q.get("options") != OCCURRENCE_TIMEFRAME_OPTIONS]
        for sq in select_qs:
            opts = sq["options"]
            has_na = any("N/A" in opt or "Not Applicable" in opt for opt in opts)
            assert has_na, f"Question '{sq['label']}' in aspect '{aspect}' has options without N/A: {opts}"


def test_anchor_aspect_by_keywords_tamil_agglutination():
    """Verify root stem matching handles agglutinated Tamil suffixes like locative -த்தில்."""
    # நூலகத்தில் (in the library) -> Library
    res_lib = anchor_aspect_by_keywords("நூலகத்தில் புதிய புத்தகங்கள் உள்ளன", ["Infrastructure"])
    assert res_lib[0] == "Library"

    # விடுதி அறைகளில் மின்விசிறி -> Hostel, Electrical & Plumbing
    res_multi = anchor_aspect_by_keywords("விடுதி அறைகளில் மின்விசிறி பழுதாகி உள்ளது", ["Academics"])
    assert res_multi[0] == "Hostel"
    assert "Electrical & Plumbing" in res_multi

    # கல்லூரி உணவகத்தில் உணவு -> Food
    res_food = anchor_aspect_by_keywords("கல்லூரி உணவகத்தில் உணவு சுவையாக இல்லை", ["Infrastructure"])
    assert res_food[0] == "Food"


def test_anchor_aspect_by_keywords_hindi_support():
    """Verify Hindi script keywords anchor correctly."""
    res_hostel_water = anchor_aspect_by_keywords("हॉस्टल के बाथरूम में पानी नहीं आ रहा है।", ["Academics"])
    assert res_hostel_water[0] == "Hostel"
    assert "Electrical & Plumbing" in res_hostel_water

    res_bus = anchor_aspect_by_keywords("कॉलेज बस समय पर नहीं आ रही है", ["Infrastructure"])
    assert res_bus[0] == "Transport"


def test_refine_sentiment_by_linguistic_cues():
    """Verify Tamil and Hindi sentiment cues correct LLM tokenizer misclassifications."""
    # Tamil Negative
    assert refine_sentiment_by_linguistic_cues("கல்லூரி உணவகத்தில் உணவு சுவையாகவும் சுகாதாரமாகவும் இல்லை.", "Positive") == "Negative"
    assert refine_sentiment_by_linguistic_cues("மின்விசிறி பழுதாகி வெப்பம் அதிகமாக உள்ளது.", "Neutral") == "Negative"
    assert refine_sentiment_by_linguistic_cues("தண்ணீர் கசிவு ஏற்படுகிறது.", "Positive") == "Negative"

    # Tamil Positive
    assert refine_sentiment_by_linguistic_cues("இணைய வசதி மிகவும் பயனுள்ளதாக உள்ளது.", "Negative") == "Positive"
    assert refine_sentiment_by_linguistic_cues("பொறுமையாக விளக்கி புரிய வைத்தார்.", "Negative") == "Positive"

    # Tamil Neutral
    assert refine_sentiment_by_linguistic_cues("கட்டண ரசீது நிர்வாக அலுவலகத்தில் இன்று வழங்கப்பட்டது.", "Negative") == "Neutral"
    assert refine_sentiment_by_linguistic_cues("மதிப்பெண் பட்டியல் இணையதளத்தில் வெளியிடப்பட்டுள்ளது.", "Negative") == "Neutral"

    # Hindi Negative
    assert refine_sentiment_by_linguistic_cues("हॉस्टल के बाथरूम में पानी नहीं आ रहा है।", "Positive") == "Negative"
    assert refine_sentiment_by_linguistic_cues("स्ट्रीट लाइट काम नहीं कर रही है।", "Neutral") == "Negative"

    # Hindi Positive
    assert refine_sentiment_by_linguistic_cues("कठिन विषयों को बहुत सरल उदाहरणों से समझाया।", "Negative") == "Positive"
    assert refine_sentiment_by_linguistic_cues("शांतिपूर्ण माहौल बहुत अच्छा है।", "Negative") == "Positive"

    # Hindi Neutral
    assert refine_sentiment_by_linguistic_cues("परीक्षा पंजीकरण की अंतिम तिथि सूचना पट्ट पर जारी कर दी गई है।", "Negative") == "Neutral"

    # Preserves English, Hinglish, and Tanglish untouched
    assert refine_sentiment_by_linguistic_cues("The food is terrible", "Negative") == "Negative"
    assert refine_sentiment_by_linguistic_cues("The food is great", "Positive") == "Positive"
    assert refine_sentiment_by_linguistic_cues("sapadu romba mosam", "Negative") == "Negative"
    assert refine_sentiment_by_linguistic_cues("professors bohot acha padhate hain", "Positive") == "Positive"







