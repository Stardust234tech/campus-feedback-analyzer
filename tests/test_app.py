"""Tests for Module 5: Streamlit Application & Helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import detect_language, process_feedback_submission
from src.db_manager import clear_chroma_cache, clear_faiss_cache, get_all_feedback, store_feedback

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture(autouse=True)
def _isolated_storage(monkeypatch, tmp_path):
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test_app.db"))
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "test_chroma"))
    monkeypatch.setenv("FAISS_INDEX_PATH", str(tmp_path / "test_app.index"))
    clear_chroma_cache()
    clear_faiss_cache()
    yield
    clear_chroma_cache()
    clear_faiss_cache()


def test_detect_language_handles_english_hindi_tamil_and_edge_cases():
    assert detect_language("The hostel Wi-Fi has been down for three days.") == "en"
    assert detect_language("हॉस्टल में पानी नहीं आ रहा है।") == "hi"
    assert detect_language("நூலகம் நன்றாக உள்ளது.") == "ta"
    assert detect_language("sapadu nalla ille") == "te"
    assert detect_language("khana acha nhi hain") == "he"
    assert detect_language("table odanjuduchu") == "te"
    assert detect_language("hostel wifi romba slow ah irukku") == "te"
    assert detect_language("mess me khana bilkul kharab hai") == "he"
    assert detect_language("professors romba nalla teach panranga") == "te"
    assert detect_language("professors bohot acha padhate hain") == "he"
    assert detect_language("") == "unknown"
    assert detect_language("   ") == "unknown"
    assert detect_language("!!!") == "unknown"
    assert detect_language(None) == "unknown"


def test_process_feedback_submission_success(monkeypatch):
    monkeypatch.setattr(
        "app.analyze_feedback",
        lambda text: {
            "sentiment": "Negative",
            "aspect": "Hostel",
            "urgency": "High",
            "theme": "Restore hostel Wi-Fi",
        },
    )
    monkeypatch.setattr("app.get_embedding", lambda text: [0.1] * 384)

    row_id, lang, ai_results = process_feedback_submission("The hostel Wi-Fi is down for 3 days.")

    assert row_id == 1
    assert lang == "en"
    assert ai_results["aspect"] == "Hostel"
    rows = get_all_feedback()
    assert len(rows) == 1
    assert rows[0]["theme"] == "Restore hostel Wi-Fi"


def test_process_feedback_submission_rejects_empty_and_llm_errors(monkeypatch):
    with pytest.raises(ValueError, match="enter feedback"):
        process_feedback_submission("   ")

    monkeypatch.setattr("app.analyze_feedback", lambda text: {"error": "Connection refused"})
    embed_called = False

    def fail_if_called(text):
        nonlocal embed_called
        embed_called = True
        return [0.0]

    monkeypatch.setattr("app.get_embedding", fail_if_called)

    with pytest.raises(ValueError, match="Connection refused"):
        process_feedback_submission("Broken fan in hostel room.")

    assert embed_called is False
    assert get_all_feedback() == []


def test_streamlit_app_renders_cleanly_on_empty_db():
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    assert at.title[0].value == "Multilingual Campus Feedback Analyzer"
    assert len(at.tabs) == 2
    assert any("No feedback records stored yet" in info.value for info in at.info)


def test_streamlit_app_empty_submission_shows_warning():
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.button(key="submit_feedback_btn").click().run()

    assert not at.exception
    assert len(at.warning) == 1
    assert "enter some feedback" in at.warning[0].value.lower()


def test_streamlit_app_student_submission_and_dashboard_render(monkeypatch):
    mock_res = {
        "sentiment": "Positive",
        "aspect": "Academics",
        "urgency": "Low",
        "theme": "Praise clear lectures",
    }
    monkeypatch.setattr("app.analyze_feedback", lambda text, **kw: mock_res)
    monkeypatch.setattr("app.analyze_feedback_multimode", lambda text, **kw: mock_res)
    monkeypatch.setattr("src.llm_engine.analyze_feedback", lambda text, **kw: mock_res)
    monkeypatch.setattr("src.llm_engine.analyze_feedback_multimode", lambda text, **kw: mock_res)
    monkeypatch.setattr("app.get_embedding", lambda text: [0.1] * 384)
    monkeypatch.setattr("src.embedding_engine.get_embedding", lambda text: [0.1] * 384)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="student_feedback_input").input(
        "பேராசிரியர்கள் பாடங்களை மிகவும் தெளிவாக கற்பிக்கிறார்கள்."
    )
    # Step 1: Analyze query and generate clarification form
    at.button(key="submit_feedback_btn").click().run()
    assert not at.exception
    # Step 2: Confirm aspect and submit final ticket
    at.button(key="submit_final_ticket_btn").click().run()
    assert not at.exception
    assert any("registered successfully" in s.value or "submitted successfully" in s.value for s in at.success)
    assert any("ta" in s.value for s in at.success)

    # Re-render to verify Admin Dashboard picks up stored SQLite row
    at2 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at2.exception
    assert len(at2.dataframe) == 1
    assert at2.metric[0].value == "1"


def test_streamlit_app_handles_llm_error_gracefully(monkeypatch):
    err_res = {"error": "Ollama server offline"}
    monkeypatch.setattr("app.analyze_feedback", lambda text, **kw: err_res)
    monkeypatch.setattr("app.analyze_feedback_multimode", lambda text, **kw: err_res)
    monkeypatch.setattr("src.llm_engine.analyze_feedback", lambda text, **kw: err_res)
    monkeypatch.setattr("src.llm_engine.analyze_feedback_multimode", lambda text, **kw: err_res)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="student_feedback_input").input("Hostel water supply issue.")
    at.button(key="submit_feedback_btn").click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "Ollama server offline" in at.error[0].value


def test_streamlit_app_semantic_search_and_evaluation(monkeypatch):
    store_feedback(
        "Hostel Wi-Fi outage",
        "en",
        {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High", "theme": "Fix Wi-Fi"},
        [0.1] * 384,
    )
    monkeypatch.setattr("app.get_embedding", lambda text: [0.1] * 384)
    monkeypatch.setattr("src.embedding_engine.get_embedding", lambda text: [0.1] * 384)
    eval_mock = {
        "total_samples": 15,
        "error_count": 0,
        "sentiment": {
            "global_f1": 0.90,
            "language_breakdown": {"en": 1.0, "hi": 0.9, "ta": 0.8},
            "max_language_gap": 0.2,
            "best_language": "en",
            "worst_language": "ta",
        },
        "aspect": {
            "global_f1": 0.88,
            "language_breakdown": {"en": 0.95, "hi": 0.9, "ta": 0.8},
            "max_language_gap": 0.15,
            "best_language": "en",
            "worst_language": "ta",
        },
    }
    monkeypatch.setattr("src.evaluation.evaluate_csv", lambda path: eval_mock)
    monkeypatch.setattr("src.evaluation.evaluate_engine", lambda *args, **kwargs: eval_mock)
    monkeypatch.setattr("app.evaluate_engine", lambda *args, **kwargs: eval_mock)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_input(key="semantic_search_query").input("internet problem")
    at.button(key="semantic_search_btn").click().run()
    assert not at.exception
    assert any("Hostel Wi-Fi outage" in md.value for md in at.markdown)

    at.button(key="run_eval_btn").click().run()
    assert not at.exception
    assert any("Cross-language performance gap" in w.value for w in at.warning)


def test_process_feedback_submission_jev_mode(monkeypatch):
    monkeypatch.setattr(
        "app.analyze_feedback_jev",
        lambda text, **kwargs: {
            "sentiment": "Negative",
            "aspect": "Food",
            "urgency": "Medium",
            "theme": "Improve mess food quality",
            "engine": "jev",
        },
    )
    monkeypatch.setattr("app.get_embedding", lambda text: [0.0, 1.0, 0.0])

    row_id, lang, ai_results = process_feedback_submission(
        "sapadu nalla ille",
        mode="jev",
        api_key="test-key",
    )

    assert row_id == 1
    assert lang == "te"
    assert ai_results["engine"] == "jev"
    assert ai_results["aspect"] == "Food"

    rows = get_all_feedback()
    assert len(rows) == 1
    assert rows[0]["engine"] == "jev"
    assert rows[0]["theme"] == "Improve mess food quality"


def test_streamlit_app_interactive_student_workflow_with_department_and_dynamic_subjects(monkeypatch):
    mock_res = {
        "sentiment": "Negative",
        "aspect": "Faculty",
        "urgency": "High",
        "theme": "Address rude faculty behavior",
        "engine": "hybrid",
    }
    monkeypatch.setattr("app.analyze_feedback_multimode", lambda text, **kwargs: mock_res)
    monkeypatch.setattr("src.llm_engine.analyze_feedback_multimode", lambda text, **kwargs: mock_res)
    monkeypatch.setattr("app.get_embedding", lambda text: [0.2] * 384)
    monkeypatch.setattr("src.embedding_engine.get_embedding", lambda text: [0.2] * 384)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    # Input student details with Civil Engineering department
    at.text_input(key="student_name_input").input("Ann")
    at.text_input(key="student_roll_input").input("RA67890987")
    at.selectbox(key="student_dept_input").select("Civil Engineering")
    at.text_area(key="student_feedback_input").input("faculty is rude")

    # Step 1: Click analyze query & generate questions
    at.button(key="submit_feedback_btn").click().run()
    assert not at.exception
    assert any("Step 2: Confirm Aspect" in md.value for md in at.markdown)

    # Step 2: Confirm and submit final ticket
    at.button(key="submit_final_ticket_btn").click().run()
    assert not at.exception
    assert any("registered successfully" in s.value or "submitted successfully" in s.value for s in at.success)

    # Verify admin table has the record with student details and department
    at2 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at2.exception
    assert len(at2.dataframe) == 1
    df_displayed = at2.dataframe[0].value
    assert "department" in df_displayed.columns
    assert df_displayed["department"].iloc[0] == "Civil Engineering"


def test_streamlit_app_department_specific_subject_filtering(monkeypatch):
    mock_res = {
        "sentiment": "Negative",
        "aspect": "Faculty",
        "urgency": "Medium",
        "theme": "Grading delay",
        "engine": "llm",
    }
    monkeypatch.setattr("app.analyze_feedback_multimode", lambda text, **kwargs: mock_res)
    monkeypatch.setattr("src.llm_engine.analyze_feedback_multimode", lambda text, **kwargs: mock_res)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_input(key="student_name_input").input("Bob")
    at.text_input(key="student_roll_input").input("RA12345678")
    at.selectbox(key="student_dept_input").select("Civil Engineering")
    at.text_area(key="student_feedback_input").input("Professor grading is very slow.")
    at.button(key="submit_feedback_btn").click().run()

    assert not at.exception
    # Verify initial subject dropdown has Civil Engineering subjects
    subj_box = at.selectbox(key="form_q_Faculty_subject_name")
    assert "Concrete Technology & Cement Chemistry" in subj_box.options
    assert "Data Structures & Algorithms" not in subj_box.options

    # Change faculty department to CSE and rerun
    at.selectbox(key="form_q_Faculty_faculty_dept").select("Computer Science & Engineering (CSE)").run()
    assert not at.exception
    subj_box2 = at.selectbox(key="form_q_Faculty_subject_name")
    assert "Data Structures & Algorithms" in subj_box2.options
    assert "Concrete Technology & Cement Chemistry" not in subj_box2.options


def test_streamlit_app_evaluation_comparison_mode(monkeypatch):
    monkeypatch.setattr(
        "src.evaluation.compare_engines_evaluation",
        lambda *args, **kwargs: {
            "llm": {
                "sentiment": {"global_f1": 0.85, "max_language_gap": 0.1, "worst_language": "ta", "best_language": "en", "language_breakdown": {"en": 0.9, "ta": 0.8}},
                "aspect": {"global_f1": 0.82, "max_language_gap": 0.08, "worst_language": "ta", "best_language": "en", "language_breakdown": {"en": 0.85, "ta": 0.77}},
                "total_samples": 10,
                "error_count": 0,
            },
            "jev": {
                "sentiment": {"global_f1": 0.92, "max_language_gap": 0.05, "worst_language": "ta", "best_language": "en", "language_breakdown": {"en": 0.95, "ta": 0.9}},
                "aspect": {"global_f1": 0.89, "max_language_gap": 0.06, "worst_language": "ta", "best_language": "en", "language_breakdown": {"en": 0.92, "ta": 0.86}},
                "total_samples": 10,
                "error_count": 0,
            },
            "comparison": {
                "sentiment_f1": {"llm": 0.85, "jev": 0.92, "delta": 0.07},
                "aspect_f1": {"llm": 0.82, "jev": 0.89, "delta": 0.07},
                "sentiment_accuracy": {"llm": 0.85, "jev": 0.92, "delta": 0.07},
                "aspect_accuracy": {"llm": 0.82, "jev": 0.89, "delta": 0.07},
                "latency": {"llm_total": 4.5, "jev_total": 0.8, "llm_avg": 0.45, "jev_avg": 0.08},
                "total_samples": 10,
            },
        },
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.radio(key="eval_engine_choice").set_value("⚖️ Compare Both (LLM vs JEV)").run()
    at.button(key="run_eval_btn").click().run()

    assert not at.exception
    assert any("Head-to-Head Comparison: LLM vs JEV" in md.value for md in at.markdown)


def test_streamlit_app_student_aspect_correction_and_admin_alert(monkeypatch):
    mock_res = {
        "sentiment": "Negative",
        "aspect": "Hostel",
        "urgency": "High",
        "theme": "Fix hostel room tap",
    }
    monkeypatch.setattr("app.analyze_feedback_multimode", lambda text, **kw: mock_res)
    monkeypatch.setattr("src.llm_engine.analyze_feedback_multimode", lambda text, **kw: mock_res)
    monkeypatch.setattr("app.get_embedding", lambda text: [0.1] * 384)
    monkeypatch.setattr("src.embedding_engine.get_embedding", lambda text: [0.1] * 384)
    monkeypatch.setattr(
        "app.audit_classification",
        lambda raw, pred, conf, **kw: (0, f"Query relates to plumbing, but was initially classified as '{pred}'."),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="student_feedback_input").input("Everything in room 204 is broken and dirty.")
    # Step 1: Analyze query
    at.button(key="submit_feedback_btn").click().run()
    assert not at.exception

    # Step 2: Student changes aspect to "Electrical & Plumbing"
    at.selectbox(key="confirmed_aspect_selectbox").select("Electrical & Plumbing").run()
    assert not at.exception

    # Submit final ticket
    at.button(key="submit_final_ticket_btn").click().run()
    assert not at.exception
    assert any("registered successfully" in s.value for s in at.success)
    assert any("Aspect Misclassification Logged" in w.value for w in at.warning)

    # Re-render to check Admin Dashboard
    at2 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at2.exception
    # Check that misclassification alert appears in human-in-the-loop section
    warnings = [w.value for w in at2.warning]
    print("DEBUG at2 warnings:", warnings)
    assert any("Misclassification Alert" in w for w in warnings)
    assert any("plumbing" in w.lower() for w in warnings)
    assert at2.checkbox(key="ack_misclass_1").value is False

    # Acknowledge misclassification alert and verify ticket
    at2.checkbox(key="ack_misclass_1").check().run()
    assert not at2.exception
    at2.button(key="verify_feedback_btn").click().run()
    assert not at2.exception

    # Verify DB record is marked verified by admin
    stored_rows = get_all_feedback()
    assert len(stored_rows) == 1
    assert stored_rows[0]["human_verified"] is True
    assert stored_rows[0]["aspect"] == "Electrical & Plumbing"


def test_streamlit_app_human_verification_dropdowns_auto_update_on_id_change():
    """Verify that selecting a different Feedback ID updates the sentiment, aspect, and urgency dropdowns."""
    store_feedback(
        "The library has plenty of study desks.",
        "en",
        {"sentiment": "Positive", "aspect": "Library", "urgency": "Low", "theme": "Good study space"},
        [0.1] * 384,
    )
    store_feedback(
        "The hostel washroom tap is leaking badly.",
        "en",
        {"sentiment": "Negative", "aspect": "Electrical & Plumbing", "urgency": "High", "theme": "Leaking tap"},
        [0.2] * 384,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    # get_all_feedback orders newest first, so ID 2 is initially selected
    assert at.selectbox(key="verify_sentiment_2").value == "Negative"
    assert at.selectbox(key="verify_aspect_2").value == "Electrical & Plumbing"
    assert at.selectbox(key="verify_urgency_2").value == "High"

    # Select older ticket (ID 1)
    at.selectbox(key="verify_feedback_id").select(1).run()
    assert not at.exception

    # Verify dropdowns reflect ticket #1's values
    assert at.selectbox(key="verify_sentiment_1").value == "Positive"
    assert at.selectbox(key="verify_aspect_1").value == "Library"
    assert at.selectbox(key="verify_urgency_1").value == "Low"


def test_streamlit_app_semantic_search_ranks_descending_by_similarity(monkeypatch):
    """Verify semantic search displays results strictly in descending order of similarity match."""
    # Store two records with distinct directional similarities to the query embedding
    store_feedback(
        "Low similarity match record",
        "en",
        {"sentiment": "Negative", "aspect": "Hostel", "urgency": "Low", "theme": "Minor issue"},
        [0.0, 1.0] + [0.0] * 382,
    )
    store_feedback(
        "High similarity match record",
        "en",
        {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High", "theme": "Water issue"},
        [1.0, 0.0] + [0.0] * 382,
    )
    # Query embedding aligned with record 2
    monkeypatch.setattr("app.get_embedding", lambda text: [1.0, 0.0] + [0.0] * 382)
    monkeypatch.setattr("src.embedding_engine.get_embedding", lambda text: [1.0, 0.0] + [0.0] * 382)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_input(key="semantic_search_query").input("water problem")
    at.button(key="semantic_search_btn").click().run()
    assert not at.exception

    search_result_texts = [md.value for md in at.markdown if "Ticket / Token #" in md.value]
    assert len(search_result_texts) >= 2
    # First result should be Ticket #2 (higher match percentage)
    assert "Ticket / Token #2" in search_result_texts[0]
    assert "Ticket / Token #1" in search_result_texts[1]


def test_streamlit_app_multi_aspect_array_display_and_analytics(monkeypatch):
    """Verify Admin Dashboard renders multi-aspect arrays cleanly in table, charts, and details."""
    store_feedback(
        "Lecture hall 302 projector failed and ceiling plaster is leaking",
        "en",
        {
            "sentiment": "Negative",
            "aspect": "Classroom",
            "aspects": ["Classroom", "Infrastructure", "Electrical & Plumbing"],
            "urgency": "High",
            "theme": "Fix classroom projector",
        },
        [0.1] * 384,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    # 1. Verify dataframe renders aspect array formatted as clean comma-separated string
    assert len(at.dataframe) == 1
    df_val = at.dataframe[0].value
    assert "aspect" in df_val.columns
    aspect_display_val = df_val["aspect"].iloc[0]
    assert "Classroom, Infrastructure, Electrical & Plumbing" in aspect_display_val

    # 2. Verify Ticket Questionnaire Details displays formatted aspects
    assert any("Classroom, Infrastructure, Electrical & Plumbing" in md.value for md in at.markdown)


def test_streamlit_app_faculty_keyword_anchoring_regression(monkeypatch):
    """Verify that when feedback explicitly mentions 'faculty', Faculty is selected as primary aspect."""
    mock_res = {
        "sentiment": "Negative",
        "aspect": "Classroom",
        "aspects": ["Classroom", "Faculty", "Academics"],
        "urgency": "Medium",
        "theme": "Address faculty grievance",
    }
    monkeypatch.setattr("app.analyze_feedback_multimode", lambda text, **kw: mock_res)
    monkeypatch.setattr("src.llm_engine.analyze_feedback_multimode", lambda text, **kw: mock_res)
    monkeypatch.setattr("app.get_embedding", lambda text: [0.1] * 384)
    monkeypatch.setattr("src.embedding_engine.get_embedding", lambda text: [0.1] * 384)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="student_feedback_input").input("faculty is very rude")
    at.button(key="submit_feedback_btn").click().run()
    assert not at.exception

    assert at.selectbox(key="confirmed_aspect_selectbox").value == "Faculty"
    assert at.session_state["ticket_draft"]["predicted_aspect"] == "Faculty"
    assert at.session_state["ticket_draft"]["analysis"]["aspects"][0] == "Faculty"





