"""Tests for Module 5: Streamlit Application & Helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import detect_language, process_feedback_submission
from src.db_manager import clear_chroma_cache, get_all_feedback, store_feedback

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture(autouse=True)
def _isolated_storage(monkeypatch, tmp_path):
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test_app.db"))
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "test_chroma"))
    yield
    clear_chroma_cache()


def test_detect_language_handles_english_hindi_tamil_and_edge_cases():
    assert detect_language("The hostel Wi-Fi has been down for three days.") == "en"
    assert detect_language("हॉस्टल में पानी नहीं आ रहा है।") == "hi"
    assert detect_language("நூலகம் நன்றாக உள்ளது.") == "ta"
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
    monkeypatch.setattr(
        "src.llm_engine.analyze_feedback",
        lambda text: {
            "sentiment": "Positive",
            "aspect": "Academics",
            "urgency": "Low",
            "theme": "Praise clear lectures",
        },
    )
    monkeypatch.setattr("src.embedding_engine.get_embedding", lambda text: [1.0, 0.0, 0.0])

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="student_feedback_input").input(
        "பேராசிரியர்கள் பாடங்களை மிகவும் தெளிவாக கற்பிக்கிறார்கள்."
    )
    at.button(key="submit_feedback_btn").click().run()

    assert not at.exception
    assert any("submitted successfully" in s.value for s in at.success)
    assert any("ta" in s.value for s in at.success)

    # Re-render to verify Admin Dashboard picks up stored SQLite row
    at2 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at2.exception
    assert len(at2.dataframe) == 1
    assert at2.metric[0].value == "1"


def test_streamlit_app_handles_llm_error_gracefully(monkeypatch):
    monkeypatch.setattr("src.llm_engine.analyze_feedback", lambda text: {"error": "Ollama server offline"})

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
        [1.0, 0.0, 0.0],
    )
    monkeypatch.setattr("src.embedding_engine.get_embedding", lambda text: [0.99, 0.01, 0.0])
    monkeypatch.setattr(
        "src.evaluation.evaluate_csv",
        lambda path: {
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
        },
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_input(key="semantic_search_query").input("internet problem")
    at.button(key="semantic_search_btn").click().run()
    assert not at.exception
    assert any("Hostel Wi-Fi outage" in md.value for md in at.markdown)

    at.button(key="run_eval_btn").click().run()
    assert not at.exception
    assert any("Cross-language performance gap" in w.value for w in at.warning)
