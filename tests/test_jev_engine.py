"""Tests for JEV (TypeSafe AI / OpenCode System One) decision-based engine."""

from __future__ import annotations

from unittest.mock import MagicMock
import httpx
import pytest

from src.jev_engine import (
    DEFAULT_JEV_ENDPOINT,
    DEFAULT_OPENCODE_ENDPOINT,
    analyze_feedback_jev,
    generate_jev_theme,
)
from src.llm_engine import analyze_feedback_multimode


def test_generate_jev_theme_keywords():
    assert generate_jev_theme("Hostel", "Negative", "hostel wifi is completely down") == "Restore Wi-Fi connectivity"
    assert generate_jev_theme("Hostel", "Negative", "thanni illai paani nahi aa raha") == "Restore plumbing & water supply"
    assert generate_jev_theme("Food", "Negative", "sapadu nalla ille khana kharab") == "Improve mess food quality"
    assert generate_jev_theme("Infrastructure", "Negative", "fan light not working in room") == "Repair electrical facilities"
    assert generate_jev_theme("Infrastructure", "Negative", "table odanjuduchu") == "Repair broken campus furniture"
    assert generate_jev_theme("Faculty", "Positive", "professors teach very well") == "Appreciate teaching methods"
    assert generate_jev_theme("Faculty", "Negative", "professors rush through syllabus") == "Address faculty grievance"
    assert generate_jev_theme("Admin & Accounts", "Positive", "Friendly campus office") == "Maintain high quality admin & accounts"
    assert generate_jev_theme("Admin & Accounts", "Negative", "Delay in hall ticket") == "Address admin & accounts complaints"
    assert generate_jev_theme("Classroom", "Negative", "leaking wall in classroom") == "Fix classroom facilities"
    assert generate_jev_theme("Sports & Gymnasium", "Negative", "badminton court net broken") == "Improve sports & gym facilities"
    assert generate_jev_theme("Medical & Health", "Negative", "campus clinic doctor unavailable") == "Address campus medical services"
    assert generate_jev_theme("Security & Safety", "Negative", "cctv cameras not working near gate") == "Enhance campus safety & security"


def test_analyze_feedback_jev_validates_input():
    with pytest.raises(ValueError, match="non-empty string"):
        analyze_feedback_jev("")

    with pytest.raises(ValueError, match="non-empty string"):
        analyze_feedback_jev("   ")


def test_analyze_feedback_jev_missing_api_key(monkeypatch):
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    result = analyze_feedback_jev("Hostel Wi-Fi is broken")
    assert "error" in result
    assert "JEV API key not configured" in result["error"]


def test_analyze_feedback_jev_success():
    mock_client = MagicMock(spec=httpx.Client)
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "answers": {
            "sentiment": {"choice": "Negative"},
            "aspect": {"choice": "Food"},
            "urgency": {"choice": "High"},
        }
    }
    mock_client.post.return_value = mock_response

    result = analyze_feedback_jev(
        "sapadu nalla ille mess food is bad",
        api_key="test-key-123",
        endpoint=DEFAULT_OPENCODE_ENDPOINT,
        client=mock_client,
    )

    assert "error" not in result
    assert result["sentiment"] == "Negative"
    assert result["aspect"] == "Food"
    assert result["urgency"] == "High"
    assert result["engine"] == "jev"
    assert "food" in result["theme"].lower()

    # Check payload structure sent to API
    mock_client.post.assert_called_once()
    args, kwargs = mock_client.post.call_args
    assert args[0] == DEFAULT_OPENCODE_ENDPOINT
    assert kwargs["headers"]["Authorization"] == "Bearer test-key-123"
    assert kwargs["json"]["state"] == "sapadu nalla ille mess food is bad"
    assert "sentiment" in kwargs["json"]["questions"]


def test_analyze_feedback_jev_http_error():
    mock_client = MagicMock(spec=httpx.Client)
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 401
    mock_response.text = '{"error": "Unauthorized"}'
    mock_client.post.return_value = mock_response

    result = analyze_feedback_jev(
        "Hostel room clean",
        api_key="invalid-key",
        client=mock_client,
    )

    assert "error" in result
    assert "HTTP 401" in result["error"]


def test_analyze_feedback_jev_network_exception():
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.post.side_effect = httpx.ConnectTimeout("Connection timed out")

    result = analyze_feedback_jev(
        "Library is quiet",
        api_key="test-key",
        client=mock_client,
    )

    assert "error" in result
    assert "JEV API request failed" in result["error"]
    assert "timed out" in result["error"]


def test_analyze_feedback_multimode_routing(monkeypatch):
    # Mode JEV routes to analyze_feedback_jev
    monkeypatch.setattr(
        "src.jev_engine.analyze_feedback_jev",
        lambda text, **kwargs: {
            "sentiment": "Neutral",
            "aspect": "Admin & Accounts",
            "urgency": "Low",
            "theme": "Review admin feedback",
            "engine": "jev",
        },
    )

    jev_res = analyze_feedback_multimode("Office closed", mode="jev", api_key="abc")
    assert jev_res["engine"] == "jev"
    assert jev_res["aspect"] == "Admin & Accounts"

    # Mode LLM routes to analyze_feedback
    monkeypatch.setattr(
        "src.llm_engine.analyze_feedback",
        lambda text, **kwargs: {
            "sentiment": "Positive",
            "aspect": "Academics",
            "urgency": "Low",
            "theme": "Great lectures",
        },
    )

    llm_res = analyze_feedback_multimode("Great prof", mode="llm")
    assert llm_res["engine"] == "llm"
    assert llm_res["sentiment"] == "Positive"
