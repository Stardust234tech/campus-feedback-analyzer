"""Tests for Module 1: Local LLM Engine."""

import pytest

from src.llm_engine import analyze_feedback


@pytest.mark.skip(reason="Module 1 not yet implemented")
def test_analyze_feedback_placeholder():
    """Placeholder test for Module 1 structured feedback analysis."""
    result = analyze_feedback("The hostel Wi-Fi has been down for three days.")
    assert isinstance(result, dict)
    assert {"sentiment", "aspect", "urgency", "theme"}.issubset(result.keys())
