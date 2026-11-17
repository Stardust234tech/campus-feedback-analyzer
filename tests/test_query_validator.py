"""Tests for Query Validation: Keystroke Gibberish & Out-of-Domain Guard."""

from __future__ import annotations

import pytest

from src.query_validator import (
    is_keystroke_gibberish,
    is_out_of_domain,
    validate_feedback_query,
)
from src.llm_engine import predict_hybrid_pipeline


@pytest.mark.parametrize(
    "gibberish_text",
    [
        "oijmiouheaniuc",
        "asdfghjkl",
        "zzzzzzzzz",
        "12345678",
        "!@#$%^&*",
        "qwertyuiop",
        "sdkjfhskjdfh",
        "mnbvcxz",
        "hi",
    ],
)
def test_keystroke_gibberish_detected(gibberish_text):
    is_gib, reason = is_keystroke_gibberish(gibberish_text)
    assert is_gib, f"Expected '{gibberish_text}' to be detected as gibberish, but was not."
    assert len(reason) > 0


@pytest.mark.parametrize(
    "out_of_domain_text",
    [
        "manali is a good place",
        "elephant is an animal",
        "what is the capital of france",
        "the weather is very nice today",
        "the sky is blue and grass is green",
        "the food my mom makes is nice",
        "my room at home has a great ceiling fan",
        "i drink 2 liters of water daily",
    ],
)
def test_out_of_domain_queries_detected(out_of_domain_text):
    res = validate_feedback_query(out_of_domain_text)
    assert not res["is_valid"], f"Expected '{out_of_domain_text}' to be invalid."
    assert res["error_type"] == "OUT_OF_DOMAIN"
    assert "unrelated to campus" in res["message"].lower() or "personal or domestic" in res["message"].lower()


@pytest.mark.parametrize(
    "valid_text",
    [
        "faculty is very rude during doubt clearing",
        "leaking wall in class room 302",
        "The hostel Wi-Fi has been completely down for three days.",
        "mess me khana bilkul acha nhi hain",
        "sapadu romba mosam, mess la hygienic ille.",
        "हॉस्टल के बाथरूम में पानी नहीं आ रहा है।",
        "கல்லூரி உணவகத்தில் உணவு சுவையாக இல்லை",
        "route 4 campus bus arrived 45 minutes late",
        "library air conditioning keeps reading hall comfortable",
        "scholarship office confirmed receipt of my application form",
        "physics laboratory equipment works reliably",
        "the food is so bad in mess, i feel to eat my moms food, its so much better",
    ],
)
def test_valid_campus_queries_pass_validation(valid_text):
    res = validate_feedback_query(valid_text)
    assert res["is_valid"], f"Expected valid query '{valid_text}', but got error: {res}"
    assert res["error_type"] is None
    assert res["message"] == ""


def test_predict_hybrid_pipeline_rejects_gibberish():
    res = predict_hybrid_pipeline("oijmiouheaniuc", use_knn=False)
    assert not res.get("is_valid", True)
    assert res.get("error_type") == "GIBBERISH"
    assert "error" in res


def test_predict_hybrid_pipeline_rejects_out_of_domain():
    res = predict_hybrid_pipeline("elephant is an animal", use_knn=False)
    assert not res.get("is_valid", True)
    assert res.get("error_type") == "OUT_OF_DOMAIN"
    assert "error" in res
