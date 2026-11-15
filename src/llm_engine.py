"""Module 1: The Local LLM Engine.

Goal:
    Ingest multilingual student feedback (English, Hindi, Tamil) and output
    structured English JSON via local Ollama inference (e.g., qwen2.5:1.5b).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal

from dotenv import load_dotenv
import ollama
from pydantic import BaseModel, Field, ValidationError, field_validator

DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"

SENTIMENTS = ("Positive", "Negative", "Neutral")
ASPECTS = ("Academics", "Hostel", "Food", "Infrastructure", "Admin")
URGENCY_LEVELS = ("Low", "Medium", "High")

_SENTIMENT_LOOKUP = {value.lower(): value for value in SENTIMENTS}
_ASPECT_LOOKUP = {value.lower(): value for value in ASPECTS}
_URGENCY_LOOKUP = {value.lower(): value for value in URGENCY_LEVELS}

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

SYSTEM_PROMPT = """You are an AI campus feedback classifier.
The student feedback may be written in:
- English
- Hindi (Devanagari script or Hinglish / Roman script, e.g., 'khana' = food, 'acha' = good, 'nhi'/'nahi' = not, 'paani' = water, 'padhate' = teach, 'tut gaya' = broke)
- Tamil (Tamil script or Tanglish / Roman script, e.g., 'sapadu' = food, 'nalla' = good, 'ille'/'illa' = not, 'romba' = very, 'thanni' = water, 'teach panranga' = teach, 'odanjuduchu' / 'odanjiruchu' = broke)
- Code-mixed text (mixing English with Hindi or Tamil words).

Understand Romanized Hindi (Hinglish) and Romanized Tamil (Tanglish) vocabulary and polarity carefully without hallucinating:
- Positive examples: 'professors romba nalla teach panranga' / 'bohot acha padhate hain' -> Positive, Academics
- Negative examples: 'sapadu nalla ille' / 'khana acha nhi hain' -> Negative, Food
- Broken/damage complaints: 'table odanjuduchu' / 'chair tut gaya' / 'fan kharab' -> Negative sentiment, Infrastructure (unless explicitly stated as hostel room or mess)

Analyze the feedback and classify it strictly into the following JSON fields:
- sentiment: Must be exactly one of "Positive", "Negative", or "Neutral". Broken or damaged equipment/furniture complaints are Negative.
- aspect: Must be exactly one of:
  * "Academics" (courses, classes, professors, exams, syllabus, labs, grading)
  * "Hostel" (dorms, hostel room stay, residential hostel water/electricity/cleanliness)
  * "Food" (mess, canteen, cafeteria, food quality, hygiene, dining)
  * "Infrastructure" (classrooms, tables, chairs, desks, benches, furniture, campus Wi-Fi, library, buildings, roads, transport, equipment)
  * "Admin" (office staff, fees, admissions, certificates, scheduling, administration)
- urgency: Must be exactly one of "Low", "Medium", or "High" (High for safety, health, prolonged outages, or severe disruption; Medium for recurring/moderate issues; Low for minor complaints or positive feedback).
- theme: A concise 3-5 word actionable summary written in English, regardless of the input language (e.g. 'Repair broken campus furniture').

Output ONLY a valid JSON object matching the required schema."""


class FeedbackAnalysis(BaseModel):
    """Validated schema for structured student feedback analysis."""

    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(
        ...,
        description="Overall sentiment expressed in the student feedback.",
    )
    aspect: Literal["Academics", "Hostel", "Food", "Infrastructure", "Admin"] = Field(
        ...,
        description="Primary campus aspect addressed by the feedback.",
    )
    urgency: Literal["Low", "Medium", "High"] = Field(
        ...,
        description="Operational urgency level for campus staff.",
    )
    theme: str = Field(
        ...,
        min_length=1,
        description="A concise 3-5 word actionable summary in English.",
    )

    @field_validator("sentiment", mode="before")
    @classmethod
    def _normalize_sentiment(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip()
            return _SENTIMENT_LOOKUP.get(normalized.lower(), normalized)
        return value

    @field_validator("aspect", mode="before")
    @classmethod
    def _normalize_aspect(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip()
            return _ASPECT_LOOKUP.get(normalized.lower(), normalized)
        return value

    @field_validator("urgency", mode="before")
    @classmethod
    def _normalize_urgency(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip()
            return _URGENCY_LOOKUP.get(normalized.lower(), normalized)
        return value

    @field_validator("theme", mode="before")
    @classmethod
    def _normalize_theme(cls, value: Any) -> Any:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value


def _get_ollama_config(
    model: str | None = None,
    host: str | None = None,
) -> tuple[str, str]:
    """Load environment configuration and resolve Ollama model and host."""
    load_dotenv()
    resolved_model = (model or os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
    resolved_host = (host or os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).strip()
    return resolved_model, resolved_host


def _strip_code_fences(raw_content: str) -> str:
    """Remove optional Markdown code fences around a JSON payload."""
    return _CODE_FENCE_RE.sub("", raw_content.strip()).strip()


def _extract_message_content(response: Any) -> str:
    """Extract the assistant message text from an Ollama response or dict mock."""
    if isinstance(response, dict):
        message = response.get("message")
        content = message.get("content") if isinstance(message, dict) else None
    else:
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama returned an empty response message.")
    return content


def parse_feedback_response(raw_content: str) -> FeedbackAnalysis:
    """Parse and validate raw JSON string returned by the LLM."""
    cleaned = _strip_code_fences(raw_content)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object.")
    return FeedbackAnalysis.model_validate(parsed)


def analyze_feedback(
    feedback_text: str,
    *,
    model: str | None = None,
    host: str | None = None,
    client: Any | None = None,
    temperature: float = 0.1,
) -> dict[str, str]:
    """Analyze student feedback and return structured classification fields.

    Args:
        feedback_text: Student feedback text in English, Hindi, or Tamil.
        model: Optional override for `OLLAMA_MODEL` (defaults to `qwen2.5:1.5b`).
        host: Optional override for `OLLAMA_HOST` (defaults to `http://localhost:11434`).
        client: Optional Ollama client instance (useful for dependency injection/testing).
        temperature: Sampling temperature passed to Ollama (defaults to 0.1).

    Returns:
        A dict with keys `sentiment`, `aspect`, `urgency`, and `theme`,
        or `{"error": "<reason>"}` if validation or inference fails.
    """
    if not isinstance(feedback_text, str) or not feedback_text.strip():
        return {"error": "Feedback text must be a non-empty string."}

    try:
        resolved_model, resolved_host = _get_ollama_config(model=model, host=host)
        active_client = client or ollama.Client(host=resolved_host)

        response = active_client.chat(
            model=resolved_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": feedback_text.strip()},
            ],
            format=FeedbackAnalysis.model_json_schema(),
            options={"temperature": temperature},
        )

        raw_content = _extract_message_content(response)
        validated = parse_feedback_response(raw_content)
        return validated.model_dump()
    except (ValidationError, json.JSONDecodeError, ValueError, ollama.ResponseError) as exc:
        return {"error": str(exc)}
    except Exception as exc:
        return {"error": str(exc)}


def analyze_feedback_multimode(
    feedback_text: str,
    *,
    mode: str = "llm",
    **kwargs: Any,
) -> dict[str, Any]:
    """Analyze student feedback using either local LLM mode ('llm') or JEV mode ('jev')."""
    clean_mode = str(mode).strip().lower()
    if clean_mode == "jev":
        from src.jev_engine import analyze_feedback_jev
        return analyze_feedback_jev(feedback_text, **kwargs)
    result = analyze_feedback(feedback_text, **kwargs)
    if isinstance(result, dict) and "error" not in result:
        result["engine"] = "llm"
    return result
