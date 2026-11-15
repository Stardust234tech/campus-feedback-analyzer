"""Module for JEV (TypeSafe AI / OpenCode System One) decision-based classification.

Provides fast, typed decision modeling for student feedback sentiment,
aspect, urgency, and actionable themes via the Jev System One API surface.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
import httpx

from src.llm_engine import ASPECTS, SENTIMENTS, URGENCY_LEVELS

load_dotenv()

DEFAULT_JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_OPENCODE_ENDPOINT = "https://opencode.ai/zen/v1/systemone"
DEFAULT_JEV_MODEL = "jev-1.13-free"

_SENTIMENT_LOOKUP = {value.lower(): value for value in SENTIMENTS}
_ASPECT_LOOKUP = {value.lower(): value for value in ASPECTS}
_URGENCY_LOOKUP = {value.lower(): value for value in URGENCY_LEVELS}

JEV_QUESTIONS = {
    "sentiment": {
        "type": "choice",
        "instructions": (
            "Classify the overall sentiment of this student feedback. "
            "Feedback may be in English, Hindi, Tamil, Hinglish, or Tanglish. "
            "Complaints about broken, damaged, or not working items (e.g. odanjuduchu, tut gaya) are Negative."
        ),
        "criteria": {
            "Positive": "Praise, appreciation, good experience, satisfaction",
            "Negative": "Complaints, dissatisfaction, issues, outages, broken/damaged furniture or facilities (e.g. table odanjuduchu, chair broken), poor quality",
            "Neutral": "Informational updates, factual inquiries, neutral statements, fee receipts",
        },
    },
    "aspect": {
        "type": "choice",
        "instructions": "Classify the primary campus aspect addressed by this feedback.",
        "criteria": {
            "Academics": "Courses, professors, exams, grading, teaching quality, syllabus, labs",
            "Hostel": "Hostel room stay, dorms, residential blocks, hostel warden (only when explicitly about hostel living)",
            "Food": "Mess, canteen, cafeteria, food quality, hygiene, meals, dining",
            "Infrastructure": "Classrooms, tables, chairs, desks, benches, furniture, equipment, campus Wi-Fi, library, buildings, roads, transport (e.g. table odanjuduchu, broken furniture, fan kharab)",
            "Admin": "Office staff, fees, admissions, certificates, administration, scheduling",
        },
    },
    "urgency": {
        "type": "choice",
        "instructions": "Determine the urgency level of the feedback.",
        "criteria": {
            "High": "Safety hazards, health risks, prolonged outages, severe disruption",
            "Medium": "Recurring or moderate issues needing timely resolution (e.g. broken classroom tables, fans)",
            "Low": "Minor complaints, positive feedback, or general suggestions",
        },
    },
}


def generate_jev_theme(aspect: str, sentiment: str, raw_text: str) -> str:
    """Generate a concise 3-5 word actionable English summary from Jev choices."""
    aspect_clean = aspect if aspect in ASPECTS else "Campus"
    sent_clean = sentiment if sentiment in SENTIMENTS else "Neutral"

    lower_raw = raw_text.lower()
    if any(k in lower_raw for k in ("table", "chair", "bench", "desk", "furniture", "odanjuduchu", "odanjiruchu", "tut gaya", "toot gaya")):
        return "Repair broken campus furniture"
    if "wifi" in lower_raw or "wi-fi" in lower_raw or "internet" in lower_raw:
        return "Restore Wi-Fi connectivity"
    if "water" in lower_raw or "thanni" in lower_raw or "paani" in lower_raw or "pani" in lower_raw:
        return "Restore clean water supply"
    if "food" in lower_raw or "sapadu" in lower_raw or "khana" in lower_raw or "mess" in lower_raw:
        return "Improve mess food quality"
    if "light" in lower_raw or "fan" in lower_raw or "electricity" in lower_raw or "bijli" in lower_raw:
        return "Repair electrical facilities"
    if "prof" in lower_raw or "teach" in lower_raw or "class" in lower_raw:
        return "Appreciate teaching methods" if sent_clean == "Positive" else "Address academic concerns"

    if sent_clean == "Positive":
        return f"Maintain high quality {aspect_clean.lower()}"
    if sent_clean == "Negative":
        return f"Address {aspect_clean.lower()} complaints"
    return f"Review {aspect_clean.lower()} feedback"


def analyze_feedback_jev(
    feedback_text: str,
    *,
    api_key: str | None = None,
    endpoint: str | None = None,
    model: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Classify student feedback using the Jev System One decision engine.

    Returns:
        dict with keys: 'sentiment', 'aspect', 'urgency', 'theme', 'engine' ('jev')
        or {'error': '...'} on failure.
    """
    if not isinstance(feedback_text, str) or not feedback_text.strip():
        raise ValueError("Feedback text must be a non-empty string.")

    cleaned_text = feedback_text.strip()

    resolved_key = (
        api_key
        or os.getenv("JEV_API_KEY")
        or os.getenv("OPENCODE_API_KEY")
        or os.getenv("TYPESAFE_API_KEY")
    )
    if not resolved_key or not str(resolved_key).strip():
        return {
            "error": (
                "JEV API key not configured. Set JEV_API_KEY or OPENCODE_API_KEY in .env "
                "or enter your key in the sidebar JEV Settings."
            )
        }

    resolved_endpoint = (
        endpoint
        or os.getenv("JEV_ENDPOINT")
        or os.getenv("OPENCODE_JEV_ENDPOINT")
        or DEFAULT_JEV_ENDPOINT
    ).strip()

    resolved_model = (model or os.getenv("JEV_MODEL") or DEFAULT_JEV_MODEL).strip()

    payload = {
        "model": resolved_model,
        "state": cleaned_text,
        "questions": JEV_QUESTIONS,
    }

    headers = {
        "Authorization": f"Bearer {resolved_key.strip()}",
        "Content-Type": "application/json",
    }

    try:
        if client is not None:
            response = client.post(resolved_endpoint, headers=headers, json=payload, timeout=timeout)
        else:
            with httpx.Client(timeout=timeout) as http_client:
                response = http_client.post(resolved_endpoint, headers=headers, json=payload)

        if response.status_code != 200:
            return {
                "error": f"JEV API returned HTTP {response.status_code}: {response.text[:200]}"
            }

        data = response.json()
        answers = data.get("answers", {})

        raw_sent = str(answers.get("sentiment", {}).get("choice") or "").strip().lower()
        sentiment = _SENTIMENT_LOOKUP.get(raw_sent, "Neutral")

        raw_aspect = str(answers.get("aspect", {}).get("choice") or "").strip().lower()
        aspect = _ASPECT_LOOKUP.get(raw_aspect, "Admin")

        raw_urgency = str(answers.get("urgency", {}).get("choice") or "").strip().lower()
        urgency = _URGENCY_LOOKUP.get(raw_urgency, "Low")

        theme = generate_jev_theme(aspect, sentiment, cleaned_text)

        return {
            "sentiment": sentiment,
            "aspect": aspect,
            "urgency": urgency,
            "theme": theme,
            "engine": "jev",
        }
    except Exception as exc:
        return {"error": f"JEV API request failed: {exc}"}
