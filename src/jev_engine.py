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
_ASPECT_LOOKUP.update({
    "admin": "Admin & Accounts",
    "accounts": "Admin & Accounts",
    "finance": "Admin & Accounts",
    "electrical": "Electrical & Plumbing",
    "plumbing": "Electrical & Plumbing",
    "wifi": "Internet & IT",
    "internet": "Internet & IT",
    "it": "Internet & IT",
    "bus": "Transport",
    "prof": "Faculty",
    "professor": "Faculty",
    "infra": "Infrastructure",
    "classroom": "Classroom",
    "classrooms": "Classroom",
    "class": "Classroom",
    "sports": "Sports & Gymnasium",
    "gym": "Sports & Gymnasium",
    "gymnasium": "Sports & Gymnasium",
    "medical": "Medical & Health",
    "health": "Medical & Health",
    "clinic": "Medical & Health",
    "doctor": "Medical & Health",
    "security": "Security & Safety",
    "safety": "Security & Safety",
    "guard": "Security & Safety",
})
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
        "instructions": "Classify the primary campus aspect addressed by this feedback into one of the 14 predefined aspects.",
        "criteria": {
            "Food": "Mess food, canteen, cafeteria, meal quality, hygiene, dining, breakfast, lunch, dinner",
            "Hostel": "Hostel room living, dorm stay, roommate issues, night curfew, dorm rules, warden",
            "Academics": "Courses, syllabus coverage, timetable clash, exams, grading, attendance tracking",
            "Faculty": "Professors, teaching quality, teacher attitude, rude behavior, lecture clarity, doubts",
            "Infrastructure": "General campus buildings, furniture, tables, chairs, civil structures, campus roads",
            "Electrical & Plumbing": "Lights, ceiling fans, AC, power outages, water supply, washrooms, flush, taps, geysers",
            "Internet & IT": "Campus/Hostel Wi-Fi, LAN connectivity, college ERP/LMS portal, lab computer network",
            "Library": "Library books, study hall silence, book availability, digital library portal",
            "Transport": "College buses, shuttles, bus delays, overcrowding, campus parking",
            "Admin & Accounts": "Fees, tuition receipts, scholarships, ID cards, certificates, administrative offices",
            "Classroom": "Lecture halls, smartboards, classroom projectors, blackboard, classroom benches, classroom leaks",
            "Sports & Gymnasium": "Gym, fitness center, playground, sports equipment, athletic courts, sports coach",
            "Medical & Health": "Campus clinic, health center, dispensary, doctor availability, first aid, medicines",
            "Security & Safety": "Campus guards, security gates, CCTV cameras, night safety, trespassing, theft",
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
    aspect_clean = _ASPECT_LOOKUP.get(str(aspect).strip().lower(), aspect if aspect in ASPECTS else "Infrastructure")
    sent_clean = sentiment if sentiment in SENTIMENTS else "Neutral"

    lower_raw = raw_text.lower()
    if any(k in lower_raw for k in ("table", "chair", "bench", "desk", "furniture", "odanjuduchu", "odanjiruchu", "tut gaya", "toot gaya")):
        return "Repair broken campus furniture"
    if "wifi" in lower_raw or "wi-fi" in lower_raw or "internet" in lower_raw:
        return "Restore Wi-Fi connectivity"
    if "flush" in lower_raw or "tap" in lower_raw or "water" in lower_raw or "thanni" in lower_raw or "paani" in lower_raw or "pani" in lower_raw:
        return "Restore plumbing & water supply"
    if "food" in lower_raw or "sapadu" in lower_raw or "khana" in lower_raw or "mess" in lower_raw:
        return "Improve mess food quality"
    if "light" in lower_raw or "fan" in lower_raw or "electricity" in lower_raw or "bijli" in lower_raw:
        return "Repair electrical facilities"
    if "prof" in lower_raw or "teach" in lower_raw or "faculty" in lower_raw:
        return "Appreciate teaching methods" if sent_clean == "Positive" else "Address faculty grievance"
    if "bus" in lower_raw or "transport" in lower_raw:
        return "Improve campus transport service"
    if "fee" in lower_raw or "receipt" in lower_raw:
        return "Resolve fee & account issues"
    if any(k in lower_raw for k in ("classroom", "class room", "lecture hall", "smartboard", "projector")):
        return "Fix classroom facilities"
    if any(k in lower_raw for k in ("gym", "gymnasium", "sports", "playground", "court", "badminton", "cricket")):
        return "Improve sports & gym facilities"
    if any(k in lower_raw for k in ("clinic", "health", "doctor", "medical", "dispensary", "medicine", "first aid")):
        return "Address campus medical services"
    if any(k in lower_raw for k in ("security", "guard", "safety", "cctv", "gate", "theft", "stolen")):
        return "Enhance campus safety & security"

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
        aspect_val = _ASPECT_LOOKUP.get(raw_aspect, "Infrastructure")

        from src.llm_engine import parse_aspect_list
        detected_aspects = [aspect_val]
        # Enrich multi-aspects from text if obvious secondary aspect is present
        lower_t = cleaned_text.lower()
        if aspect_val == "Faculty" and any(w in lower_t for w in ("academics", "course", "syllabus", "subject", "teach")):
            detected_aspects.append("Academics")
        elif aspect_val == "Hostel" and any(w in lower_t for w in ("wifi", "internet", "net")):
            detected_aspects.append("Internet & IT")
        elif aspect_val == "Hostel" and any(w in lower_t for w in ("water", "tap", "bathroom", "plumbing", "fan", "light")):
            detected_aspects.append("Electrical & Plumbing")
        elif aspect_val == "Library" and any(w in lower_t for w in ("ac", "air conditioning", "fan", "light")):
            detected_aspects.append("Electrical & Plumbing")
        elif aspect_val == "Classroom" and any(w in lower_t for w in ("leak", "wall", "ceiling", "building", "infra")):
            detected_aspects.append("Infrastructure")
        elif aspect_val == "Classroom" and any(w in lower_t for w in ("projector", "fan", "light", "ac", "electrical")):
            detected_aspects.append("Electrical & Plumbing")
        elif aspect_val == "Infrastructure" and any(w in lower_t for w in ("classroom", "class", "lecture")):
            detected_aspects.append("Classroom")

        aspects = parse_aspect_list(detected_aspects)
        aspect = aspects[0]

        raw_urgency = str(answers.get("urgency", {}).get("choice") or "").strip().lower()
        urgency = _URGENCY_LOOKUP.get(raw_urgency, "Low")

        theme = generate_jev_theme(aspect, sentiment, cleaned_text)

        return {
            "sentiment": sentiment,
            "aspect": aspect,
            "aspects": aspects,
            "urgency": urgency,
            "theme": theme,
            "engine": "jev",
        }
    except Exception as exc:
        err_str = str(exc)
        if "getaddrinfo" in err_str or "11001" in err_str:
            return {
                "error": (
                    f"JEV API request failed: [Errno 11001] getaddrinfo failed. "
                    f"Cannot resolve hostname for '{resolved_endpoint}'. "
                    "Please check your internet connection or switch to 🤖 LLM Mode (Local Ollama) to run 100% offline."
                )
            }
        return {"error": f"JEV API request failed: {exc}"}
