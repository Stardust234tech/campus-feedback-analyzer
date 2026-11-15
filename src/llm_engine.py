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
ASPECTS = (
    "Food",
    "Hostel",
    "Academics",
    "Faculty",
    "Infrastructure",
    "Electrical & Plumbing",
    "Internet & IT",
    "Library",
    "Transport",
    "Admin & Accounts",
)
URGENCY_LEVELS = ("Low", "Medium", "High")

_SENTIMENT_LOOKUP = {value.lower(): value for value in SENTIMENTS}
_ASPECT_LOOKUP = {
    value.lower(): value for value in ASPECTS
}
# Helpful aliases for legacy/shorthand matches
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
    "teachers": "Faculty",
    "teacher": "Faculty",
})
_URGENCY_LOOKUP = {value.lower(): value for value in URGENCY_LEVELS}

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

SYSTEM_PROMPT = """You are an AI campus feedback classifier.
The student feedback may be written in:
- English
- Hindi (Devanagari script or Hinglish / Roman script, e.g., 'khana' = food, 'acha' = good, 'nhi'/'nahi' = not, 'paani' = water, 'padhate' = teach, 'tut gaya' = broke)
- Tamil (Tamil script or Tanglish / Roman script, e.g., 'sapadu' = food, 'nalla' = good, 'ille'/'illa' = not, 'romba' = very, 'thanni' = water, 'teach panranga' = teach, 'odanjuduchu' / 'odanjiruchu' = broke)
- Code-mixed text (mixing English with Hindi or Tamil words).

Understand Romanized Hindi (Hinglish) and Romanized Tamil (Tanglish) vocabulary and polarity carefully without hallucinating:
- Positive examples: 'professors romba nalla teach panranga' / 'bohot acha padhate hain' -> Positive, Faculty
- Negative examples: 'sapadu nalla ille' / 'khana acha nhi hain' -> Negative, Food
- Broken/damage furniture complaints: 'table odanjuduchu' / 'chair tut gaya' -> Negative sentiment, Infrastructure
- Electrical/water complaints: 'fan kharab' / 'light not working' / 'flush not working' -> Negative, Electrical & Plumbing
- Rude behavior/teaching: 'faculty is rude' / 'professor rushed syllabus' -> Negative, Faculty

Analyze the feedback and classify it strictly into the following JSON fields:
- sentiment: Must be exactly one of "Positive", "Negative", or "Neutral". Broken or damaged equipment/furniture complaints are Negative.
- aspect: Must be exactly one of the 10 predefined campus aspects:
  * "Food" (mess food, canteens, cafeterias, meal quality, hygiene, dining)
  * "Hostel" (dorms, hostel room stay, roommate issues, night curfew, dorm rules)
  * "Academics" (courses, syllabus, attendance, timetable, curriculum, exams, grading)
  * "Faculty" (professors, teaching clarity, teacher attitude, lectures, doubts)
  * "Infrastructure" (classrooms, furniture, tables, chairs, desks, benches, campus buildings, roads)
  * "Electrical & Plumbing" (fans, lights, AC, power outages, water supply, washrooms, flush, taps)
  * "Internet & IT" (Wi-Fi, LAN, college portal, lab computers, network downtime)
  * "Library" (library books, quiet study hall, digital resources, access)
  * "Transport" (college buses, vans, shuttles, campus parking)
  * "Admin & Accounts" (fees, receipts, ID cards, certificates, scholarships, office administration)
- urgency: Must be exactly one of "Low", "Medium", or "High" (High for safety, health, prolonged outages, or severe disruption; Medium for recurring/moderate issues; Low for minor complaints or positive feedback).
- theme: A concise 3-5 word actionable summary written in English, regardless of the input language (e.g. 'Repair broken campus furniture').

Output ONLY a valid JSON object matching the required schema."""


CAMPUS_HOSTELS: list[str] = [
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
]


OCCURRENCE_TIMEFRAME_OPTIONS: list[str] = [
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


ASPECT_FOLLOWUP_QUESTIONS: dict[str, list[dict[str, Any]]] = {
    "Faculty": [
        {"key": "faculty_name", "label": "Faculty Name", "type": "text", "placeholder": "e.g. Dr. Ramesh Kumar"},
        {"key": "faculty_dept", "label": "Faculty Department", "type": "text", "placeholder": "e.g. Computer Science & Engineering"},
        {"key": "subject_name", "label": "Course / Subject Name", "type": "text", "placeholder": "e.g. Data Structures & Algorithms"},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "grievance_nature", "label": "Specific Nature of Issue", "type": "select", "options": ["Rude / unprofessional behavior", "Teaching clarity / pace issue", "Attendance discrepancy", "Biased / delayed grading", "Other"]},
    ],
    "Food": [
        {"key": "mess_hostel", "label": "Mess / Hostel Dining Facility", "type": "select", "options": [*CAMPUS_HOSTELS, "Campus Central Canteen / Food Court", "Tech Park Food Court", "Other Campus Canteen"]},
        {"key": "meal_type", "label": "Meal Type", "type": "select", "options": ["Breakfast", "Lunch", "Snacks", "Dinner", "All Meals"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "food_issue", "label": "Specific Food Issue", "type": "select", "options": ["Taste & preparation quality", "Stale / uncooked food", "Hygiene / foreign particle / pest", "Shortage of food", "Water cooler hygiene"]},
        {"key": "health_impact", "label": "Did this cause any sickness or health issue?", "type": "select", "options": ["No", "Yes - Mild stomach upset", "Yes - Severe / visited clinic"]},
    ],
    "Infrastructure": [
        {"key": "infra_hostel_or_building", "label": "Hostel / Campus Building", "type": "select", "options": [*CAMPUS_HOSTELS, "Academic / Tech Park Building", "Sports Complex", "Other Campus Facility"]},
        {"key": "damaged_item", "label": "Damaged Item or Structure", "type": "text", "placeholder": "e.g. Table #14, Student bench, Window pane, Door latch"},
        {"key": "room_number_area", "label": "Room / Hall / Location Details", "type": "text", "placeholder": "e.g. Room 402, 2nd Floor Corridor"},
        {"key": "timeframe", "label": "How long has this been broken / pending?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "damage_extent", "label": "Extent of Damage", "type": "select", "options": ["Completely broken / unusable", "Unstable / wobbly", "Minor damage / cosmetic crack"]},
    ],
    "Hostel": [
        {"key": "hostel_name", "label": "Hostel / Block Name", "type": "select", "options": CAMPUS_HOSTELS},
        {"key": "room_number", "label": "Room Number", "type": "text", "placeholder": "e.g. Room 312, 104-B"},
        {"key": "hostel_issue_type", "label": "Category of Hostel Concern", "type": "select", "options": ["Roommate conflict / change request", "Hostel cleanliness & common areas", "Curfew / in-time / gate pass rules", "Dorm maintenance visit needed", "Noise disturbance / quiet hours", "Other"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "warden_contacted", "label": "Have you contacted the warden/caretaker?", "type": "select", "options": ["Not yet", "Yes - Awaiting action", "Yes - No response received"]},
    ],
    "Electrical & Plumbing": [
        {"key": "elec_plumb_hostel", "label": "Hostel / Campus Facility", "type": "select", "options": [*CAMPUS_HOSTELS, "Academic / Department Lab", "Library Building", "Other Campus Facility"]},
        {"key": "elec_plumb_room", "label": "Room / Washroom / Lab Location", "type": "text", "placeholder": "e.g. Room 204, or 3rd Floor Washroom"},
        {"key": "fixture_type", "label": "Faulty Fixture / Appliance", "type": "select", "options": ["Ceiling Fan", "Tube light / bulb", "Air Conditioner (AC)", "Flush / toilet tank", "Water tap / shower", "Power socket / switch", "Water geyser / cooler"]},
        {"key": "fault_type", "label": "Type of Fault", "type": "select", "options": ["Completely dead / not turning on", "Water leakage / flooding", "Sparking / electrical burning smell", "Low water pressure / no water", "Making abnormal noise"]},
        {"key": "timeframe", "label": "How long or often has this fault occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
    ],
    "Academics": [
        {"key": "degree_sem", "label": "Degree & Semester", "type": "text", "placeholder": "e.g. B.Tech CSE 5th Semester"},
        {"key": "course_affected", "label": "Affected Subject or Course Code", "type": "text", "placeholder": "e.g. CS301 Database Systems"},
        {"key": "academic_issue", "label": "Category of Academic Grievance", "type": "select", "options": ["Timetable clash", "Syllabus not completed on time", "Attendance tracking discrepancy", "Exam scheduling clash", "Lab session shortage"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "rep_informed", "label": "Has Class Representative / HOD been informed?", "type": "select", "options": ["No", "Yes - In discussion", "Yes - Unresolved"]},
    ],
    "Internet & IT": [
        {"key": "net_hostel_or_area", "label": "Hostel / Campus Area", "type": "select", "options": [*CAMPUS_HOSTELS, "Academic Building / Tech Park", "Library", "Campus Grounds / Open Area"]},
        {"key": "network_name", "label": "Network or System Affected", "type": "select", "options": ["Campus-Student Wi-Fi", "Hostel Wi-Fi", "Lab LAN Connection", "Student ERP / LMS Portal", "Campus Email System"]},
        {"key": "device_type", "label": "Device Used", "type": "select", "options": ["Laptop (Windows/Mac/Linux)", "Mobile Phone (Android/iOS)", "Lab Desktop"]},
        {"key": "error_nature", "label": "Nature of Issue", "type": "select", "options": ["Cannot authenticate / captive portal error", "Connected without internet access", "Severely low speed / high latency", "Frequent disconnection"]},
        {"key": "timeframe", "label": "How long or often has this network issue occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
    ],
    "Library": [
        {"key": "lib_floor", "label": "Library Section / Floor", "type": "text", "placeholder": "e.g. Reference Section, 2nd Floor"},
        {"key": "book_info", "label": "Book Title / Accession Number (if applicable)", "type": "text", "placeholder": "e.g. Introduction to Algorithms (CLRS)"},
        {"key": "lib_issue", "label": "Library Grievance Type", "type": "select", "options": ["Book copy unavailable / out of stock", "Fine / return discrepancy", "Reading hall noise / lack of silence", "AC / lighting / plug point issue in study hall", "Digital library portal access error"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "lib_staff_contacted", "label": "Reported to Librarian on duty?", "type": "select", "options": ["No", "Yes"]},
    ],
    "Transport": [
        {"key": "bus_route", "label": "Bus Route Number or Shuttle Route", "type": "text", "placeholder": "e.g. Route 24 (Tambaram to Campus)"},
        {"key": "travel_direction", "label": "Direction of Travel", "type": "select", "options": ["Morning commute to campus", "Evening commute from campus", "Campus internal shuttle"]},
        {"key": "transport_issue", "label": "Specific Transport Issue", "type": "select", "options": ["Bus delayed / arrived late", "Severe overcrowding / no seats", "Skipped designated bus stop", "Driver rash driving / speed", "AC / mechanical failure"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "vehicle_number", "label": "Bus Registration / Fleet Number (if known)", "type": "text", "placeholder": "e.g. TN-09-AB-1234 or Fleet #12"},
    ],
    "Admin & Accounts": [
        {"key": "office_visited", "label": "Administrative Office Concerned", "type": "select", "options": ["Student Accounts / Fee Section", "Academic Admissions Cell", "Exam Controller / Result Section", "Scholarship & Aid Desk", "Registrar / General Office"]},
        {"key": "service_requested", "label": "Service or Document Requested", "type": "text", "placeholder": "e.g. Fee receipt, Bonafide certificate, Transcript, ID replacement"},
        {"key": "reference_no", "label": "Token / Application / Reference Number", "type": "text", "placeholder": "e.g. APP-2026-98124"},
        {"key": "timeframe", "label": "How long has this request been pending?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "admin_blocker", "label": "Response / Blocker Encountered", "type": "text", "placeholder": "e.g. Counter was closed / portal payment failed"},
    ],
}


def get_aspect_followup_questions(aspect: str) -> list[dict[str, Any]]:
    """Retrieve 5 structured follow-up questions tailored to the confirmed aspect."""
    cleaned = _ASPECT_LOOKUP.get(str(aspect).strip().lower(), "Infrastructure")
    return ASPECT_FOLLOWUP_QUESTIONS.get(cleaned, ASPECT_FOLLOWUP_QUESTIONS["Infrastructure"])


class FeedbackAnalysis(BaseModel):
    """Validated schema for structured student feedback analysis."""

    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(
        ...,
        description="Overall sentiment expressed in the student feedback.",
    )
    aspect: Literal[
        "Food",
        "Hostel",
        "Academics",
        "Faculty",
        "Infrastructure",
        "Electrical & Plumbing",
        "Internet & IT",
        "Library",
        "Transport",
        "Admin & Accounts",
    ] = Field(
        ...,
        description="Primary campus aspect addressed by the feedback from the 10 predefined categories.",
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
    llm_kwargs = {k: v for k, v in kwargs.items() if k not in ("api_key", "endpoint")}
    result = analyze_feedback(feedback_text, **llm_kwargs)
    if isinstance(result, dict) and "error" not in result:
        result["engine"] = "llm"
    return result
