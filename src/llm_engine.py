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
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from src.query_validator import (
    is_keystroke_gibberish,
    is_out_of_domain,
    validate_feedback_query,
)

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
    "Classroom",
    "Sports & Gymnasium",
    "Medical & Health",
    "Security & Safety",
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
    "infra": "Infrastructure",
    # Classroom aliases
    "classroom": "Classroom",
    "classrooms": "Classroom",
    "class": "Classroom",
    "classes": "Classroom",
    "lecture hall": "Classroom",
    "lecture halls": "Classroom",
    "smartboard": "Classroom",
    "blackboard": "Classroom",
    "whiteboard": "Classroom",
    # Sports & Gymnasium aliases
    "sports": "Sports & Gymnasium",
    "gym": "Sports & Gymnasium",
    "gymnasium": "Sports & Gymnasium",
    "fitness": "Sports & Gymnasium",
    "playground": "Sports & Gymnasium",
    "ground": "Sports & Gymnasium",
    "court": "Sports & Gymnasium",
    "athletics": "Sports & Gymnasium",
    # Medical & Health aliases
    "medical": "Medical & Health",
    "health": "Medical & Health",
    "clinic": "Medical & Health",
    "dispensary": "Medical & Health",
    "hospital": "Medical & Health",
    "doctor": "Medical & Health",
    "nurse": "Medical & Health",
    "first aid": "Medical & Health",
    "medicine": "Medical & Health",
    # Security & Safety aliases
    "security": "Security & Safety",
    "safety": "Security & Safety",
    "guard": "Security & Safety",
    "guards": "Security & Safety",
    "gate": "Security & Safety",
    "cctv": "Security & Safety",
    "theft": "Security & Safety",
    "harassment": "Security & Safety",
})
_URGENCY_LOOKUP = {value.lower(): value for value in URGENCY_LEVELS}

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_aspect_list(value: Any, max_items: int = 3) -> list[str]:
    """Parse and normalize an aspect or list of aspects to 1-3 valid campus aspects.

    Supports strings, JSON array strings, comma/semicolon delimited strings, and sequences.
    Always returns between 1 and `max_items` valid aspects from `ASPECTS`.
    """
    if value is None:
        return ["Infrastructure"]

    raw_items: list[Any] = []
    if isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    elif isinstance(value, str):
        cleaned = value.strip()
        if cleaned.startswith("[") and cleaned.endswith("]"):
            try:
                loaded = json.loads(cleaned)
                if isinstance(loaded, list):
                    raw_items = loaded
            except Exception:
                pass
        if not raw_items:
            parts = re.split(r"[,;/]+", cleaned)
            raw_items = [p.strip() for p in parts if p.strip()]

    matched: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            continue
        c = item.strip().lower()
        canonical = _ASPECT_LOOKUP.get(c)
        if canonical and canonical in ASPECTS and canonical not in matched:
            matched.append(canonical)
            if len(matched) >= max_items:
                break

    if not matched and isinstance(value, str):
        c = value.strip().lower()
        if c in _ASPECT_LOOKUP:
            matched.append(_ASPECT_LOOKUP[c])

    return matched if matched else ["Infrastructure"]


def refine_sentiment_by_linguistic_cues(text: str, current_sentiment: str = "Neutral") -> str:
    """Refine sentiment for low-resource or agglutinative scripts (Tamil, Hindi)
    where small local LLMs frequently misclassify positive/neutral statements as negative.
    """
    if not text or not isinstance(text, str):
        return current_sentiment

    t = text.lower()

    # Tamil native cues (Unicode-only, won't match English/Hinglish/Tanglish)
    ta_negative_cues = [
        "இல்லை", "வராமல்", "தாமதமாகிறது", "தாமதம்", "பழுதாகி", "கசிவு",
        "வேலை செய்யவில்லை", "மோசம்", "பழுது", "மோசமான", "பிரச்சனை", "கடினம்"
    ]
    ta_positive_cues = [
        "பயனுள்ளதாக", "புரிய வைத்தார்", "புரியவைத்தார்", "தெளிவாகவும்", "பொறுமையாகவும்",
        "தெளிவாக", "பொறுமையாக", "சீராக", "நன்றாக", "சிறப்பாக", "பயனுள்ளது"
    ]
    ta_neutral_cues = [
        "வழங்கப்பட்டது", "வெளியிடப்பட்டுள்ளது", "அறிவிக்கப்பட்டுள்ளது", "பதிவு செய்யப்பட்டுள்ளது",
        "விநியோகிக்கப்பட்டது", "முடிவுகள் மற்றும் மதிப்பெண்"
    ]

    # Hindi native cues (Unicode-only)
    hi_negative_cues = [
        "नहीं आ रहा", "काम नहीं कर रही", "खराब", "बासी", "धीमी गति", "शोर",
        "तबीयत खराब", "नहीं आ रही है", "गंदा", "गंदगी", "टूट"
    ]
    hi_positive_cues = [
        "सरल उदाहरणों", "बहुत अच्छा", "तेजी से चल", "तेजी से चल रहे", "शांतिपूर्ण",
        "उत्कृष्ट", "बेहतरीन", "मददगार", "सराहनीय", "सुविधाजनक"
    ]
    hi_neutral_cues = [
        "जारी कर दी गई", "प्राप्त कर ली गई", "पंजीकरण की अंतिम तिथि", "घोषित की गई",
        "प्रदान किया गया"
    ]

    for cue in ta_negative_cues + hi_negative_cues:
        if cue in t:
            return "Negative"
    for cue in ta_positive_cues + hi_positive_cues:
        if cue in t:
            return "Positive"
    for cue in ta_neutral_cues + hi_neutral_cues:
        if cue in t:
            return "Neutral"
    return current_sentiment


def detect_explicit_keyword_aspects(text: str) -> list[str]:
    """Return campus aspects explicitly signaled by unambiguous domain keywords in text."""
    if not text or not isinstance(text, str):
        return []
    t = text.lower()
    explicit_priorities = [
        ("Faculty", ["faculty", "professor", "professors", "prof", "teacher", "teachers", "lecturer", "प्रोफेसर", "शिक्षक", "பேராசிரியர்", "ஆசிரியர்"]),
        ("Food", ["mess", "canteen", "cafeteria", "khana", "sapadu", "dining hall", "खाना", "சாப்பாடு", "உணவக", "உணவு"]),
        ("Library", ["library", "librarian", "reading hall", "पुस्तकालय", "लाइब्रेरी", "நூலக"]),
        ("Classroom", ["classroom", "classrooms", "lecture hall", "blackboard", "whiteboard", "smartboard", "क्लासरूम", "வகுப்பறை"]),
        ("Transport", ["bus", "shuttle", "commute", "बस", "பேருந்து"]),
        ("Medical & Health", ["clinic", "doctor", "health center", "ambulance", "hospital", "dispensary", "மருத்துவ"]),
        ("Sports & Gymnasium", ["gym", "gymnasium", "workout", "fitness center", "cricket ground", "football ground", "விளையாட்டு"]),
        ("Security & Safety", ["security guard", "campus guard", "cctv", "ragging", "night patrol", "பாதுகாப்பு"]),
        ("Hostel", ["hostel", "hostels", "dorm", "dorms", "warden", "roommate", "हॉस्टल", "छात्रावास", "விடுதி"]),
        ("Internet & IT", ["wifi", "wi-fi", "internet", "lan connection", "campus portal", "कम्प्यूटर", "कंप्यूटर", "इंटरनेट", "இணைய", "கணினி", "நெட்வொர்க்", "வைஃபை"]),
        ("Electrical & Plumbing", ["plumbing", "pipe leak", "water tap", "washroom tap", "ceiling fan", "geyser", "बिजली", "पंखा", "स्ट्रीट लाइट", "पानी", "बाथरूम", "மின்விசிறி", "குழாய்", "தண்ணீர்"]),
        ("Admin & Accounts", ["fee receipt", "fees counter", "scholarship desk", "bonafide certificate", "accounts office", "hall ticket", "फीस", "चालान", "रसीद", "पंजीकरण", "கட்டண", "ரசீது", "நிர்வாக", "அலுவலக"]),
        ("Academics", ["exam timetable", "syllabus", "semester exam", "curriculum", "परीक्षा", "पाठ्यक्रम", "தேர்வு", "மதிப்பெண்", "பாடம்", "பாடங்க"]),
        ("Infrastructure", ["सड़क", "ஆய்வக"]),
    ]

    matched_priorities: list[str] = []
    for aspect_name, keywords in explicit_priorities:
        for kw in keywords:
            if re.match(r'^[a-zA-Z0-9\s\-]+$', kw):
                if re.search(r'\b' + re.escape(kw) + r'\b', t):
                    if aspect_name not in matched_priorities:
                        matched_priorities.append(aspect_name)
                    break
            else:
                if kw in t:
                    if aspect_name not in matched_priorities:
                        matched_priorities.append(aspect_name)
                    break
    return matched_priorities


def anchor_aspect_by_keywords(text: str, current_aspects: Any = None) -> list[str]:
    """Ensure explicit mentions of campus aspect keywords are prioritized as primary aspect(s)."""
    base_aspects = parse_aspect_list(current_aspects)
    matched_priorities = detect_explicit_keyword_aspects(text)
    if matched_priorities:
        combined = matched_priorities + [a for a in base_aspects if a not in matched_priorities]
        return combined[:3]
    return base_aspects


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
- Classroom complaints: 'leaking wall in class' / 'projector not working in classroom' -> Negative, Classroom

Analyze the feedback and classify it strictly into the following JSON fields:
- sentiment: Must be exactly one of "Positive", "Negative", or "Neutral". Broken or damaged equipment/furniture complaints are Negative.
- aspects: A JSON array of 1 to 3 applicable campus aspects (most relevant first), chosen strictly from the 14 predefined campus aspects:
  * "Faculty" (professors, teaching clarity, teacher attitude, lectures, doubts)
  * "Academics" (courses, syllabus, attendance, timetable, curriculum, exams, grading)
  * "Hostel" (dorms, hostel room stay, roommate issues, night curfew, dorm rules)
  * "Food" (mess food, canteens, cafeterias, meal quality, hygiene, dining)
  * "Infrastructure" (general campus buildings, roads, civil structures, campus grounds)
  * "Electrical & Plumbing" (fans, lights, AC, power outages, water supply, washrooms, flush, taps)
  * "Internet & IT" (Wi-Fi, LAN, college portal, lab computers, network downtime)
  * "Library" (library books, quiet study hall, digital resources, access)
  * "Transport" (college buses, vans, shuttles, campus parking)
  * "Admin & Accounts" (fees, receipts, ID cards, certificates, scholarships, office administration)
  * "Classroom" (lecture halls, classroom facilities, desks/benches in class, projectors, smartboards, class acoustics)
  * "Sports & Gymnasium" (gym equipment, sports grounds, athletic courts, indoor sports, physical fitness)
  * "Medical & Health" (health center, campus clinic, doctor availability, emergency medicines, first aid)
  * "Security & Safety" (campus guards, entry gates, CCTV coverage, harassment prevention, night safety)
  (Examples with multiple aspects: 'professors teach well' -> ["Faculty", "Academics"]; 'leaking wall in class' -> ["Classroom", "Infrastructure", "Electrical & Plumbing"]; 'projector not working in classroom' -> ["Classroom", "Electrical & Plumbing"]; 'hostel wifi is down' -> ["Hostel", "Internet & IT"]; 'library AC broken' -> ["Library", "Electrical & Plumbing"]).
- aspect: The single primary campus aspect (must match the first item in 'aspects').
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


CAMPUS_DEPARTMENTS: list[str] = [
    "Computer Science & Engineering (CSE)",
    "Information Technology (IT)",
    "Electronics & Communication (ECE)",
    "Electrical & Electronics (EEE)",
    "Mechanical Engineering",
    "Civil Engineering",
    "Biotechnology",
    "Management & Business (MBA/BBA)",
    "Science & Humanities",
]


DEPARTMENT_SUBJECTS: dict[str, list[str]] = {
    "Computer Science & Engineering (CSE)": [
        "Data Structures & Algorithms",
        "Operating Systems",
        "Database Management Systems (DBMS)",
        "Machine Learning & Artificial Intelligence",
        "Computer Networks",
        "Software Engineering",
        "Theory of Computation",
        "Compiler Design",
        "Object Oriented Programming (Java/C++)",
        "Web Technologies & Full Stack Development",
        "Other CSE Elective",
    ],
    "Information Technology (IT)": [
        "Information Security & Cryptography",
        "Cloud Computing Architecture",
        "Mobile Application Development",
        "Data Warehousing & Data Mining",
        "Software Testing & Quality Assurance",
        "Web Services & API Design",
        "Internet of Things (IoT)",
        "Other IT Elective",
    ],
    "Electronics & Communication (ECE)": [
        "Digital Electronics & Logic Design",
        "Signals & Systems",
        "Microprocessors & Microcontrollers",
        "Analog Electronic Circuits",
        "Digital Communication Systems",
        "VLSI Design & Embedded Systems",
        "Electromagnetic Fields & Waves",
        "Other ECE Elective",
    ],
    "Electrical & Electronics (EEE)": [
        "Electrical Machines (AC & DC)",
        "Power Systems Analysis & Protection",
        "Control Systems Engineering",
        "Power Electronics & Drives",
        "Electric Circuit Theory",
        "Renewable Energy & Smart Grids",
        "High Voltage Engineering",
        "Other EEE Elective",
    ],
    "Mechanical Engineering": [
        "Thermodynamics & Heat Transfer",
        "Fluid Mechanics & Machinery",
        "Kinematics & Dynamics of Machinery",
        "Manufacturing Technology & Metallurgy",
        "Mechanics of Materials / Strength of Materials",
        "CAD/CAM & Industrial Automation",
        "Automobile & IC Engines",
        "Other Mechanical Elective",
    ],
    "Civil Engineering": [
        "Concrete Technology & Cement Chemistry",
        "Structural Analysis & Design",
        "Geotechnical & Soil Mechanics",
        "Fluid Mechanics & Hydraulics",
        "Surveying & Geomatics Engineering",
        "Transportation & Highway Engineering",
        "Environmental Engineering & Waste Management",
        "Other Civil Elective",
    ],
    "Biotechnology": [
        "Microbiology & Industrial Fermentation",
        "Biochemistry & Biophysics",
        "Cell & Molecular Biology",
        "Genetic Engineering & Recombinant DNA",
        "Bioprocess Engineering",
        "Immunology & Medical Biotechnology",
        "Bioinformatics & Computational Biology",
        "Other Biotech Elective",
    ],
    "Management & Business (MBA/BBA)": [
        "Financial Accounting & Managerial Finance",
        "Marketing Management",
        "Human Resource Management (HRM)",
        "Organizational Behavior",
        "Business Law & Ethics",
        "Operations & Supply Chain Management",
        "Strategic Management",
        "Other Management Elective",
    ],
    "Science & Humanities": [
        "Engineering Mathematics I & II",
        "Engineering Physics",
        "Engineering Chemistry",
        "Professional Communication & Technical English",
        "Environmental Studies",
        "Other Basic Science Elective",
    ],
}


ALL_CAMPUS_SUBJECTS: list[str] = sorted(
    list({subj for subjs in DEPARTMENT_SUBJECTS.values() for subj in subjs})
)


def get_subjects_for_department(department: str | None) -> list[str]:
    """Retrieve subjects tailored strictly to the respective department alone.

    Never returns general campus subjects across all departments.
    """
    if not department:
        return list(DEPARTMENT_SUBJECTS[CAMPUS_DEPARTMENTS[0]])
    dept_clean = str(department).strip()
    if dept_clean in DEPARTMENT_SUBJECTS:
        return list(DEPARTMENT_SUBJECTS[dept_clean])
    return list(DEPARTMENT_SUBJECTS[CAMPUS_DEPARTMENTS[0]])


ASPECT_FOLLOWUP_QUESTIONS: dict[str, list[dict[str, Any]]] = {
    "Faculty": [
        {"key": "faculty_name", "label": "Faculty Name", "type": "text", "placeholder": "e.g. Dr. Ramesh Kumar (or N/A)"},
        {"key": "faculty_dept", "label": "Faculty Department", "type": "select", "options": [*CAMPUS_DEPARTMENTS, "N/A - General / Inter-departmental"]},
        {"key": "subject_name", "label": "Course / Subject Name", "type": "select", "options": [*DEPARTMENT_SUBJECTS[CAMPUS_DEPARTMENTS[0]], "N/A - Not Subject Specific / General"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "grievance_nature", "label": "Specific Nature of Issue", "type": "select", "options": ["Rude / unprofessional behavior", "Teaching clarity / pace issue", "Attendance discrepancy", "Biased / delayed grading", "Other / N/A"]},
    ],
    "Food": [
        {"key": "mess_hostel", "label": "Mess / Hostel Dining Facility", "type": "select", "options": [*CAMPUS_HOSTELS, "Campus Central Canteen / Food Court", "Tech Park Food Court", "Other Campus Canteen", "N/A - Day Scholar / External Food Stall"]},
        {"key": "meal_type", "label": "Meal Type", "type": "select", "options": ["Breakfast", "Lunch", "Snacks", "Dinner", "All Meals", "N/A - Water Cooler / Packaged Snacks / General"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "food_issue", "label": "Specific Food Issue", "type": "select", "options": ["Taste & preparation quality", "Stale / uncooked food", "Hygiene / foreign particle / pest", "Shortage of food", "Water cooler hygiene", "Other / N/A"]},
        {"key": "health_impact", "label": "Did this cause any sickness or health issue?", "type": "select", "options": ["No", "Yes - Mild stomach upset", "Yes - Severe / visited clinic", "N/A - Not Applicable"]},
    ],
    "Infrastructure": [
        {"key": "infra_hostel_or_building", "label": "Hostel / Campus Building", "type": "select", "options": [*CAMPUS_HOSTELS, "Academic / Tech Park Building", "Sports Complex", "Other Campus Facility", "N/A - Open Campus Grounds / Roads"]},
        {"key": "damaged_item", "label": "Damaged Item or Structure", "type": "text", "placeholder": "e.g. Table #14, Student bench, Window pane, Door latch (or N/A)"},
        {"key": "room_number_area", "label": "Room / Hall / Location Details", "type": "text", "placeholder": "e.g. Room 402, 2nd Floor Corridor (or N/A)"},
        {"key": "timeframe", "label": "How long has this been broken / pending?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "damage_extent", "label": "Extent of Damage", "type": "select", "options": ["Completely broken / unusable", "Unstable / wobbly", "Minor damage / cosmetic crack", "N/A - Not Damaged / Cosmetic / General Concern"]},
    ],
    "Hostel": [
        {"key": "hostel_name", "label": "Hostel / Block Name", "type": "select", "options": [*CAMPUS_HOSTELS, "N/A - Day Scholar / Non-Resident"]},
        {"key": "room_number", "label": "Room Number", "type": "text", "placeholder": "e.g. Room 312, 104-B (or N/A for common areas)"},
        {"key": "hostel_issue_type", "label": "Category of Hostel Concern", "type": "select", "options": ["Roommate conflict / change request", "Hostel cleanliness & common areas", "Curfew / in-time / gate pass rules", "Dorm maintenance visit needed", "Noise disturbance / quiet hours", "Other / N/A"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "warden_contacted", "label": "Have you contacted the warden/caretaker?", "type": "select", "options": ["Not yet", "Yes - Awaiting action", "Yes - No response received", "N/A - Not Applicable"]},
    ],
    "Electrical & Plumbing": [
        {"key": "elec_plumb_hostel", "label": "Hostel / Campus Facility", "type": "select", "options": [*CAMPUS_HOSTELS, "Academic / Department Lab", "Library Building", "Other Campus Facility", "N/A - General Campus / Outdoor Pathways"]},
        {"key": "elec_plumb_room", "label": "Room / Washroom / Lab Location", "type": "text", "placeholder": "e.g. Room 204, or 3rd Floor Washroom (or N/A)"},
        {"key": "fixture_type", "label": "Faulty Fixture / Appliance", "type": "select", "options": ["Ceiling Fan", "Tube light / bulb", "Air Conditioner (AC)", "Flush / toilet tank", "Water tap / shower", "Power socket / switch", "Water geyser / cooler", "Other / N/A"]},
        {"key": "fault_type", "label": "Type of Fault", "type": "select", "options": ["Completely dead / not turning on", "Water leakage / flooding", "Sparking / electrical burning smell", "Low water pressure / no water", "Making abnormal noise", "Other / N/A"]},
        {"key": "timeframe", "label": "How long or often has this fault occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
    ],
    "Academics": [
        {"key": "degree_sem", "label": "Degree & Semester", "type": "text", "placeholder": "e.g. B.Tech 5th Semester (or N/A)"},
        {"key": "course_affected", "label": "Affected Subject or Course Code", "type": "select", "options": [*DEPARTMENT_SUBJECTS[CAMPUS_DEPARTMENTS[0]], "N/A - Not Course Specific / General Academic Issue"]},
        {"key": "academic_issue", "label": "Category of Academic Grievance", "type": "select", "options": ["Timetable clash", "Syllabus not completed on time", "Attendance tracking discrepancy", "Exam scheduling clash", "Lab session shortage", "Other / N/A"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "rep_informed", "label": "Has Class Representative / HOD been informed?", "type": "select", "options": ["No", "Yes - In discussion", "Yes - Unresolved", "N/A - Not Applicable"]},
    ],
    "Internet & IT": [
        {"key": "net_hostel_or_area", "label": "Hostel / Campus Area", "type": "select", "options": [*CAMPUS_HOSTELS, "Academic Building / Tech Park", "Library", "Campus Grounds / Open Area", "N/A - Campus-wide / Remote Access"]},
        {"key": "network_name", "label": "Network or System Affected", "type": "select", "options": ["Campus-Student Wi-Fi", "Hostel Wi-Fi", "Lab LAN Connection", "Student ERP / LMS Portal", "Campus Email System", "Other / N/A"]},
        {"key": "device_type", "label": "Device Used", "type": "select", "options": ["Laptop (Windows/Mac/Linux)", "Mobile Phone (Android/iOS)", "Lab Desktop", "Other / N/A"]},
        {"key": "error_nature", "label": "Nature of Issue", "type": "select", "options": ["Cannot authenticate / captive portal error", "Connected without internet access", "Severely low speed / high latency", "Frequent disconnection", "Other / N/A"]},
        {"key": "timeframe", "label": "How long or often has this network issue occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
    ],
    "Library": [
        {"key": "lib_floor", "label": "Library Section / Floor", "type": "text", "placeholder": "e.g. Reference Section, 2nd Floor (or N/A)"},
        {"key": "book_info", "label": "Book Title / Accession Number (if applicable)", "type": "text", "placeholder": "e.g. Introduction to Algorithms (CLRS) (or N/A if not a book issue)"},
        {"key": "lib_issue", "label": "Library Grievance Type", "type": "select", "options": ["Book copy unavailable / out of stock", "Fine / return discrepancy", "Reading hall noise / lack of silence", "AC / lighting / plug point issue in study hall", "Digital library portal access error", "Other / N/A"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "lib_staff_contacted", "label": "Reported to Librarian on duty?", "type": "select", "options": ["No", "Yes", "N/A - Not Applicable"]},
    ],
    "Transport": [
        {"key": "bus_route", "label": "Bus Route Number or Shuttle Route", "type": "text", "placeholder": "e.g. Route 24 (Tambaram to Campus) (or N/A if private/own vehicle)"},
        {"key": "travel_direction", "label": "Direction of Travel", "type": "select", "options": ["Morning commute to campus", "Evening commute from campus", "Campus internal shuttle", "N/A - Campus Parking / General Transport"]},
        {"key": "transport_issue", "label": "Specific Transport Issue", "type": "select", "options": ["Bus delayed / arrived late", "Severe overcrowding / no seats", "Skipped designated bus stop", "Driver rash driving / speed", "AC / mechanical failure", "Other / N/A"]},
        {"key": "timeframe", "label": "How long or often has this occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "vehicle_number", "label": "Bus Registration / Fleet Number (if known)", "type": "text", "placeholder": "e.g. TN-09-AB-1234 or Fleet #12 (or N/A)"},
    ],
    "Admin & Accounts": [
        {"key": "office_visited", "label": "Administrative Office Concerned", "type": "select", "options": ["Student Accounts / Fee Section", "Academic Admissions Cell", "Exam Controller / Result Section", "Scholarship & Aid Desk", "Registrar / General Office", "Other / N/A"]},
        {"key": "service_requested", "label": "Service or Document Requested", "type": "text", "placeholder": "e.g. Fee receipt, Bonafide certificate, Transcript, ID replacement (or N/A)"},
        {"key": "reference_no", "label": "Token / Application / Reference Number", "type": "text", "placeholder": "e.g. APP-2026-98124 (or N/A if none)"},
        {"key": "timeframe", "label": "How long has this request been pending?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "admin_blocker", "label": "Response / Blocker Encountered", "type": "text", "placeholder": "e.g. Counter was closed / portal payment failed (or N/A)"},
    ],
    "Classroom": [
        {"key": "class_building_room", "label": "Building & Room / Hall Number", "type": "text", "placeholder": "e.g. Tech Block A - Room 304, or Main Auditorium (or N/A)"},
        {"key": "class_issue_type", "label": "Primary Classroom Issue", "type": "select", "options": ["Projector / Audio-Visual setup failed", "Broken desks / chairs / benches", "Water seepage / leaking ceiling / damaged walls", "Air conditioning / ventilation / fan issue", "Dirty / uncleaned room & chalkboard", "Other / N/A"]},
        {"key": "class_timing_affected", "label": "Class Sessions Affected", "type": "select", "options": ["Morning lectures (8 AM - 12 PM)", "Afternoon lectures (1 PM - 5 PM)", "Evening labs / seminars", "All day long", "N/A - Not Session Specific"]},
        {"key": "timeframe", "label": "How long has this classroom issue persisted?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "lecture_disrupted", "label": "Has this disrupted ongoing lectures / exams?", "type": "select", "options": ["Yes - Classes had to be relocated", "Yes - Heavy disruption during lecture", "No - Manageable but inconvenient", "N/A - Not Applicable / No class in session"]},
    ],
    "Sports & Gymnasium": [
        {"key": "sports_facility", "label": "Sports Facility / Area", "type": "select", "options": ["Campus Gym / Fitness Center", "Football / Cricket Ground", "Basketball Court", "Badminton / Squash Indoor Court", "Athletics Track", "Swimming Pool", "Table Tennis / Indoor Games Area", "Other / N/A"]},
        {"key": "sports_issue", "label": "Specific Nature of Grievance", "type": "select", "options": ["Damaged / broken gym or sports equipment", "Unmaintained / waterlogged ground or court", "Shortage of equipment / balls / gear", "Lack of trainer / coach supervision", "Restricted access / unfair operational timings", "Other / N/A"]},
        {"key": "timeframe", "label": "How long or often has this issue occurred?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "equipment_name", "label": "Specific Equipment / Machine Involved (if applicable)", "type": "text", "placeholder": "e.g. Treadmill #3, Badminton net, Cricket pitch turf (or N/A)"},
        {"key": "sports_officer_contacted", "label": "Reported to Physical Education / Sports Officer?", "type": "select", "options": ["No", "Yes - Spoke with gym trainer", "Yes - Formal complaint submitted to Sports Director", "N/A - Not Applicable"]},
    ],
    "Medical & Health": [
        {"key": "clinic_location", "label": "Medical Facility Visited", "type": "select", "options": ["Campus Health Center / Clinic", "Hostel First Aid Post", "Emergency Ambulance Service", "Other / N/A"]},
        {"key": "medical_issue_category", "label": "Nature of Medical Concern", "type": "select", "options": ["Doctor / nurse not available during posted hours", "Essential medicines / first aid supplies out of stock", "Emergency response delay / ambulance unavailable", "Hygiene / cleanliness of clinic premises", "Inadequate diagnosis / treatment advice", "Other / N/A"]},
        {"key": "timeframe", "label": "When did this medical concern occur?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "urgency_context", "label": "Urgency / Severity of the Situation", "type": "select", "options": ["Critical emergency / required external hospitalization", "Moderate illness needing active medical care", "Minor first aid / regular consultation", "N/A - General Query / Routine Inspection"]},
        {"key": "escalation_status", "label": "Was the incident escalated to Chief Medical Officer / Dean?", "type": "select", "options": ["No", "Yes - Dean of Student Affairs alerted", "Yes - Case currently under review", "N/A - Not Applicable"]},
    ],
    "Security & Safety": [
        {"key": "security_location", "label": "Campus Location / Gate Involved", "type": "select", "options": ["Main Campus Entrance Gate", "Hostel Outer Boundary / Gate", "Parking Lot / Bike Stand", "Dark / Poorly Lit Pathway", "Tech Park / Academic Corridor", "Other Campus Perimeter", "N/A - General Campus / Off-campus vicinity"]},
        {"key": "security_concern_type", "label": "Nature of Security Grievance", "type": "select", "options": ["Trespassing / unauthorized persons on campus", "Poor lighting at night / unsafe pathway", "Harassment / intimidation / ragging concern", "Lost / stolen personal belongings or vehicle", "CCTV cameras non-functional / blind spots", "Rude / unhelpful guard behavior", "Other / N/A"]},
        {"key": "timeframe", "label": "How long or when did this security concern occur?", "type": "select", "options": OCCURRENCE_TIMEFRAME_OPTIONS},
        {"key": "reported_to_guard", "label": "Was the matter reported to on-duty Security Personnel?", "type": "select", "options": ["No", "Yes - Spoke with Chief Security Officer", "Yes - Security log entry recorded", "N/A - Not Applicable / Guard Not Present"]},
        {"key": "immediate_safety_risk", "label": "Is there an ongoing safety risk for other students?", "type": "select", "options": ["Yes - High immediate risk (requires urgent patrol)", "Moderate risk (needs timely intervention)", "No - Isolated / resolved incident", "N/A - Not Applicable"]},
    ],
}


def get_aspect_followup_questions(
    aspect: str,
    department: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve 5 structured follow-up questions tailored to the confirmed aspect and department."""
    cleaned = _ASPECT_LOOKUP.get(str(aspect).strip().lower(), "Infrastructure")
    base_qs = ASPECT_FOLLOWUP_QUESTIONS.get(cleaned, ASPECT_FOLLOWUP_QUESTIONS["Infrastructure"])

    target_dept = (
        str(department).strip()
        if (department and str(department).strip() in DEPARTMENT_SUBJECTS)
        else CAMPUS_DEPARTMENTS[0]
    )
    dept_subjects = get_subjects_for_department(target_dept)

    tailored_qs: list[dict[str, Any]] = []
    for q in base_qs:
        q_copy = dict(q)
        # Dynamically tailor subject options strictly based on the respective department alone
        if q_copy.get("key") == "subject_name":
            q_copy["options"] = [*dept_subjects, "N/A - Not Subject Specific / General"]
        elif q_copy.get("key") == "course_affected":
            q_copy["options"] = [*dept_subjects, "N/A - Not Course Specific / General Academic Issue"]
        if q_copy.get("key") == "faculty_dept" and department and department in CAMPUS_DEPARTMENTS:
            # Place student's own department first in dropdown for convenience
            other_depts = [d for d in CAMPUS_DEPARTMENTS if d != department]
            q_copy["options"] = [department, *other_depts, "N/A - General / Inter-departmental"]
        tailored_qs.append(q_copy)

    return tailored_qs


class FeedbackAnalysis(BaseModel):
    """Validated schema for structured student feedback analysis."""

    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(
        ...,
        description="Overall sentiment expressed in the student feedback.",
    )
    aspect: str = Field(
        ...,
        description="Primary campus aspect addressed by the feedback from the 14 predefined categories.",
    )
    aspects: list[str] = Field(
        default_factory=list,
        description="1 to 3 applicable campus aspects (most dominant first).",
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

    @model_validator(mode="before")
    @classmethod
    def _reconcile_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Normalize sentiment
            s = data.get("sentiment")
            if isinstance(s, str):
                data["sentiment"] = _SENTIMENT_LOOKUP.get(s.strip().lower(), s.strip())

            # Normalize aspects (both 'aspects' and 'aspect')
            raw_aspects = data.get("aspects")
            raw_aspect = data.get("aspect")
            parsed = parse_aspect_list(raw_aspects if raw_aspects is not None else raw_aspect)
            data["aspects"] = parsed
            data["aspect"] = parsed[0]

            # Normalize urgency
            u = data.get("urgency")
            if isinstance(u, str):
                data["urgency"] = _URGENCY_LOOKUP.get(u.strip().lower(), u.strip())

            # Normalize theme
            t = data.get("theme")
            if isinstance(t, str):
                data["theme"] = " ".join(t.strip().split())
        return data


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
        data = validated.model_dump()
        data["sentiment"] = refine_sentiment_by_linguistic_cues(feedback_text, data.get("sentiment", "Neutral"))
        return data
    except (ValidationError, json.JSONDecodeError, ValueError, ollama.ResponseError) as exc:
        return {"error": str(exc)}
    except Exception as exc:
        return {"error": str(exc)}


def analyze_feedback_multimode(
    feedback_text: str,
    *,
    mode: str = "hybrid",
    **kwargs: Any,
) -> dict[str, Any]:
    """Analyze student feedback using unified hybrid AI engine (LLM + JEV).

    Features automated cooperative routing:
    - Indic scripts (Tamil, Devanagari Hindi) and code-mixed Tanglish/Hinglish are
      processed via local Ollama for prompt-guided dialect understanding.
    - Standard English attempts fast typed JEV System One first if configured.
    - If JEV is offline, misconfigured, or returns a network error, it automatically
      falls back to local Ollama with zero interruption to the user.
    """
    clean_mode = str(mode).strip().lower()

    if clean_mode == "jev":
        from src.jev_engine import analyze_feedback_jev
        jev_res = analyze_feedback_jev(feedback_text, **kwargs)
        if "error" not in jev_res:
            anchored = anchor_aspect_by_keywords(feedback_text, jev_res.get("aspects") or [jev_res.get("aspect")])
            jev_res["aspects"] = anchored
            jev_res["aspect"] = anchored[0]
            jev_res["sentiment"] = refine_sentiment_by_linguistic_cues(feedback_text, jev_res.get("sentiment", "Neutral"))
            return jev_res
        # If JEV fails with a connection or host error, fall back seamlessly to LLM
        err_msg = str(jev_res.get("error", ""))
        if "getaddrinfo" in err_msg or "Connect" in err_msg or "11001" in err_msg or "404" in err_msg:
            llm_kwargs = {k: v for k, v in kwargs.items() if k not in ("api_key", "endpoint")}
            fb_res = analyze_feedback(feedback_text, **llm_kwargs)
            if isinstance(fb_res, dict) and "error" not in fb_res:
                fb_res["engine"] = "llm"
                anchored = anchor_aspect_by_keywords(feedback_text, fb_res.get("aspects") or [fb_res.get("aspect")])
                fb_res["aspects"] = anchored
                fb_res["aspect"] = anchored[0]
                fb_res["sentiment"] = refine_sentiment_by_linguistic_cues(feedback_text, fb_res.get("sentiment", "Neutral"))
                return fb_res
        return jev_res

    if clean_mode in ("auto", "hybrid"):
        text_lower = feedback_text.lower()
        has_indic_or_codemix = (
            any("\u0900" <= c <= "\u097f" or "\u0b80" <= c <= "\u0bff" for c in feedback_text)
            or any(
                w in text_lower
                for w in (
                    "odanju", "odanjuduchu", "sapadu", "nalla", "ille", "thanni",
                    "khana", "acha", "nhi", "bijli", "paani", "tut", "toot"
                )
            )
        )
        if not has_indic_or_codemix:
            try:
                from src.jev_engine import analyze_feedback_jev
                jev_res = analyze_feedback_jev(feedback_text, **kwargs)
                if "error" not in jev_res:
                    anchored = anchor_aspect_by_keywords(feedback_text, jev_res.get("aspects") or [jev_res.get("aspect")])
                    jev_res["aspects"] = anchored
                    jev_res["aspect"] = anchored[0]
                    jev_res["sentiment"] = refine_sentiment_by_linguistic_cues(feedback_text, jev_res.get("sentiment", "Neutral"))
                    return jev_res
            except Exception:
                pass

    llm_kwargs = {k: v for k, v in kwargs.items() if k not in ("api_key", "endpoint")}
    result = analyze_feedback(feedback_text, **llm_kwargs)
    if isinstance(result, dict) and "error" not in result:
        result["engine"] = "llm"

    if isinstance(result, dict) and "error" not in result:
        anchored = anchor_aspect_by_keywords(feedback_text, result.get("aspects") or [result.get("aspect")])
        result["aspects"] = anchored
        result["aspect"] = anchored[0]
        result["sentiment"] = refine_sentiment_by_linguistic_cues(feedback_text, result.get("sentiment", "Neutral"))

    return result


def audit_classification(
    raw_text: str,
    predicted_aspect: str | list[str],
    confirmed_aspect: str | list[str],
    *,
    details: dict[str, Any] | None = None,
    model: str | None = None,
    host: str | None = None,
    client: Any | None = None,
) -> tuple[int, str]:
    """Audit whether the aspect was classified correctly and provide a concise reason if wrong.

    If confirmed_aspect overlaps with predicted_aspect (case-insensitive), returns (1, "").
    If confirmed_aspect differs from predicted_aspect, queries the LLM (or falls back to rule-based explanation)
    to generate a concise 1-2 sentence explanation of why the initial prediction was inaccurate.

    Returns:
        (classified_correctly [0 or 1], wrong_classification_reason [str])
    """
    preds = parse_aspect_list(predicted_aspect)
    confs = parse_aspect_list(confirmed_aspect)

    primary_pred = preds[0] if preds else ""
    primary_conf = confs[0] if confs else ""
    explicit_expected = detect_explicit_keyword_aspects(raw_text)
    keyword_mismatch = bool(explicit_expected) and (primary_conf not in explicit_expected)

    # Primary aspect must match AND not contradict explicit domain keywords in the query
    if primary_pred == primary_conf and not keyword_mismatch:
        return 1, ""

    clean_pred = ", ".join(preds)
    clean_conf = ", ".join(confs)

    if keyword_mismatch:
        expected_str = ", ".join(explicit_expected)
        return (
            0,
            f"Selected primary aspect '{primary_conf}' contradicts explicit campus context "
            f"detected in the query (expected: {expected_str}).",
        )

    fallback_reason = (
        f"Initial AI classified this query as '{clean_pred}', "
        f"but student selected '{clean_conf}' as the primary aspect."
    )

    details_summary = ""
    if isinstance(details, dict) and details:
        details_summary = " Follow-up answers: " + ", ".join(f"{k}: {v}" for k, v in details.items() if v)

    prompt = (
        f"A student submitted campus feedback:\n"
        f"Query: \"{raw_text.strip()}\"\n"
        f"Initial AI predicted aspect: '{clean_pred}'\n"
        f"Student corrected aspect: '{clean_conf}'\n"
        f"{details_summary}\n\n"
        f"In 1 clear, concise sentence (maximum 25 words), explain why the initial prediction "
        f"'{clean_pred}' was inaccurate and how the issue actually relates to '{clean_conf}'."
    )

    try:
        resolved_model, resolved_host = _get_ollama_config(model=model, host=host)
        active_client = client or ollama.Client(host=resolved_host)
        response = active_client.chat(
            model=resolved_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an AI auditor for a campus feedback system. Provide a brief, objective 1-sentence explanation of why an initial classification was mistaken.",
                },
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1},
        )
        content = _extract_message_content(response)
        reason = content.strip().strip('"').strip("'")
        if not reason:
            return 0, fallback_reason
        return 0, reason
    except Exception:
        return 0, fallback_reason


def predict_hybrid_pipeline(
    feedback_text: str,
    *,
    api_key: str | None = None,
    endpoint: str | None = None,
    db_path: Any = None,
    chroma_path: Any = None,
    use_knn: bool = True,
    k: int = 3,
    knn_threshold: float = 0.65,
    exclude_text: str | None = None,
    exclude_ids: Any = None,
) -> dict[str, Any]:
    """Execute the full end-to-end production hybrid classification pipeline.

    Unifies:
      1. Multilingual vector embedding & k-NN memory on verified reference tickets.
      2. Multimode AI decision classification (TypeSafe JEV + Local Ollama LLM fallback).
      3. Confidence-gated k-NN adjustment (>= 0.65 similarity).
      4. Explicit keyword anchoring for the primary aspect.
    """
    clean_text = str(feedback_text).strip()
    val = validate_feedback_query(clean_text, db_path=db_path, index_path=chroma_path)
    if not val["is_valid"]:
        return {
            "error": val["message"],
            "error_type": val["error_type"],
            "is_valid": False,
        }

    knn_pred = None
    if use_knn:
        try:
            from src.embedding_engine import get_embedding
            from src.db_manager import predict_aspect_sentiment_knn

            query_vector = get_embedding(clean_text)
            knn_pred = predict_aspect_sentiment_knn(
                query_vector,
                k=k,
                db_path=db_path,
                index_path=chroma_path,
                exclude_text=exclude_text or clean_text,
                exclude_ids=exclude_ids,
            )
        except Exception:
            knn_pred = None

    ai_results = analyze_feedback_multimode(
        clean_text,
        mode="hybrid",
        api_key=api_key,
        endpoint=endpoint,
    )
    if not isinstance(ai_results, dict) or "error" in ai_results:
        return ai_results

    if knn_pred and float(knn_pred.get("confidence", 0.0)) >= knn_threshold:
        ai_results["aspect"] = knn_pred["aspect"]
        ai_results["aspects"] = knn_pred.get("aspects") or [knn_pred["aspect"]]
        ai_results["sentiment"] = knn_pred["sentiment"]
        ai_results["knn_confidence"] = knn_pred["confidence"]

    anchored = anchor_aspect_by_keywords(clean_text, ai_results.get("aspects") or [ai_results.get("aspect")])
    ai_results["aspects"] = anchored
    ai_results["aspect"] = anchored[0]
    ai_results["sentiment"] = refine_sentiment_by_linguistic_cues(clean_text, ai_results.get("sentiment", "Neutral"))
    ai_results["engine"] = "hybrid"
    return ai_results


