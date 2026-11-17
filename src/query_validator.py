"""Module for pre-inference query validation: Keystroke Gibberish & Out-of-Domain Detection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

# Common functional and domain words across English, Hinglish, and Tanglish
COMMON_CAMPUS_WORDS: set[str] = {
    # English common & campus
    "the", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "with", "a", "an",
    "and", "but", "or", "not", "no", "very", "too", "my", "our", "your", "their", "his", "her",
    "this", "that", "these", "those", "have", "has", "had", "do", "does", "did", "from", "by",
    "room", "block", "floor", "hostel", "mess", "canteen", "cafeteria", "food", "lunch", "dinner",
    "breakfast", "meal", "faculty", "professor", "teacher", "sir", "madam", "staff", "student",
    "students", "class", "classroom", "lecture", "hall", "lab", "laboratory", "library", "book",
    "books", "bus", "transport", "route", "commute", "shuttle", "wifi", "wi-fi", "internet", "lan",
    "network", "portal", "website", "system", "computer", "machine", "fan", "light", "water", "tap",
    "pipe", "plumbing", "leak", "leaking", "ac", "air", "conditioner", "cooling", "dirty", "clean",
    "hygiene", "washroom", "restroom", "toilet", "flush", "exam", "exams", "test", "marks", "grade",
    "grades", "fee", "fees", "counter", "receipt", "scholarship", "office", "admin", "registration",
    "course", "syllabus", "curriculum", "curfew", "security", "guard", "gate", "clinic", "doctor",
    "health", "hospital", "gym", "gymnasium", "ground", "sports", "bad", "poor", "broken", "slow",
    "fast", "good", "great", "excellent", "working", "problem", "issue", "complaint", "request",
    "help", "late", "delay", "rude", "clear", "time", "day", "days", "today", "yesterday", "cold",
    "hot", "stale", "smell", "roach", "insects", "bench", "chair", "table", "door", "window", "lock",
    "key", "power", "cut", "outage", "speed", "server", "login", "password", "id", "card", "gate",
    # Hinglish common & campus
    "hai", "hain", "ho", "tha", "thi", "the", "nahi", "nhi", "bohot", "bahut", "bilkul", "acha",
    "achha", "kharab", "me", "mein", "pe", "par", "se", "ko", "ka", "ki", "ke", "kya", "kyu",
    "kyun", "paani", "pani", "bijli", "khana", "roti", "tut", "toot", "gaya", "gayi", "aati",
    "aata", "aate", "raha", "rahi", "rahe", "kar", "karo", "diya", "diye", "liye", "bhai", "sir",
    # Tanglish common & campus
    "irukku", "irukken", "irukkanga", "illa", "ille", "illai", "romba", "nalla", "mosam", "sapadu",
    "saapadu", "thanni", "odanju", "odanjuduchu", "odanjiruchu", "varala", "varuthu", "varum",
    "panranga", "pannunga", "panna", "potruku", "sonnanga", "dhaan", "aaiduchu", "aachu",
    "kooda", "enna", "epdi", "yen", "la", "ku", "oda", "oru", "vandhadhu"
}

# Domain keywords that signal authentic campus/college context
CAMPUS_DOMAIN_KEYWORDS: list[str] = [
    "hostel", "mess", "wifi", "wi-fi", "internet", "food", "faculty", "professor", "teacher",
    "exam", "exams", "syllabus", "course", "fee", "fees", "receipt", "scholarship", "library", "book",
    "classroom", "projector", "bus", "transport", "lab", "laboratory", "water", "fan", "light",
    "ac", "tap", "pipe", "leak", "security", "guard", "doctor", "clinic", "gym", "gymnasium",
    "curfew", "warden", "ragging", "lecture", "grades", "attendance", "portal", "hall ticket",
    "blackboard", "whiteboard", "smartboard", "sports", "cricket ground", "football ground",
    "dorm", "dorms", "roommate", "shuttle", "canteen", "cafeteria", "dining hall",
    "paani", "pani", "bijli", "khana", "sapadu", "thanni", "odanju",
    "விடுதி", "உணவக", "உணவு", "நூலக", "பேருந்து", "மின்விசிறி", "தேர்வு", "கட்டண", "ஆசிரியர்",
    "हॉस्टल", "मेस", "बस", "पंखा", "फीस", "परीक्षा", "पुस्तकालय", "बिजली", "पानी"
]


def is_keystroke_gibberish(text: str) -> tuple[bool, str]:
    """Detect random keystroke noise, character mashing, or symbol spam.

    Returns:
        (is_gibberish, reason_message)
    """
    clean = text.strip()
    if len(clean) < 3:
        return True, "Query is too short to be understood. Please provide more details."

    # 1. Repeated characters (e.g. "aaaaa", "zzzzzzz", "??????")
    if re.search(r'(.)\1{3,}', clean, re.IGNORECASE):
        return True, "Input contains excessive repeated characters or keystrokes."

    # 2. Pure numbers or non-alphabetic symbols
    if re.match(r'^[\d\s\W_]+$', clean):
        return True, "Input contains only symbols or numbers. Please describe your issue in words."

    # 3. Native Indic script presence (Tamil or Devanagari Hindi)
    has_indic = any("\u0900" <= c <= "\u097f" or "\u0b80" <= c <= "\u0bff" for c in clean)
    if has_indic:
        indic_chars = [c for c in clean if "\u0900" <= c <= "\u097f" or "\u0b80" <= c <= "\u0bff"]
        if len(indic_chars) >= 2:
            return False, ""
        return True, "Unintelligible script characters."

    # 4. Latin alphabet words extraction
    words = re.findall(r'[a-zA-Z]+', clean.lower())
    if not words:
        return True, "No recognizable text words found."

    # 5. Check words without vowels (length >= 3)
    allowed_vowelless = {"cse", "ece", "eee", "it", "ac", "tv", "ro", "lan", "cctv", "hr", "n/a", "sms", "otp", "dbms"}
    for w in words:
        if len(w) >= 3 and not any(v in w for v in "aeiouy") and w not in allowed_vowelless:
            return True, f"Word '{w}' contains no vowels and appears to be typing noise."

    # 6. Check excessive consonant clusters (>= 5 consecutive consonants)
    for w in words:
        if re.search(r'[bcdfghjklmnpqrstvwxz]{5,}', w):
            return True, f"Word '{w}' has an invalid consonant cluster and appears to be random typing."

    # 7. Check recognized words ratio
    recognized = sum(1 for w in words if w in COMMON_CAMPUS_WORDS or len(w) <= 2)
    ratio = recognized / len(words)

    # 8. Single-word queries of length >= 6 not recognized
    if len(words) == 1 and len(words[0]) >= 6 and words[0] not in COMMON_CAMPUS_WORDS:
        if re.search(r'[aeiou]{4,}', words[0]) or re.search(r'[bcdfghjklmnpqrstvwxz]{4,}', words[0]):
            return True, f"'{words[0]}' appears to be random keystroke mashing."
        # If it doesn't match any campus domain keyword
        if not any(kw == words[0] or words[0].startswith(kw) for kw in CAMPUS_DOMAIN_KEYWORDS):
            return True, f"'{words[0]}' is not a recognized word or campus term."

    # 9. Multi-word queries with extremely low lexical recognizability
    if len(words) >= 2 and ratio < 0.20:
        return True, "Input does not contain intelligible words or sentences."

    return False, ""


def is_out_of_domain(
    text: str,
    *,
    faiss_idx: Any | None = None,
    db_path: str | Path | None = None,
    index_path: str | Path | None = None,
    threshold: float = 0.38,
) -> tuple[bool, str]:
    """Detect syntactically coherent text that is completely unrelated to university campus life.

    Returns:
        (is_out_of_domain, reason_message)
    """
    clean = text.strip()
    lower = clean.lower()

    # Fast-path 1: Exact word boundary match for Latin campus terms, substring for Indic
    for kw in CAMPUS_DOMAIN_KEYWORDS:
        if re.match(r'^[a-zA-Z0-9\s\-]+$', kw):
            if re.search(r'\b' + re.escape(kw) + r'\b', lower):
                return False, ""
        else:
            if kw in lower:
                return False, ""

    # Fast-path 2: Semantic vector distance against verified campus ticket memory
    try:
        from src.embedding_engine import get_embedding
        from src.db_manager import get_faiss_index

        idx = faiss_idx or get_faiss_index(db_path=db_path, index_path=index_path)
        if idx.ntotal > 0:
            emb = np.array([get_embedding(clean)], dtype=np.float32)
            distances, _ = idx.search(emb, 1)
            top_score = float(distances[0][0])
            if top_score < threshold:
                return True, (
                    f"Query is unrelated to campus facilities or academic services "
                    f"(campus semantic relevance score: {top_score:.2f})."
                )
    except Exception:
        # If vector store is not ready or fails, fallback safely
        pass

    return False, ""


def validate_feedback_query(
    text: str,
    *,
    faiss_idx: Any | None = None,
    db_path: str | Path | None = None,
    index_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate student feedback query for keystroke gibberish and out-of-domain input.

    Returns:
        A dict with:
        - "is_valid": bool
        - "error_type": "GIBBERISH" | "OUT_OF_DOMAIN" | None
        - "message": str
    """
    is_gib, gib_msg = is_keystroke_gibberish(text)
    if is_gib:
        return {"is_valid": False, "error_type": "GIBBERISH", "message": gib_msg}

    is_ood, ood_msg = is_out_of_domain(
        text,
        faiss_idx=faiss_idx,
        db_path=db_path,
        index_path=index_path,
    )
    if is_ood:
        return {"is_valid": False, "error_type": "OUT_OF_DOMAIN", "message": ood_msg}

    return {"is_valid": True, "error_type": None, "message": ""}
