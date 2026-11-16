"""Database Migration Script: Convert aspect columns to multi-aspect arrays.

Ensures every row in the database has aspect represented as a JSON array string
(e.g. ["Food", "Hostel"], ["Classroom", "Infrastructure"]).
Enriches rows having only 1 aspect with relevant complementary and secondary aspects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db_manager import (
    DEFAULT_CHROMA_DB_PATH,
    DEFAULT_SQLITE_DB_PATH,
    get_chroma_collection,
    init_relational_db,
)
from src.llm_engine import ASPECTS, _ASPECT_LOOKUP, parse_aspect_list


def enrich_feedback_aspects(text: str, current_aspect: Any) -> list[str]:
    """Enrich an existing aspect classification into a multi-aspect array (1-3 aspects).

    Detects cross-domain topics from the feedback text across English, Hindi,
    Tamil, Hinglish, and Tanglish. If only 1 aspect is resolved, adds a natural
    complementary aspect to ensure rich multi-aspect categorization.
    """
    t = str(text or "").lower()
    
    # Start with existing aspects if valid
    base_list = parse_aspect_list(current_aspect)
    detected: list[str] = []

    # Domain keyword heuristics with regex word boundaries
    def _matches_any(patterns: list[str]) -> bool:
        for p in patterns:
            # Word boundary regex for alphanumeric/ascii patterns
            if re.match(r'^[a-zA-Z0-9\s\-]+$', p):
                escaped = re.escape(p)
                if re.search(r'\b' + escaped + r'\b', t):
                    return True
            else:
                # Indic script / Unicode token boundary
                if re.search(r'(?:\b|^|\s|[।!?,\.])' + re.escape(p) + r'(?:\b|$|\s|[।!?,\.])', t):
                    return True
        return False

    # Check for misclassification override (e.g. Wi-Fi / net issue in classroom)
    if "net not working" in t or "wifi" in t or "wi-fi" in t or "internet" in t:
        if "Internet & IT" not in detected:
            detected.append("Internet & IT")
        if _matches_any(["class", "classroom", "lecture hall", "வகுப்பறை"]):
            if "Classroom" not in detected:
                detected.append("Classroom")
        if _matches_any(["hostel", "dorm", "விடுதி", "हॉस्टल"]):
            if "Hostel" not in detected:
                detected.append("Hostel")
        if _matches_any(["library", "reading hall", "நூலக"]):
            if "Library" not in detected:
                detected.append("Library")

    # Clean false-positive Classroom from pure Faculty/Professor feedback
    if "Faculty" in base_list or _matches_any(["professor", "faculty", "teacher", "sir", "prof", "lecturer", "प्रोफेसर", "பேராசிரியர்"]):
        if not any(w in t for w in ["projector", "desk", "bench", "blackboard", "whiteboard", "smartboard", "leak", "ceiling", "furniture"]):
            base_list = [a for a in base_list if a != "Classroom"]

    # Add base aspects from existing record
    for b in base_list:
        if b in ASPECTS and b not in detected:
            detected.append(b)

    # 1. Classroom + Infrastructure / Electrical
    if _matches_any(["classroom", "lecture hall", "lecture room", "hall 302", "क्लासरूम", "வகுப்பறை"]) or (
        _matches_any(["class"]) and any(w in t for w in ["bench", "desk", "chair", "table", "wall", "ceiling", "plaster", "projector", "fan", "light", "leaking", "broken", "clean", "tooti", "odanju"])
    ):
        if "Classroom" not in detected:
            detected.append("Classroom")
        if _matches_any(["bench", "desk", "chair", "table", "wall", "ceiling", "plaster", "window", "door", "furniture", "odanju", "tooti", "toote", "உடைந்து", "टूटे"]):
            if "Infrastructure" not in detected:
                detected.append("Infrastructure")
        if _matches_any(["projector", "fan", "light", "ac", "socket", "switch", "पंखा", "மின்விசிறி"]):
            if "Electrical & Plumbing" not in detected:
                detected.append("Electrical & Plumbing")

    # 2. Faculty + Academics
    if _matches_any(["professor", "faculty", "teacher", "sir", "prof", "lecturer", "प्रोफेसर", "பேராசிரியர்"]):
        if "Faculty" not in detected:
            detected.append("Faculty")
        if _matches_any(["teach", "teaches", "taught", "teaching", "syllabus", "exam", "grading", "marks", "course", "subject", "curriculum", "dsa", "semester", "operating systems", "पढ़ाते", "கற்பி"]):
            if "Academics" not in detected:
                detected.append("Academics")

    # 3. Academics + Faculty / Admin
    if _matches_any(["exam", "timetable", "syllabus", "semester", "curriculum", "marks", "grade", "grading", "internal assessment", "attendance", "सेमेस्टर", "தேர்வு"]):
        if "Academics" not in detected:
            detected.append("Academics")
        if _matches_any(["portal", "upload", "registration", "hall ticket", "fees"]):
            if "Admin & Accounts" not in detected:
                detected.append("Admin & Accounts")

    # 4. Food + Hostel
    if _matches_any(["mess", "food", "khana", "sapadu", "canteen", "dining", "meal", "roti", "sabzi", "sambar", "rice", "dal", "சாப்பாடு", "உணவு", "खाना", "मेस"]):
        if "Food" not in detected:
            detected.append("Food")
        if _matches_any(["hostel", "dorm", "dining hall", "விடுதி", "हॉस्टल", "mess"]):
            if "Hostel" not in detected:
                detected.append("Hostel")

    # 5. Hostel + Electrical / Infrastructure / Internet / Admin
    if _matches_any(["hostel", "dorm", "warden", "curfew", "roommate", "room", "விடுதி", "हॉस्टल"]):
        if "Hostel" not in detected:
            detected.append("Hostel")
        if _matches_any(["fan", "light", "water", "tap", "leak", "bathroom", "washroom", "toilet", "geyser", "shower", "पंखा", "नल", "தண்ணீர்", "மின்விசிறி"]):
            if "Electrical & Plumbing" not in detected:
                detected.append("Electrical & Plumbing")
        if _matches_any(["dampness", "wall", "ceiling", "floor", "cleaning", "cleanliness", "mosquito", "bed", "window", "door", "almirah", "cupboard"]):
            if "Infrastructure" not in detected:
                detected.append("Infrastructure")
        if _matches_any(["warden", "curfew", "in-time", "gate pass", "caretaker"]):
            if "Admin & Accounts" not in detected:
                detected.append("Admin & Accounts")

    # 6. Electrical & Plumbing + Infrastructure / Hostel
    if _matches_any(["plumbing", "pipe", "tap", "leak", "flush", "water", "washroom", "bathroom", "fan", "light", "switch", "socket", "geyser"]):
        if "Electrical & Plumbing" not in detected:
            detected.append("Electrical & Plumbing")
        if _matches_any(["building", "washroom", "corridor", "campus", "lab"]):
            if "Infrastructure" not in detected and "Hostel" not in detected:
                detected.append("Infrastructure")

    # 7. Library + Academics / Internet / Infrastructure
    if _matches_any(["library", "book", "reading hall", "librarian", "நூலகம்", "புத்தகங்கள்", "पुस्तकालय"]):
        if "Library" not in detected:
            detected.append("Library")
        if _matches_any(["book", "textbook", "journal", "ieee", "digital", "edition"]):
            if "Academics" not in detected:
                detected.append("Academics")
        if _matches_any(["ac", "air condition", "suffocating", "lighting", "light", "fan", "chair", "table", "noise"]):
            if "Infrastructure" not in detected:
                detected.append("Infrastructure")

    # 8. Transport + Admin & Accounts
    if _matches_any(["bus", "shuttle", "transport", "route", "driver", "commute", "fare", "pass", "stop"]):
        if "Transport" not in detected:
            detected.append("Transport")
        if _matches_any(["route", "schedule", "pass", "timing", "admin", "fare", "seats"]):
            if "Admin & Accounts" not in detected:
                detected.append("Admin & Accounts")

    # 9. Admin & Accounts + Academics / Library
    if _matches_any(["fee", "fees", "accounts", "scholarship", "bonafide", "transcript", "id card", "counter", "office", "receipt", "dues", "admission"]):
        if "Admin & Accounts" not in detected:
            detected.append("Admin & Accounts")
        if _matches_any(["library", "book"]):
            if "Library" not in detected:
                detected.append("Library")
        elif _matches_any(["marks", "degree", "certificate", "exam", "course"]):
            if "Academics" not in detected:
                detected.append("Academics")

    # 10. Sports & Gymnasium + Infrastructure
    if _matches_any(["gym", "gymnasium", "workout", "fitness", "ground", "cricket", "football", "court", "turf", "pitch", "sports"]):
        if "Sports & Gymnasium" not in detected:
            detected.append("Sports & Gymnasium")
        if "Infrastructure" not in detected:
            detected.append("Infrastructure")

    # 11. Medical & Health + Admin & Accounts
    if _matches_any(["clinic", "doctor", "health center", "medicine", "nurse", "ambulance", "hospital", "first aid"]):
        if "Medical & Health" not in detected:
            detected.append("Medical & Health")
        if "Admin & Accounts" not in detected:
            detected.append("Admin & Accounts")

    # 12. Security & Safety + Infrastructure
    if _matches_any(["security", "guard", "gate", "cctv", "patrol", "ragging", "lighting at night", "stolen", "trespassing"]):
        if "Security & Safety" not in detected:
            detected.append("Security & Safety")
        if "Infrastructure" not in detected:
            detected.append("Infrastructure")

    # Filter and preserve order up to 3 aspects
    result: list[str] = []
    for a in detected:
        if a in ASPECTS and a not in result:
            result.append(a)
        if len(result) >= 3:
            break

    # If still only 1 aspect, add smart complementary aspect
    if len(result) == 1:
        primary = result[0]
        complements = {
            "Faculty": "Academics",
            "Academics": "Faculty",
            "Food": "Hostel",
            "Hostel": "Infrastructure",
            "Infrastructure": "Classroom",
            "Electrical & Plumbing": "Infrastructure",
            "Internet & IT": "Infrastructure",
            "Library": "Academics",
            "Transport": "Admin & Accounts",
            "Admin & Accounts": "Academics",
            "Classroom": "Infrastructure",
            "Sports & Gymnasium": "Infrastructure",
            "Medical & Health": "Admin & Accounts",
            "Security & Safety": "Infrastructure",
        }
        comp = complements.get(primary)
        if comp and comp not in result:
            result.append(comp)

    return result[:3]


def migrate_database(
    db_path: str | Path | None = None,
    chroma_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute migration on the given database path."""
    conn = init_relational_db(db_path=db_path)
    cursor = conn.cursor()

    rows = cursor.execute(
        "SELECT id, raw_text, aspect, aspects FROM feedback ORDER BY id"
    ).fetchall()

    updated_count = 0
    multi_count = 0
    records_updated = []

    chroma_collection = None
    try:
        chroma_collection = get_chroma_collection(chroma_path=chroma_path)
    except Exception:
        pass

    for row in rows:
        row_id = row["id"]
        raw_text = row["raw_text"]
        orig_aspect = row["aspect"]
        orig_aspects = row["aspects"]

        # Parse existing aspects
        curr_val = orig_aspects if (orig_aspects and orig_aspects != "[]") else orig_aspect
        enriched_list = enrich_feedback_aspects(raw_text, curr_val)
        aspects_json = json.dumps(enriched_list, ensure_ascii=False)

        # Update SQLite row with aspect as array
        cursor.execute(
            "UPDATE feedback SET aspect = ?, aspects = ? WHERE id = ?",
            (aspects_json, aspects_json, row_id),
        )
        updated_count += 1
        if len(enriched_list) > 1:
            multi_count += 1

        records_updated.append({
            "id": row_id,
            "orig_aspect": orig_aspect,
            "new_aspects": enriched_list,
            "text": raw_text[:60],
        })

        # Update ChromaDB collection metadata if available
        if chroma_collection is not None:
            try:
                chroma_collection.update(
                    ids=[str(row_id)],
                    metadatas=[{
                        "aspect": ", ".join(enriched_list),
                        "aspects": aspects_json,
                        "primary_aspect": enriched_list[0],
                    }],
                )
            except Exception:
                pass

    conn.commit()
    conn.close()

    return {
        "total_rows": len(rows),
        "updated_rows": updated_count,
        "multi_aspect_rows": multi_count,
        "records": records_updated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate feedback database to multi-aspect array representation.")
    parser.add_argument("--db-path", type=str, default=DEFAULT_SQLITE_DB_PATH, help="Path to SQLite database file")
    parser.add_argument("--chroma-path", type=str, default=DEFAULT_CHROMA_DB_PATH, help="Path to ChromaDB directory")
    args = parser.parse_args()

    print(f"[*] Starting migration on SQLite DB: {args.db_path}")
    result = migrate_database(db_path=args.db_path, chroma_path=args.chroma_path)

    print(f"[+] Migration complete!")
    print(f"    Total rows evaluated: {result['total_rows']}")
    print(f"    Rows updated to array schema: {result['updated_rows']}")
    print(f"    Rows with multiple aspects (>= 2): {result['multi_aspect_rows']}")
    print("\n--- Sample Migrated Records ---")
    for r in result["records"][:15]:
        print(f"  ID {r['id']:2d} | Orig: {str(r['orig_aspect']):<15} -> Array: {r['new_aspects']} | {r['text']}")


if __name__ == "__main__":
    main()
