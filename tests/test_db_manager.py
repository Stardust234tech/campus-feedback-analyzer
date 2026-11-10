"""Tests for Module 3: Database Manager (SQLite + ChromaDB)."""

from __future__ import annotations

import os
import sqlite3
from unittest.mock import MagicMock

from huggingface_hub import try_to_load_from_cache
import pytest

from src.db_manager import (
    clear_chroma_cache,
    get_all_feedback,
    get_chroma_collection,
    init_relational_db,
    mark_feedback_verified,
    search_similar_feedback,
    store_feedback,
)
from src.embedding_engine import DEFAULT_EMBEDDING_MODEL, get_embedding


@pytest.fixture(autouse=True)
def _cleanup_chroma():
    yield
    clear_chroma_cache()


def _model_is_cached(model_name: str) -> bool:
    try:
        cached = try_to_load_from_cache(repo_id=model_name, filename="modules.json")
        return isinstance(cached, str)
    except Exception:
        return False


def test_init_relational_db_creates_schema(tmp_path):
    db_file = tmp_path / "nested" / "test_feedback.db"
    conn = init_relational_db(db_file)
    try:
        cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(feedback)").fetchall()
        }
    finally:
        conn.close()

    assert db_file.exists()
    assert cols == {
        "id",
        "timestamp",
        "raw_text",
        "language",
        "sentiment",
        "aspect",
        "urgency",
        "theme",
        "human_verified",
    }


def test_init_relational_db_migrates_legacy_table_without_theme(tmp_path):
    db_file = tmp_path / "legacy.db"
    legacy_conn = sqlite3.connect(str(db_file))
    legacy_conn.execute(
        """
        CREATE TABLE feedback (
            id INTEGER PRIMARY KEY,
            timestamp DATETIME,
            raw_text TEXT,
            language TEXT,
            sentiment TEXT,
            aspect TEXT,
            urgency TEXT,
            human_verified BOOLEAN DEFAULT 0
        )
        """
    )
    legacy_conn.execute(
        "INSERT INTO feedback (timestamp, raw_text, language, sentiment, aspect, urgency) "
        "VALUES ('2026-01-01T00:00:00', 'Old entry', 'en', 'Negative', 'Hostel', 'High')"
    )
    legacy_conn.commit()
    legacy_conn.close()

    migrated_conn = init_relational_db(db_file)
    try:
        cols = {
            row[1]
            for row in migrated_conn.execute("PRAGMA table_info(feedback)").fetchall()
        }
        rows = migrated_conn.execute("SELECT raw_text, theme FROM feedback").fetchall()
    finally:
        migrated_conn.close()

    assert "theme" in cols
    assert len(rows) == 1
    assert rows[0]["raw_text"] == "Old entry"
    assert rows[0]["theme"] is None


def test_store_and_retrieve_feedback_sqlite_and_chroma(tmp_path):
    db_file = tmp_path / "campus.db"
    chroma_dir = tmp_path / "chroma"

    row_id = store_feedback(
        "  The hostel Wi-Fi is down for 3 days.  ",
        "en",
        {
            "sentiment": "Negative",
            "aspect": "Hostel",
            "urgency": "High",
            "theme": "Restore hostel Wi-Fi",
        },
        [1.0, 0.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    assert row_id == 1

    records = get_all_feedback(db_path=db_file)
    assert len(records) == 1
    assert records[0]["id"] == 1
    assert records[0]["raw_text"] == "The hostel Wi-Fi is down for 3 days."
    assert records[0]["language"] == "en"
    assert records[0]["sentiment"] == "Negative"
    assert records[0]["aspect"] == "Hostel"
    assert records[0]["urgency"] == "High"
    assert records[0]["theme"] == "Restore hostel Wi-Fi"
    assert records[0]["human_verified"] is False

    collection = get_chroma_collection(chroma_path=chroma_dir)
    assert collection.count() == 1


def test_store_feedback_rolls_back_sqlite_on_chroma_failure(tmp_path):
    db_file = tmp_path / "rollback.db"
    broken_collection = MagicMock()
    broken_collection.add.side_effect = RuntimeError("Chroma write error")

    with pytest.raises(RuntimeError, match="Chroma write error"):
        store_feedback(
            "Mess food is cold.",
            "en",
            {
                "sentiment": "Negative",
                "aspect": "Food",
                "urgency": "Medium",
                "theme": "Serve warm mess food",
            },
            [0.5, 0.5, 0.0],
            db_path=db_file,
            collection=broken_collection,
        )

    assert get_all_feedback(db_path=db_file) == []


@pytest.mark.parametrize(
    ("text", "language", "ai_json", "embedding"),
    [
        ("", "en", {"sentiment": "Neutral"}, [1.0, 0.0]),
        ("   ", "en", {"sentiment": "Neutral"}, [1.0, 0.0]),
        ("Valid text", "", {"sentiment": "Neutral"}, [1.0, 0.0]),
        ("Valid text", "en", "not a dict", [1.0, 0.0]),
        ("Valid text", "en", {"error": "Ollama failed"}, [1.0, 0.0]),
        ("Valid text", "en", {"sentiment": "Neutral"}, []),
        ("Valid text", "en", {"sentiment": "Neutral"}, "bad-vec"),
        ("Valid text", "en", {"sentiment": "Neutral"}, ["nan-str"]),
    ],
)
def test_store_feedback_validates_inputs(tmp_path, text, language, ai_json, embedding):
    with pytest.raises(ValueError):
        store_feedback(
            text,
            language,
            ai_json,
            embedding,
            db_path=tmp_path / "val.db",
            chroma_path=tmp_path / "chroma",
        )


def test_get_all_feedback_orders_newest_first_and_honors_limit(tmp_path):
    db_file = tmp_path / "ordered.db"
    chroma_dir = tmp_path / "chroma"

    store_feedback(
        "First feedback",
        "en",
        {"sentiment": "Positive", "aspect": "Academics", "urgency": "Low", "theme": "Good classes"},
        [1.0, 0.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )
    store_feedback(
        "Second feedback",
        "hi",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "High", "theme": "Improve mess"},
        [0.0, 1.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    all_rows = get_all_feedback(db_path=db_file)
    assert [row["raw_text"] for row in all_rows] == ["Second feedback", "First feedback"]

    limited = get_all_feedback(db_path=db_file, limit=1)
    assert len(limited) == 1
    assert limited[0]["raw_text"] == "Second feedback"

    with pytest.raises(ValueError):
        get_all_feedback(db_path=db_file, limit=0)


def test_search_similar_feedback_and_metadata_filter(tmp_path):
    db_file = tmp_path / "search.db"
    chroma_dir = tmp_path / "chroma"

    # Empty collection returns []
    assert search_similar_feedback([1.0, 0.0, 0.0], chroma_path=chroma_dir) == []

    store_feedback(
        "Hostel Wi-Fi outage",
        "en",
        {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High", "theme": "Fix Wi-Fi"},
        [1.0, 0.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )
    store_feedback(
        "Canteen food is great",
        "en",
        {"sentiment": "Positive", "aspect": "Food", "urgency": "Low", "theme": "Praise canteen"},
        [0.0, 1.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    results = search_similar_feedback([0.98, 0.02, 0.0], n_results=5, chroma_path=chroma_dir)
    assert len(results) == 2
    assert results[0]["text"] == "Hostel Wi-Fi outage"
    assert results[0]["similarity"] > results[1]["similarity"]
    assert results[0]["metadata"]["aspect"] == "Hostel"

    filtered = search_similar_feedback(
        [0.98, 0.02, 0.0],
        n_results=5,
        chroma_path=chroma_dir,
        where={"aspect": "Food"},
    )
    assert len(filtered) == 1
    assert filtered[0]["text"] == "Canteen food is great"

    no_match = search_similar_feedback(
        [1.0, 0.0, 0.0],
        chroma_path=chroma_dir,
        where={"aspect": "Admin"},
    )
    assert no_match == []


def test_mark_feedback_verified_updates_sqlite_and_chroma(tmp_path):
    db_file = tmp_path / "verify.db"
    chroma_dir = tmp_path / "chroma"

    row_id = store_feedback(
        "Library AC is fine",
        "ta",
        {"sentiment": "Negative", "aspect": "Academics", "urgency": "High", "theme": "Library AC"},
        [1.0, 0.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    updated = mark_feedback_verified(
        row_id,
        verified=True,
        db_path=db_file,
        chroma_path=chroma_dir,
        sentiment="Positive",
        aspect="Infrastructure",
        urgency="Low",
    )
    assert updated is True

    rows = get_all_feedback(db_path=db_file)
    assert rows[0]["human_verified"] is True
    assert rows[0]["sentiment"] == "Positive"
    assert rows[0]["aspect"] == "Infrastructure"
    assert rows[0]["urgency"] == "Low"

    col = get_chroma_collection(chroma_path=chroma_dir)
    stored = col.get(ids=[str(row_id)], include=["metadatas"])
    assert stored["metadatas"][0]["sentiment"] == "Positive"
    assert stored["metadatas"][0]["aspect"] == "Infrastructure"

    assert mark_feedback_verified(9999, db_path=db_file, chroma_path=chroma_dir) is False


def test_env_path_resolution(monkeypatch, tmp_path):
    env_db = tmp_path / "env_campus.db"
    env_chroma = tmp_path / "env_chroma"
    monkeypatch.setenv("SQLITE_DB_PATH", str(env_db))
    monkeypatch.setenv("CHROMA_DB_PATH", str(env_chroma))

    row_id = store_feedback(
        "Env configured test",
        "en",
        {"sentiment": "Neutral", "aspect": "Admin", "urgency": "Low", "theme": "Test env paths"},
        [0.0, 0.0, 1.0],
    )

    assert row_id == 1
    assert env_db.exists()
    assert env_chroma.exists()
    assert len(get_all_feedback()) == 1


@pytest.mark.integration
def test_live_multilingual_storage_and_cross_lingual_search(tmp_path):
    model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    force_live = os.getenv("RUN_EMBEDDING_INTEGRATION") == "1"

    if not force_live and not _model_is_cached(model_name):
        pytest.skip(
            f"Embedding model '{model_name}' not cached locally; "
            "set RUN_EMBEDDING_INTEGRATION=1 to download and run live tests."
        )

    db_file = tmp_path / "live.db"
    chroma_dir = tmp_path / "live_chroma"

    hi_text = "हॉस्टल का वाई-फाई तीन दिनों से काम नहीं कर रहा है।"
    ta_text = "கல்லூரி உணவகத்தில் உணவு சுவையாக இல்லை."

    store_feedback(
        hi_text,
        "hi",
        {
            "sentiment": "Negative",
            "aspect": "Hostel",
            "urgency": "High",
            "theme": "Restore hostel Wi-Fi",
        },
        get_embedding(hi_text, model_name=model_name),
        db_path=db_file,
        chroma_path=chroma_dir,
    )
    store_feedback(
        ta_text,
        "ta",
        {
            "sentiment": "Negative",
            "aspect": "Food",
            "urgency": "Medium",
            "theme": "Improve canteen food",
        },
        get_embedding(ta_text, model_name=model_name),
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    query_vec = get_embedding("hostel internet wifi problem", model_name=model_name)
    matches = search_similar_feedback(query_vec, n_results=2, chroma_path=chroma_dir)

    assert len(matches) == 2
    assert matches[0]["text"] == hi_text
    assert matches[0]["metadata"]["language"] == "hi"
    assert matches[0]["similarity"] > matches[1]["similarity"]
