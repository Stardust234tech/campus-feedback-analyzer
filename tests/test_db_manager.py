"""Tests for Module 3: Database Manager (SQLite + ChromaDB)."""

from __future__ import annotations

import json
import os
import sqlite3
from unittest.mock import MagicMock

from huggingface_hub import try_to_load_from_cache
import pytest

from src.db_manager import (
    clear_chroma_cache,
    clear_faiss_cache,
    get_all_feedback,
    get_chroma_collection,
    get_faiss_index,
    init_relational_db,
    mark_feedback_verified,
    search_feedback_faiss,
    search_similar_feedback,
    store_feedback,
    sync_faiss_index_from_db,
)
from src.embedding_engine import DEFAULT_EMBEDDING_MODEL, get_embedding


@pytest.fixture(autouse=True)
def _cleanup_stores():
    clear_chroma_cache()
    clear_faiss_cache()
    yield
    clear_chroma_cache()
    clear_faiss_cache()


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
        "name",
        "roll_number",
        "department",
        "raw_text",
        "language",
        "sentiment",
        "aspect",
        "aspects",
        "urgency",
        "theme",
        "details",
        "human_verified",
        "classified_correctly",
        "wrong_classification_reason",
        "embedding",
        "engine",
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
    assert "classified_correctly" in cols
    assert "wrong_classification_reason" in cols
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
    assert records[0]["engine"] == "llm"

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

    # Verify FAISS vector search on the same live records
    faiss_matches = search_feedback_faiss(
        query_vec,
        n_results=2,
        db_path=db_file,
    )
    assert len(faiss_matches) == 2
    assert faiss_matches[0]["text"] == hi_text
    assert faiss_matches[0]["metadata"]["language"] == "hi"
    assert faiss_matches[0]["similarity"] > faiss_matches[1]["similarity"]

    # Verify FAISS aspect filter on live records
    food_only = search_feedback_faiss(
        query_vec,
        n_results=2,
        aspect="Food",
        db_path=db_file,
    )
    assert len(food_only) == 1
    assert food_only[0]["text"] == ta_text
    assert food_only[0]["metadata"]["aspect"] == "Food"


def test_search_feedback_faiss_empty_and_aspect_filtering(tmp_path):
    db_file = tmp_path / "faiss_test.db"
    index_file = tmp_path / "faiss_test.index"
    chroma_dir = tmp_path / "chroma_faiss"

    # Empty index returns []
    empty_res = search_feedback_faiss([1.0, 0.0, 0.0], db_path=db_file, index_path=index_file)
    assert empty_res == []

    # Store diverse records
    store_feedback(
        "Hostel Wi-Fi is completely broken",
        "en",
        {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High", "theme": "Fix Wi-Fi"},
        [1.0, 0.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
        index_path=index_file,
    )
    store_feedback(
        "Mess food is cold and unhygienic",
        "en",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "High", "theme": "Mess hygiene"},
        [0.0, 1.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
        index_path=index_file,
    )
    store_feedback(
        "sapadu nalla ille",
        "te",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "Low", "theme": "Food quality"},
        [0.1, 0.9, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
        index_path=index_file,
    )
    store_feedback(
        "Library air conditioner is excellent",
        "en",
        {"sentiment": "Positive", "aspect": "Infrastructure", "urgency": "Low", "theme": "Library AC"},
        [0.0, 0.0, 1.0],
        db_path=db_file,
        chroma_path=chroma_dir,
        index_path=index_file,
    )

    # Search unfiltered (or aspect='All')
    all_res = search_feedback_faiss(
        [0.05, 0.95, 0.0],
        n_results=4,
        aspect="All",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(all_res) == 4
    # Top 2 should be the Food entries
    assert all_res[0]["metadata"]["aspect"] == "Food"
    assert all_res[1]["metadata"]["aspect"] == "Food"

    # Search with aspect="Food"
    food_res = search_feedback_faiss(
        [0.05, 0.95, 0.0],
        n_results=10,
        aspect="Food",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(food_res) == 2
    for r in food_res:
        assert r["metadata"]["aspect"] == "Food"

    # Search with aspect="Hostel"
    hostel_res = search_feedback_faiss(
        [0.9, 0.1, 0.0],
        n_results=5,
        aspect="Hostel",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(hostel_res) == 1
    assert hostel_res[0]["metadata"]["aspect"] == "Hostel"

    # Search with aspect="Admin" (no matches)
    admin_res = search_feedback_faiss(
        [0.5, 0.5, 0.0],
        n_results=5,
        aspect="Admin",
        db_path=db_file,
        index_path=index_file,
    )
    assert admin_res == []

    # Test automatic index rebuilding when index file is deleted
    index_file.unlink()
    clear_faiss_cache()
    rebuilt_res = search_feedback_faiss(
        [0.05, 0.95, 0.0],
        n_results=2,
        aspect="Food",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(rebuilt_res) == 2
    assert index_file.exists()


def test_search_similar_feedback_supports_faiss_engine(tmp_path):
    db_file = tmp_path / "engine_test.db"
    index_file = tmp_path / "engine_test.index"
    chroma_dir = tmp_path / "chroma_engine"

    store_feedback(
        "Mess dinner is cold",
        "en",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "Low", "theme": "Cold food"},
        [0.0, 1.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
        index_path=index_file,
    )

    faiss_matches = search_similar_feedback(
        [0.0, 1.0, 0.0],
        n_results=3,
        db_path=db_file,
        chroma_path=chroma_dir,
        index_path=index_file,
        where={"aspect": "Food"},
        engine="faiss",
    )
    assert len(faiss_matches) == 1
    assert faiss_matches[0]["text"] == "Mess dinner is cold"
    assert faiss_matches[0]["metadata"]["engine"] == "llm"


def test_store_and_search_jev_engine(tmp_path):
    db_file = tmp_path / "jev_test.db"
    index_file = tmp_path / "jev_test.index"
    chroma_dir = tmp_path / "chroma_jev"

    store_feedback(
        "Library AC not working",
        "en",
        {"sentiment": "Negative", "aspect": "Infrastructure", "urgency": "High", "theme": "Fix Library AC"},
        [1.0, 0.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
        index_path=index_file,
        engine="jev",
    )

    all_fb = get_all_feedback(db_path=db_file)
    assert len(all_fb) == 1
    assert all_fb[0]["engine"] == "jev"

    matches = search_feedback_faiss(
        [1.0, 0.0, 0.0],
        n_results=1,
        db_path=db_file,
        index_path=index_file,
    )
    assert len(matches) == 1
    assert matches[0]["metadata"]["engine"] == "jev"


def test_store_feedback_recovers_from_chroma_dimension_mismatch(tmp_path):
    db_file = tmp_path / "dim_test.db"
    chroma_dir = tmp_path / "chroma_dim"

    # Store first item with dimension 3
    store_feedback(
        "Initial 3-dim text",
        "en",
        {"sentiment": "Neutral", "aspect": "Hostel", "urgency": "Low", "theme": "Initial"},
        [1.0, 0.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    # Now store second item with dimension 384 - should automatically recover and succeed
    row_id = store_feedback(
        "New 384-dim text",
        "en",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "High", "theme": "New 384"},
        [0.1] * 384,
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    assert row_id == 2
    records = get_all_feedback(db_path=db_file)
    assert len(records) == 2


def test_search_feedback_faiss_polarity_and_token_ordering(tmp_path):
    from src.db_manager import search_feedback_faiss
    db_file = tmp_path / "polarity_test.db"
    index_file = tmp_path / "polarity_test.index"

    # Token #1: Positive food feedback
    store_feedback(
        "Great fresh food in hostel mess",
        "en",
        {"sentiment": "Positive", "aspect": "Food", "urgency": "Low", "theme": "Praise fresh mess food"},
        [1.0, 0.0, 0.0],
        db_path=db_file,
        index_path=index_file,
    )
    # Token #2: Negative food feedback in Hinglish
    store_feedback(
        "khana acha nhi hain",
        "he",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "High", "theme": "Improve food quality"},
        [0.98, 0.02, 0.0],
        db_path=db_file,
        index_path=index_file,
    )
    # Token #3: Negative food feedback in English
    store_feedback(
        "food is not good",
        "en",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "High", "theme": "Address bad food"},
        [0.97, 0.03, 0.0],
        db_path=db_file,
        index_path=index_file,
    )

    # 1. Search 'good food' -> Must return Token #1 (Positive), and NOT return negative tokens
    good_results = search_feedback_faiss(
        [1.0, 0.0, 0.0],
        query_text="good food",
        aspect="Food",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(good_results) == 1
    assert good_results[0]["id"] == 1
    assert good_results[0]["metadata"]["sentiment"] == "Positive"

    # 2. Search 'bad food' -> Must return both Hinglish and English negative reviews in order of token numbers (2, then 3)
    bad_results = search_feedback_faiss(
        [1.0, 0.0, 0.0],
        query_text="bad food",
        aspect="Food",
        sort_by="token",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(bad_results) == 2
    token_ids = [r["id"] for r in bad_results]
    assert token_ids == [2, 3]
    # Ensure neither language is ignored: English and Hinglish both present
    languages = [r["metadata"]["language"] for r in bad_results]
    assert "he" in languages
    assert "en" in languages


def test_classified_correctly_and_wrong_reason_storage_and_retrieval(tmp_path):
    db_file = tmp_path / "test_classified.db"
    index_file = tmp_path / "test_classified.index"

    # Store a correctly classified feedback
    row1 = store_feedback(
        "Clean room and helpful warden",
        "en",
        {"sentiment": "Positive", "aspect": "Hostel", "urgency": "Low", "theme": "Good hostel stay"},
        [1.0, 0.0, 0.0],
        classified_correctly=1,
        wrong_classification_reason="",
        human_verified=1,
        db_path=db_file,
        index_path=index_file,
    )

    # Store a misclassified feedback
    row2 = store_feedback(
        "Washroom tap leaking badly",
        "en",
        {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High", "theme": "Plumbing repair"},
        [0.0, 1.0, 0.0],
        classified_correctly=0,
        wrong_classification_reason="Initially classified as Hostel, but user clarified it is Electrical & Plumbing.",
        human_verified=0,
        db_path=db_file,
        index_path=index_file,
    )

    all_fb = get_all_feedback(db_path=db_file)
    assert len(all_fb) == 2
    r2_data = next(f for f in all_fb if f["id"] == row2)
    assert r2_data["classified_correctly"] is False
    assert "Electrical & Plumbing" in r2_data["wrong_classification_reason"]
    assert r2_data["human_verified"] is False

    r1_data = next(f for f in all_fb if f["id"] == row1)
    assert r1_data["classified_correctly"] is True
    assert r1_data["wrong_classification_reason"] == ""
    assert r1_data["human_verified"] is True

    # Mark r2 verified by admin with acknowledgment
    mark_feedback_verified(
        row2,
        verified=True,
        aspect="Electrical & Plumbing",
        classified_correctly=1,
        wrong_classification_reason="Admin verified and corrected aspect.",
        db_path=db_file,
    )
    updated_fb = get_all_feedback(db_path=db_file)
    r2_updated = next(f for f in updated_fb if f["id"] == row2)
    assert r2_updated["human_verified"] is True
    assert r2_updated["aspect"] == "Electrical & Plumbing"
    assert r2_updated["classified_correctly"] is True


def test_predict_aspect_sentiment_knn_empty_and_verified(tmp_path):
    from src.db_manager import predict_aspect_sentiment_knn
    db_file = tmp_path / "knn_test.db"
    index_file = tmp_path / "knn_test.index"

    # 1. On empty DB -> None
    res_empty = predict_aspect_sentiment_knn([1.0, 0.0, 0.0], db_path=db_file, index_path=index_file)
    assert res_empty is None

    # 2. Add unverified records -> still None because only human_verified == 1 are used
    store_feedback(
        "Unverified query",
        "en",
        {"sentiment": "Positive", "aspect": "Food", "urgency": "Low", "theme": "Food"},
        [1.0, 0.0, 0.0],
        human_verified=0,
        classified_correctly=1,
        db_path=db_file,
        index_path=index_file,
    )
    res_unverified = predict_aspect_sentiment_knn([1.0, 0.0, 0.0], db_path=db_file, index_path=index_file)
    assert res_unverified is None

    # 3. Add verified reference records
    store_feedback(
        "Verified Food Reference",
        "en",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "High", "theme": "Bad mess food"},
        [1.0, 0.0, 0.0],
        human_verified=1,
        classified_correctly=1,
        db_path=db_file,
        index_path=index_file,
    )
    store_feedback(
        "Verified Wi-Fi Reference",
        "en",
        {"sentiment": "Negative", "aspect": "Internet & IT", "urgency": "High", "theme": "Down internet"},
        [0.0, 1.0, 0.0],
        human_verified=1,
        classified_correctly=1,
        db_path=db_file,
        index_path=index_file,
    )

    # Query matching Food vector
    pred_food = predict_aspect_sentiment_knn([0.95, 0.05, 0.0], db_path=db_file, index_path=index_file)
    assert pred_food is not None
    assert pred_food["aspect"] == "Food"
    assert pred_food["sentiment"] == "Negative"
    assert pred_food["confidence"] > 0.8
    assert len(pred_food["neighbors"]) >= 1

    # Query matching Internet vector
    pred_it = predict_aspect_sentiment_knn([0.05, 0.95, 0.0], db_path=db_file, index_path=index_file)
    assert pred_it is not None
    assert pred_it["aspect"] == "Internet & IT"
    assert pred_it["sentiment"] == "Negative"


def test_aspect_array_schema_and_storage(tmp_path):
    db_file = tmp_path / "array_test.db"
    index_file = tmp_path / "array_test.index"

    row_id = store_feedback(
        "Lecture hall 302 projector broken and wall leaking",
        "en",
        {
            "sentiment": "Negative",
            "aspect": "Classroom",
            "aspects": ["Classroom", "Infrastructure", "Electrical & Plumbing"],
            "urgency": "High",
            "theme": "Fix lecture hall projector and leak",
        },
        [0.8, 0.2, 0.0],
        db_path=db_file,
        index_path=index_file,
    )

    # 1. Verify SQLite raw schema storage
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    raw_row = conn.execute("SELECT aspect, aspects FROM feedback WHERE id = ?", (row_id,)).fetchone()
    conn.close()

    assert json.loads(raw_row["aspect"]) == ["Classroom", "Infrastructure", "Electrical & Plumbing"]
    assert json.loads(raw_row["aspects"]) == ["Classroom", "Infrastructure", "Electrical & Plumbing"]

    # 2. Verify get_all_feedback parses into AspectArray
    records = get_all_feedback(db_path=db_file)
    assert len(records) == 1
    rec = records[0]
    assert isinstance(rec["aspect"], list)
    assert len(rec["aspect"]) == 3
    assert rec["aspect"][0] == "Classroom"
    assert rec["aspect"][1] == "Infrastructure"
    assert rec["aspect"][2] == "Electrical & Plumbing"
    assert rec["aspect_display"] == "Classroom, Infrastructure, Electrical & Plumbing"
    # Backwards compatibility checks
    assert rec["aspect"] == "Classroom"
    assert rec["aspect"] == ["Classroom", "Infrastructure", "Electrical & Plumbing"]

    # 3. Verify FAISS search matches any of the multi-aspect tags
    res_classroom = search_feedback_faiss(
        [0.8, 0.2, 0.0],
        aspect="Classroom",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(res_classroom) == 1
    assert res_classroom[0]["id"] == row_id

    res_infra = search_feedback_faiss(
        [0.8, 0.2, 0.0],
        aspect="Infrastructure",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(res_infra) == 1
    assert res_infra[0]["id"] == row_id

    res_elec = search_feedback_faiss(
        [0.8, 0.2, 0.0],
        aspect="Electrical & Plumbing",
        db_path=db_file,
        index_path=index_file,
    )
    assert len(res_elec) == 1
    assert res_elec[0]["id"] == row_id


def test_migration_script_enriches_single_aspect_rows(tmp_path):
    from scripts.migrate_aspect_arrays import migrate_database

    db_file = tmp_path / "legacy_migration.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            raw_text TEXT NOT NULL,
            language TEXT NOT NULL,
            sentiment TEXT,
            aspect TEXT,
            aspects TEXT NOT NULL DEFAULT '[]',
            urgency TEXT,
            theme TEXT,
            human_verified INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        "INSERT INTO feedback (timestamp, raw_text, language, sentiment, aspect, aspects, urgency, theme) "
        "VALUES ('2026-01-01', 'Mess food served is cold and tasteless', 'en', 'Negative', 'Food', '[]', 'High', 'Mess food')"
    )
    conn.execute(
        "INSERT INTO feedback (timestamp, raw_text, language, sentiment, aspect, aspects, urgency, theme) "
        "VALUES ('2026-01-01', 'Professor teaches very well in class', 'en', 'Positive', 'Faculty', '[]', 'Low', 'Great teaching')"
    )
    conn.commit()
    conn.close()

    result = migrate_database(db_path=db_file)
    assert result["total_rows"] == 2
    assert result["updated_rows"] == 2
    assert result["multi_aspect_rows"] == 2

    # Check migrated rows in SQLite
    records = get_all_feedback(db_path=db_file)
    assert len(records) == 2
    r_food = [r for r in records if "Mess" in r["raw_text"]][0]
    r_fac = [r for r in records if "Professor" in r["raw_text"]][0]

    assert len(r_food["aspect"]) >= 2
    assert "Food" in r_food["aspect"]
    assert "Hostel" in r_food["aspect"]

    assert len(r_fac["aspect"]) >= 2
    assert "Faculty" in r_fac["aspect"]
    assert "Academics" in r_fac["aspect"]



