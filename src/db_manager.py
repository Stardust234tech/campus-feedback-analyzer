"""Module 3: Database Manager.

Goal:
    Persist structured feedback records to a relational DB (SQLite for MVP,
    swappable to MySQL) and vector embeddings to ChromaDB for semantic search.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Any

import chromadb
from dotenv import load_dotenv

DEFAULT_SQLITE_DB_PATH = "campus_feedback.db"
DEFAULT_CHROMA_DB_PATH = "./chroma_db"
DEFAULT_COLLECTION_NAME = "feedback_vectors"

_CHROMA_CLIENTS: dict[str, Any] = {}


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database file path from argument, .env, or default."""
    load_dotenv()
    raw = str(db_path) if db_path is not None else (os.getenv("SQLITE_DB_PATH") or DEFAULT_SQLITE_DB_PATH)
    cleaned = raw.strip() or DEFAULT_SQLITE_DB_PATH
    return Path(cleaned)


def _resolve_chroma_path(chroma_path: str | Path | None = None) -> Path:
    """Resolve the ChromaDB persistence directory from argument, .env, or default."""
    load_dotenv()
    raw = (
        str(chroma_path)
        if chroma_path is not None
        else (os.getenv("CHROMA_DB_PATH") or DEFAULT_CHROMA_DB_PATH)
    )
    cleaned = raw.strip() or DEFAULT_CHROMA_DB_PATH
    return Path(cleaned)


def _to_float_vector(embedding: Sequence[float], *, label: str = "embedding") -> list[float]:
    """Validate and convert an embedding sequence into list[float]."""
    if isinstance(embedding, (str, bytes)) or not isinstance(embedding, Sequence) or len(embedding) == 0:
        raise ValueError(f"{label} must be a non-empty sequence of numbers.")
    try:
        return [float(value) for value in embedding]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain only numeric values.") from exc


def init_relational_db(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Initialize the relational database schema and return an open connection."""
    resolved_path = _resolve_db_path(db_path)
    if resolved_path.parent and str(resolved_path.parent) != ".":
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(resolved_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            raw_text TEXT NOT NULL,
            language TEXT NOT NULL,
            sentiment TEXT,
            aspect TEXT,
            urgency TEXT,
            theme TEXT,
            human_verified INTEGER NOT NULL DEFAULT 0
        )
        """
    )

    # Forward-compatible migration if an existing table lacks the theme column
    existing_columns = {
        row[1] for row in cursor.execute("PRAGMA table_info(feedback)").fetchall()
    }
    if "theme" not in existing_columns:
        cursor.execute("ALTER TABLE feedback ADD COLUMN theme TEXT")

    conn.commit()
    return conn


def get_chroma_collection(
    chroma_path: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Any:
    """Lazily initialize a persistent ChromaDB client and return the vector collection."""
    resolved_path = _resolve_chroma_path(chroma_path)
    resolved_path.mkdir(parents=True, exist_ok=True)
    cache_key = str(resolved_path.resolve())

    if cache_key not in _CHROMA_CLIENTS:
        _CHROMA_CLIENTS[cache_key] = chromadb.PersistentClient(path=str(resolved_path))

    client = _CHROMA_CLIENTS[cache_key]
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def clear_chroma_cache() -> None:
    """Clear cached ChromaDB clients."""
    for client in _CHROMA_CLIENTS.values():
        clear_fn = getattr(client, "clear_system_cache", None)
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                pass
    _CHROMA_CLIENTS.clear()


def store_feedback(
    text: str,
    language: str,
    ai_json: dict[str, Any],
    embedding: Sequence[float],
    *,
    db_path: str | Path | None = None,
    chroma_path: str | Path | None = None,
    collection: Any | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """Store analyzed feedback atomically in SQLite and ChromaDB.

    Returns:
        The SQLite row ID assigned to the inserted feedback record.

    Raises:
        ValueError: If inputs are invalid or `ai_json` contains an error payload.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Feedback text must be a non-empty string.")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("Language must be a non-empty string.")
    if not isinstance(ai_json, dict):
        raise ValueError("ai_json must be a dictionary.")
    if "error" in ai_json:
        raise ValueError(f"Cannot store errored AI analysis: {ai_json['error']}")

    vector = _to_float_vector(embedding, label="embedding")
    cleaned_text = text.strip()
    cleaned_language = language.strip()
    timestamp = datetime.now(timezone.utc).isoformat()

    sentiment = str(ai_json.get("sentiment") or "Unknown")
    aspect = str(ai_json.get("aspect") or "Unknown")
    urgency = str(ai_json.get("urgency") or "Unknown")
    theme = str(ai_json.get("theme") or "")

    active_collection = (
        collection
        if collection is not None
        else get_chroma_collection(chroma_path=chroma_path, collection_name=collection_name)
    )

    with closing(init_relational_db(db_path=db_path)) as conn:
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO feedback (timestamp, raw_text, language, sentiment, aspect, urgency, theme)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (timestamp, cleaned_text, cleaned_language, sentiment, aspect, urgency, theme),
            )
            row_id = int(cursor.lastrowid)

            active_collection.add(
                embeddings=[vector],
                documents=[cleaned_text],
                metadatas=[
                    {
                        "language": cleaned_language,
                        "sentiment": sentiment,
                        "aspect": aspect,
                        "urgency": urgency,
                        "theme": theme,
                        "timestamp": timestamp,
                    }
                ],
                ids=[str(row_id)],
            )
            conn.commit()
            return row_id
        except Exception:
            conn.rollback()
            raise


def get_all_feedback(
    db_path: str | Path | None = None,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve stored feedback records from SQLite, newest first."""
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError("limit must be a positive integer when provided.")

    with closing(init_relational_db(db_path=db_path)) as conn:
        cursor = conn.cursor()
        if limit is not None:
            rows = cursor.execute(
                "SELECT id, timestamp, raw_text, language, sentiment, aspect, urgency, theme, human_verified "
                "FROM feedback ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = cursor.execute(
                "SELECT id, timestamp, raw_text, language, sentiment, aspect, urgency, theme, human_verified "
                "FROM feedback ORDER BY id DESC"
            ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["human_verified"] = bool(item["human_verified"])
        results.append(item)
    return results


def search_similar_feedback(
    query_embedding: Sequence[float],
    *,
    n_results: int = 5,
    chroma_path: str | Path | None = None,
    collection: Any | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Perform semantic similarity search against stored feedback vectors in ChromaDB."""
    if not isinstance(n_results, int) or n_results <= 0:
        raise ValueError("n_results must be a positive integer.")

    query_vector = _to_float_vector(query_embedding, label="query_embedding")
    active_collection = (
        collection
        if collection is not None
        else get_chroma_collection(chroma_path=chroma_path, collection_name=collection_name)
    )

    total_count = int(active_collection.count())
    if total_count == 0:
        return []

    k = min(n_results, total_count)
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_vector],
        "n_results": k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        query_kwargs["where"] = where

    raw = active_collection.query(**query_kwargs)
    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    matches: list[dict[str, Any]] = []
    for index, doc_id in enumerate(ids):
        doc_text = docs[index] if index < len(docs) else ""
        meta = metas[index] if index < len(metas) and metas[index] is not None else {}
        dist = float(distances[index]) if index < len(distances) and distances[index] is not None else None
        matches.append(
            {
                "id": int(doc_id) if str(doc_id).isdigit() else doc_id,
                "text": doc_text,
                "distance": dist,
                "similarity": max(0.0, 1.0 - dist) if dist is not None else None,
                "metadata": meta,
            }
        )
    return matches


def mark_feedback_verified(
    feedback_id: int,
    verified: bool = True,
    *,
    db_path: str | Path | None = None,
    chroma_path: str | Path | None = None,
    collection: Any | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    sentiment: str | None = None,
    aspect: str | None = None,
    urgency: str | None = None,
) -> bool:
    """Update human verification status and optional corrected labels for a record."""
    if not isinstance(feedback_id, int) or feedback_id <= 0:
        raise ValueError("feedback_id must be a positive integer.")

    with closing(init_relational_db(db_path=db_path)) as conn:
        cursor = conn.cursor()
        existing = cursor.execute(
            "SELECT timestamp, language, sentiment, aspect, urgency, theme FROM feedback WHERE id = ?",
            (feedback_id,),
        ).fetchone()
        if existing is None:
            return False

        new_sentiment = sentiment if sentiment is not None else existing["sentiment"]
        new_aspect = aspect if aspect is not None else existing["aspect"]
        new_urgency = urgency if urgency is not None else existing["urgency"]

        cursor.execute(
            """
            UPDATE feedback
            SET human_verified = ?, sentiment = ?, aspect = ?, urgency = ?
            WHERE id = ?
            """,
            (1 if verified else 0, new_sentiment, new_aspect, new_urgency, feedback_id),
        )
        conn.commit()

    # Sync updated labels to ChromaDB metadata if a label changed and vector exists
    if any(value is not None for value in (sentiment, aspect, urgency)):
        active_collection = (
            collection
            if collection is not None
            else get_chroma_collection(chroma_path=chroma_path, collection_name=collection_name)
        )
        update_fn = getattr(active_collection, "update", None)
        if callable(update_fn) and int(active_collection.count()) > 0:
            try:
                update_fn(
                    ids=[str(feedback_id)],
                    metadatas=[
                        {
                            "language": str(existing["language"] or "Unknown"),
                            "sentiment": str(new_sentiment or "Unknown"),
                            "aspect": str(new_aspect or "Unknown"),
                            "urgency": str(new_urgency or "Unknown"),
                            "theme": str(existing["theme"] or ""),
                            "timestamp": str(existing["timestamp"] or ""),
                        }
                    ],
                )
            except Exception:
                pass

    return True
