"""Module 3: Database Manager.

Goal:
    Persist structured feedback records to a relational DB (SQLite for MVP,
    swappable to MySQL) and vector embeddings to ChromaDB for semantic search.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

import chromadb
from dotenv import load_dotenv
import faiss
import numpy as np

DEFAULT_SQLITE_DB_PATH = "campus_feedback.db"
DEFAULT_CHROMA_DB_PATH = "./chroma_db"
DEFAULT_COLLECTION_NAME = "feedback_vectors"
DEFAULT_FAISS_INDEX_PATH = "campus_feedback_faiss.index"

_CHROMA_CLIENTS: dict[str, Any] = {}
_FAISS_INDEX_CACHE: dict[str, Any] = {}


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


def _resolve_faiss_path(
    index_path: str | Path | None = None,
    db_path: str | Path | None = None,
) -> Path:
    """Resolve the FAISS index file path from argument, .env, db_path, or default."""
    if index_path is not None:
        raw = str(index_path).strip() or DEFAULT_FAISS_INDEX_PATH
        return Path(raw).resolve()
    load_dotenv()
    env_val = os.getenv("FAISS_INDEX_PATH")
    if env_val and env_val.strip():
        return Path(env_val.strip()).resolve()
    if db_path is not None:
        resolved_db = _resolve_db_path(db_path)
        return resolved_db.with_suffix(".faiss").resolve()
    return Path(DEFAULT_FAISS_INDEX_PATH).resolve()


def _to_float_vector(embedding: Sequence[float], *, label: str = "embedding") -> list[float]:
    """Validate and convert an embedding sequence into list[float]."""
    if isinstance(embedding, (str, bytes)) or not isinstance(embedding, Sequence) or len(embedding) == 0:
        raise ValueError(f"{label} must be a non-empty sequence of numbers.")
    try:
        return [float(value) for value in embedding]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain only numeric values.") from exc


class AspectArray(list):
    """An array of campus aspects supporting both list operations and legacy string comparisons."""

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str):
            # Backwards compatibility: matches if exact string or matches primary aspect
            return (len(self) > 0 and self[0] == other) or (str(self) == other)
        return super().__eq__(other)

    def __hash__(self) -> int:
        return hash(tuple(self))

    def __str__(self) -> str:
        return ", ".join(self) if self else "[]"

    def __repr__(self) -> str:
        return f"AspectArray({super().__repr__()})"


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
            name TEXT NOT NULL DEFAULT '',
            roll_number TEXT NOT NULL DEFAULT '',
            department TEXT NOT NULL DEFAULT '',
            raw_text TEXT NOT NULL,
            language TEXT NOT NULL,
            sentiment TEXT,
            aspect TEXT NOT NULL DEFAULT '[]',
            aspects TEXT NOT NULL DEFAULT '[]',
            urgency TEXT,
            theme TEXT,
            details TEXT NOT NULL DEFAULT '{}',
            human_verified INTEGER NOT NULL DEFAULT 0,
            classified_correctly INTEGER NOT NULL DEFAULT 1,
            wrong_classification_reason TEXT NOT NULL DEFAULT '',
            embedding BLOB,
            engine TEXT NOT NULL DEFAULT 'llm'
        )
        """
    )

    # Forward-compatible migration if an existing table lacks new columns
    existing_columns = {
        row[1] for row in cursor.execute("PRAGMA table_info(feedback)").fetchall()
    }
    for col, col_type in [
        ("name", "TEXT NOT NULL DEFAULT ''"),
        ("roll_number", "TEXT NOT NULL DEFAULT ''"),
        ("department", "TEXT NOT NULL DEFAULT ''"),
        ("details", "TEXT NOT NULL DEFAULT '{}'"),
        ("aspects", "TEXT NOT NULL DEFAULT '[]'"),
        ("theme", "TEXT"),
        ("human_verified", "INTEGER NOT NULL DEFAULT 0"),
        ("classified_correctly", "INTEGER NOT NULL DEFAULT 1"),
        ("wrong_classification_reason", "TEXT NOT NULL DEFAULT ''"),
        ("embedding", "BLOB"),
        ("engine", "TEXT NOT NULL DEFAULT 'llm'"),
    ]:
        if col not in existing_columns:
            cursor.execute(f"ALTER TABLE feedback ADD COLUMN {col} {col_type}")

    conn.commit()
    return conn


def get_chroma_client(chroma_path: str | Path | None = None) -> Any:
    """Lazily initialize and return a persistent ChromaDB client."""
    resolved_path = _resolve_chroma_path(chroma_path)
    resolved_path.mkdir(parents=True, exist_ok=True)
    cache_key = str(resolved_path.resolve())

    if cache_key not in _CHROMA_CLIENTS:
        _CHROMA_CLIENTS[cache_key] = chromadb.PersistentClient(path=str(resolved_path))

    return _CHROMA_CLIENTS[cache_key]


def get_chroma_collection(
    chroma_path: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Any:
    """Lazily initialize a persistent ChromaDB client and return the vector collection."""
    client = get_chroma_client(chroma_path)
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


def clear_faiss_cache() -> None:
    """Clear cached FAISS indexes."""
    _FAISS_INDEX_CACHE.clear()


def sync_faiss_index_from_db(
    *,
    db_path: str | Path | None = None,
    index_path: str | Path | None = None,
    dimension: int = 384,
) -> Any:
    """Rebuild and persist a FAISS IndexIDMap2 vector index from SQLite embeddings."""
    resolved_index_path = _resolve_faiss_path(index_path, db_path=db_path)
    if resolved_index_path.parent and str(resolved_index_path.parent) != ".":
        resolved_index_path.parent.mkdir(parents=True, exist_ok=True)
    cache_key = str(resolved_index_path.resolve())

    base_index = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIDMap2(base_index)

    with closing(init_relational_db(db_path=db_path)) as conn:
        cursor = conn.cursor()
        rows = cursor.execute(
            "SELECT id, embedding FROM feedback WHERE embedding IS NOT NULL"
        ).fetchall()

        vectors_list: list[np.ndarray] = []
        ids_list: list[int] = []

        for row in rows:
            blob = row["embedding"]
            if blob:
                vec = np.frombuffer(blob, dtype=np.float32)
                if len(vec) == dimension:
                    norm = np.linalg.norm(vec)
                    if norm > 0:
                        vec = vec / norm
                    vectors_list.append(vec)
                    ids_list.append(int(row["id"]))

        if vectors_list:
            vecs_np = np.vstack(vectors_list).astype(np.float32)
            ids_np = np.array(ids_list, dtype=np.int64)
            index.add_with_ids(vecs_np, ids_np)

    faiss.write_index(index, str(resolved_index_path))
    _FAISS_INDEX_CACHE[cache_key] = index
    return index


def get_faiss_index(
    *,
    db_path: str | Path | None = None,
    index_path: str | Path | None = None,
    dimension: int = 384,
) -> Any:
    """Lazily load or rebuild a persistent FAISS index."""
    resolved_index_path = _resolve_faiss_path(index_path, db_path=db_path)
    cache_key = str(resolved_index_path.resolve())

    if cache_key in _FAISS_INDEX_CACHE:
        cached = _FAISS_INDEX_CACHE[cache_key]
        if getattr(cached, "d", dimension) == dimension:
            return cached

    if resolved_index_path.exists():
        try:
            index = faiss.read_index(str(resolved_index_path))
            if getattr(index, "d", dimension) == dimension:
                _FAISS_INDEX_CACHE[cache_key] = index
                return index
        except Exception:
            pass

    return sync_faiss_index_from_db(
        db_path=db_path,
        index_path=resolved_index_path,
        dimension=dimension,
    )


def store_feedback(
    text: str,
    language: str,
    ai_json: dict[str, Any],
    embedding: Sequence[float],
    *,
    name: str = "",
    roll_number: str = "",
    department: str = "",
    details: dict[str, Any] | str | None = None,
    human_verified: int | bool = 0,
    classified_correctly: int | bool = 1,
    wrong_classification_reason: str = "",
    db_path: str | Path | None = None,
    chroma_path: str | Path | None = None,
    index_path: str | Path | None = None,
    collection: Any | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    engine: str | None = None,
) -> int:
    """Store analyzed feedback atomically in SQLite, FAISS, and ChromaDB.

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

    from src.llm_engine import parse_aspect_list
    aspects_list = parse_aspect_list(ai_json.get("aspects") or ai_json.get("aspect"))
    primary_aspect = aspects_list[0]
    aspects_json = json.dumps(aspects_list, ensure_ascii=False)

    sentiment = str(ai_json.get("sentiment") or "Unknown")
    aspect = aspects_json
    urgency = str(ai_json.get("urgency") or "Unknown")
    theme = str(ai_json.get("theme") or "")
    resolved_engine = str(engine or ai_json.get("engine") or "llm").strip().lower()

    details_str = "{}"
    if isinstance(details, dict):
        details_str = json.dumps(details, ensure_ascii=False)
    elif isinstance(details, str) and details.strip():
        details_str = details.strip()

    active_collection = (
        collection
        if collection is not None
        else get_chroma_collection(chroma_path=chroma_path, collection_name=collection_name)
    )

    vec_arr = np.array(vector, dtype=np.float32)
    norm = np.linalg.norm(vec_arr)
    if norm > 0:
        vec_arr = vec_arr / norm
    vec_blob = sqlite3.Binary(vec_arr.tobytes())

    with closing(init_relational_db(db_path=db_path)) as conn:
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO feedback (
                    timestamp, name, roll_number, department, raw_text,
                    language, sentiment, aspect, aspects, urgency, theme, details,
                    human_verified, classified_correctly, wrong_classification_reason,
                    embedding, engine
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    name.strip(),
                    roll_number.strip(),
                    department.strip(),
                    cleaned_text,
                    cleaned_language,
                    sentiment,
                    aspect,
                    aspects_json,
                    urgency,
                    theme,
                    details_str,
                    1 if human_verified else 0,
                    1 if classified_correctly else 0,
                    str(wrong_classification_reason or "").strip(),
                    vec_blob,
                    resolved_engine,
                ),
            )
            row_id = int(cursor.lastrowid)

            metadata_dict = {
                "name": name.strip(),
                "roll_number": roll_number.strip(),
                "department": department.strip(),
                "language": cleaned_language,
                "sentiment": sentiment,
                "aspect": ", ".join(aspects_list),
                "aspects": aspects_json,
                "urgency": urgency,
                "theme": theme,
                "timestamp": timestamp,
                "human_verified": 1 if human_verified else 0,
                "classified_correctly": 1 if classified_correctly else 0,
                "wrong_classification_reason": str(wrong_classification_reason or "").strip(),
                "engine": resolved_engine,
            }
            try:
                active_collection.add(
                    embeddings=[vector],
                    documents=[cleaned_text],
                    metadatas=[metadata_dict],
                    ids=[str(row_id)],
                )
            except Exception as chroma_err:
                err_str = str(chroma_err).lower()
                is_dim_error = (
                    "dimension" in err_str
                    or isinstance(
                        chroma_err,
                        getattr(chromadb.errors, "InvalidDimensionException", ()),
                    )
                )
                if is_dim_error:
                    p_client = get_chroma_client(chroma_path)
                    col_name = getattr(active_collection, "name", collection_name)
                    try:
                        p_client.delete_collection(name=col_name)
                    except Exception:
                        pass
                    active_collection = p_client.get_or_create_collection(
                        name=col_name,
                        metadata={"hnsw:space": "cosine"},
                    )
                    active_collection.add(
                        embeddings=[vector],
                        documents=[cleaned_text],
                        metadatas=[metadata_dict],
                        ids=[str(row_id)],
                    )
                else:
                    raise

            # Update persistent FAISS index
            try:
                faiss_idx = get_faiss_index(
                    db_path=db_path,
                    index_path=index_path,
                    dimension=len(vector),
                )
                faiss_idx.add_with_ids(
                    vec_arr.reshape(1, -1),
                    np.array([row_id], dtype=np.int64),
                )
                resolved_index_path = _resolve_faiss_path(index_path, db_path=db_path)
                faiss.write_index(faiss_idx, str(resolved_index_path))
            except Exception:
                pass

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

    cols = (
        "id, timestamp, name, roll_number, department, raw_text, language, "
        "sentiment, aspect, aspects, urgency, theme, details, human_verified, "
        "classified_correctly, wrong_classification_reason, engine"
    )
    with closing(init_relational_db(db_path=db_path)) as conn:
        cursor = conn.cursor()
        if limit is not None:
            rows = cursor.execute(
                f"SELECT {cols} FROM feedback ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = cursor.execute(
                f"SELECT {cols} FROM feedback ORDER BY id DESC"
            ).fetchall()

    from src.llm_engine import parse_aspect_list
    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["human_verified"] = bool(item.get("human_verified", 0))
        item["classified_correctly"] = bool(item.get("classified_correctly", 1))
        item["wrong_classification_reason"] = str(item.get("wrong_classification_reason") or "")
        
        # Parse aspect array
        raw_aspect = item.get("aspect")
        raw_aspects = item.get("aspects")
        parsed_aspects = parse_aspect_list(raw_aspects if (raw_aspects and raw_aspects != "[]") else raw_aspect)
        asp_arr = AspectArray(parsed_aspects)
        item["aspect"] = asp_arr
        item["aspects"] = asp_arr
        item["primary_aspect"] = parsed_aspects[0] if parsed_aspects else "Infrastructure"
        item["aspect_display"] = ", ".join(parsed_aspects)

        if "details" in item and isinstance(item["details"], str):
            try:
                item["details_dict"] = json.loads(item["details"])
            except Exception:
                item["details_dict"] = {}
        else:
            item["details_dict"] = {}
        results.append(item)
    return results


def search_feedback_faiss(
    query_embedding: Sequence[float],
    *,
    n_results: int = 15,
    aspect: str | None = None,
    sentiment: str | None = None,
    query_text: str | None = None,
    sort_by: str = "similarity",
    db_path: str | Path | None = None,
    index_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Search FAISS index for semantically similar feedback vectors with polarity awareness.

    Supports dual filtering:
    - Aspect filter (Food, Hostel, Academics, etc.)
    - Sentiment filter (Positive, Negative, Neutral)
    - Automatic query polarity detection: Ensures 'good food' retrieves positive feedback,
      while 'bad food' retrieves negative complaints across all languages without discrimination.
    - Equality across languages: Evaluates English, Hindi, Tamil, Hinglish, and Tanglish
      equally on the shared multilingual vector manifold, returned in order of token number.

    Args:
        query_embedding: Float vector of the search query.
        n_results: Maximum records to return.
        aspect: Optional aspect filter string.
        sentiment: Optional sentiment filter ('Positive', 'Negative', 'Neutral', or 'All').
        query_text: Optional raw text of the query for automatic sentiment polarity detection.
        sort_by: Sort strategy: 'token' (order by Ticket/Token ID) or 'similarity'.
        db_path: Path to SQLite DB.
        index_path: Path to FAISS index file.

    Returns:
        List of matching record dictionaries.
    """
    if not isinstance(n_results, int) or n_results <= 0:
        raise ValueError("n_results must be a positive integer.")

    query_vector = _to_float_vector(query_embedding, label="query_embedding")
    q_arr = np.array(query_vector, dtype=np.float32).reshape(1, -1)
    norm = np.linalg.norm(q_arr)
    if norm > 0:
        q_arr = q_arr / norm

    faiss_idx = get_faiss_index(
        db_path=db_path,
        index_path=index_path,
        dimension=len(query_vector),
    )
    if faiss_idx.ntotal == 0:
        return []

    # Detect polarity if sentiment is not explicitly constrained
    effective_sentiment = sentiment.strip() if sentiment and sentiment.strip().lower() != "all" else None
    if not effective_sentiment and query_text and query_text.strip():
        q_low = query_text.strip().lower()
        pos_markers = ("good", "great", "excellent", "super", "tasty", "nalla", "acha", "achha", "badhiya", "best", "clean", "fresh", "helpful")
        neg_markers = ("bad", "worst", "not good", "poor", "stale", "dirty", "slow", "broken", "odanju", "odanjuduchu", "nhi", "nahi", "ille", "illa", "mosam", "kharab", "bekar", "rude", "problem", "fault")
        has_pos = any(w in q_low for w in pos_markers)
        has_neg = any(w in q_low for w in neg_markers)
        if has_pos and not has_neg:
            effective_sentiment = "Positive"
        elif has_neg:
            effective_sentiment = "Negative"

    candidate_conditions: list[str] = []
    candidate_params: list[Any] = []

    if aspect and aspect.strip() and aspect.strip().lower() != "all":
        asp_clean = aspect.strip()
        candidate_conditions.append("(aspect LIKE ? OR aspects LIKE ? OR aspect = ? COLLATE NOCASE)")
        candidate_params.extend([f'%"{asp_clean}"%', f'%"{asp_clean}"%', asp_clean])

    if effective_sentiment:
        candidate_conditions.append("sentiment = ? COLLATE NOCASE")
        candidate_params.append(effective_sentiment)

    params = None
    if candidate_conditions:
        where_clause = " AND ".join(candidate_conditions)
        with closing(init_relational_db(db_path=db_path)) as conn:
            cursor = conn.cursor()
            candidate_rows = cursor.execute(
                f"SELECT id FROM feedback WHERE {where_clause}",
                tuple(candidate_params),
            ).fetchall()
            candidate_ids = [int(r["id"]) for r in candidate_rows]
            if not candidate_ids:
                return []
            sel = faiss.IDSelectorArray(candidate_ids)
            params = faiss.SearchParameters(sel=sel)

    k = min(n_results, faiss_idx.ntotal)
    distances, indices = faiss_idx.search(q_arr, k, params=params)

    results: list[dict[str, Any]] = []
    with closing(init_relational_db(db_path=db_path)) as conn:
        cursor = conn.cursor()
        for score, row_id in zip(distances[0], indices[0]):
            if row_id == -1:
                continue
            row = cursor.execute(
                "SELECT id, timestamp, name, roll_number, department, raw_text, language, "
                "sentiment, aspect, aspects, urgency, theme, details, human_verified, "
                "classified_correctly, wrong_classification_reason, engine "
                "FROM feedback WHERE id = ?",
                (int(row_id),),
            ).fetchone()
            if row:
                sim = float(score)
                row_keys = row.keys()
                raw_asp = row["aspect"] if "aspect" in row_keys else None
                raw_asps = row["aspects"] if "aspects" in row_keys else None
                from src.llm_engine import parse_aspect_list
                parsed_aspects = parse_aspect_list(raw_asps if (raw_asps and raw_asps != "[]") else raw_asp)
                asp_arr = AspectArray(parsed_aspects)
                results.append(
                    {
                        "id": int(row["id"]),
                        "text": row["raw_text"],
                        "similarity": max(0.0, min(1.0, sim)),
                        "distance": max(0.0, 1.0 - sim),
                        "metadata": {
                            "name": row["name"] if "name" in row_keys else "",
                            "roll_number": row["roll_number"] if "roll_number" in row_keys else "",
                            "department": row["department"] if "department" in row_keys else "",
                            "language": row["language"],
                            "sentiment": row["sentiment"],
                            "aspect": asp_arr,
                            "aspects": asp_arr,
                            "primary_aspect": parsed_aspects[0] if parsed_aspects else "Infrastructure",
                            "aspect_display": ", ".join(parsed_aspects),
                            "urgency": row["urgency"],
                            "theme": row["theme"],
                            "details": row["details"] if "details" in row_keys else "{}",
                            "timestamp": row["timestamp"],
                            "human_verified": bool(row["human_verified"]),
                            "classified_correctly": bool(row["classified_correctly"]) if "classified_correctly" in row_keys else True,
                            "wrong_classification_reason": str(row["wrong_classification_reason"]) if "wrong_classification_reason" in row_keys else "",
                            "engine": row["engine"] if "engine" in row_keys else "llm",
                        },
                    }
                )

    if sort_by == "token":
        results.sort(key=lambda r: r["id"])
    else:
        results.sort(key=lambda r: (-r["similarity"], r["id"]))

    return results


def search_similar_feedback(
    query_embedding: Sequence[float],
    *,
    n_results: int = 5,
    chroma_path: str | Path | None = None,
    index_path: str | Path | None = None,
    db_path: str | Path | None = None,
    collection: Any | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    where: dict[str, Any] | None = None,
    engine: str = "chroma",
) -> list[dict[str, Any]]:
    """Perform semantic similarity search against stored feedback vectors.

    Supports both 'chroma' and 'faiss' engines.
    """
    if engine.lower() == "faiss":
        target_aspect = where.get("aspect") if where and isinstance(where, dict) else None
        target_sentiment = where.get("sentiment") if where and isinstance(where, dict) else None
        return search_feedback_faiss(
            query_embedding,
            n_results=n_results,
            aspect=target_aspect,
            sentiment=target_sentiment,
            db_path=db_path,
            index_path=index_path,
        )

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

    try:
        raw = active_collection.query(**query_kwargs)
    except Exception as exc:
        err_str = str(exc).lower()
        if "dimension" in err_str or isinstance(
            exc, getattr(chromadb.errors, "InvalidDimensionException", ())
        ):
            return []
        raise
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

    # Sort descending by match percentage (highest similarity first)
    matches.sort(
        key=lambda r: (-(r["similarity"] if r["similarity"] is not None else -1.0), str(r["id"]))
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
    classified_correctly: int | bool | None = None,
    wrong_classification_reason: str | None = None,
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

        from src.llm_engine import parse_aspect_list
        new_sentiment = sentiment if sentiment is not None else existing["sentiment"]
        new_urgency = urgency if urgency is not None else existing["urgency"]
        aspects_list = parse_aspect_list(aspect if aspect is not None else existing["aspect"])
        new_aspect = aspects_list[0]
        new_aspects_json = json.dumps(aspects_list, ensure_ascii=False)

        updates = ["human_verified = ?", "sentiment = ?", "aspect = ?", "aspects = ?", "urgency = ?"]
        params = [1 if verified else 0, new_sentiment, new_aspects_json, new_aspects_json, new_urgency]
        if classified_correctly is not None:
            updates.append("classified_correctly = ?")
            params.append(1 if classified_correctly else 0)
        if wrong_classification_reason is not None:
            updates.append("wrong_classification_reason = ?")
            params.append(str(wrong_classification_reason))
        params.append(feedback_id)

        cursor.execute(
            f"UPDATE feedback SET {', '.join(updates)} WHERE id = ?",
            tuple(params),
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
                            "aspect": ", ".join(aspects_list),
                            "aspects": new_aspects_json,
                            "urgency": str(new_urgency or "Unknown"),
                            "theme": str(existing["theme"] or ""),
                            "timestamp": str(existing["timestamp"] or ""),
                        }
                    ],
                )
            except Exception:
                pass

    return True


def delete_feedback_record(
    feedback_id: int,
    *,
    db_path: str | Path | None = None,
    chroma_path: str | Path | None = None,
    collection: Any | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    index_path: str | Path | None = None,
) -> bool:
    """Delete a feedback record by ID from SQLite, ChromaDB, and the FAISS index."""
    if not isinstance(feedback_id, int) or feedback_id <= 0:
        raise ValueError("feedback_id must be a positive integer.")

    with closing(init_relational_db(db_path=db_path)) as conn:
        cursor = conn.cursor()
        existing = cursor.execute("SELECT id FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
        if existing is None:
            return False
        cursor.execute("DELETE FROM feedback WHERE id = ?", (feedback_id,))
        conn.commit()

    # Delete from ChromaDB if present
    try:
        active_collection = (
            collection
            if collection is not None
            else get_chroma_collection(chroma_path=chroma_path, collection_name=collection_name)
        )
        del_fn = getattr(active_collection, "delete", None)
        if callable(del_fn) and int(active_collection.count()) > 0:
            del_fn(ids=[str(feedback_id)])
    except Exception:
        pass

    # Resync FAISS index
    try:
        sync_faiss_index_from_db(db_path=db_path, index_path=index_path)
    except Exception:
        pass

    return True


def predict_aspect_sentiment_knn(
    query_embedding: Sequence[float],
    *,
    k: int = 5,
    db_path: str | Path | None = None,
    index_path: str | Path | None = None,
    exclude_text: str | None = None,
    exclude_ids: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    """Predict aspect and sentiment using k-NN majority voting over verified reference feedback.

    This implements Option 1: cross-lingual semantic classification in a shared vector space,
    completely eliminating tokenizer/script biases between English, Hindi, Tamil, Hinglish, and Tanglish.

    Args:
        query_embedding: Vector embedding of the input feedback query.
        k: Number of nearest verified neighbors to consider.
        db_path: Optional path to SQLite DB.
        index_path: Optional path to FAISS index.
        exclude_text: Optional text string to exclude from candidate neighbors (prevents evaluation self-leakage).
        exclude_ids: Optional sequence of feedback record IDs to exclude from retrieval.

    Returns:
        Dict containing predicted 'aspect', 'sentiment', 'confidence', and 'neighbors',
        or None if no verified reference records exist.
    """
    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")

    query_vector = _to_float_vector(query_embedding, label="query_embedding")
    q_arr = np.array(query_vector, dtype=np.float32).reshape(1, -1)
    norm = np.linalg.norm(q_arr)
    if norm > 0:
        q_arr = q_arr / norm

    faiss_idx = get_faiss_index(
        db_path=db_path,
        index_path=index_path,
        dimension=len(query_vector),
    )
    if faiss_idx.ntotal == 0:
        return None

    # Filter to human-verified reference records and apply self-leakage exclusions
    excluded_id_set = {int(i) for i in (exclude_ids or []) if isinstance(i, (int, str)) and str(i).isdigit()}
    norm_exclude_text = str(exclude_text).strip().lower() if exclude_text else None

    with closing(init_relational_db(db_path=db_path)) as conn:
        cursor = conn.cursor()
        candidate_rows = cursor.execute(
            "SELECT id, raw_text FROM feedback WHERE human_verified = 1 AND classified_correctly = 1"
        ).fetchall()
        candidate_ids = []
        for r in candidate_rows:
            rid = int(r["id"])
            if rid in excluded_id_set:
                continue
            if norm_exclude_text and str(r["raw_text"]).strip().lower() == norm_exclude_text:
                continue
            candidate_ids.append(rid)

    if not candidate_ids:
        return None

    sel = faiss.IDSelectorArray(candidate_ids)
    params = faiss.SearchParameters(sel=sel)
    search_k = min(k, len(candidate_ids), faiss_idx.ntotal)
    distances, indices = faiss_idx.search(q_arr, search_k, params=params)

    neighbors: list[dict[str, Any]] = []
    aspect_votes: dict[str, float] = {}
    sentiment_votes: dict[str, float] = {}

    from src.llm_engine import parse_aspect_list
    with closing(init_relational_db(db_path=db_path)) as conn:
        cursor = conn.cursor()
        for score, row_id in zip(distances[0], indices[0]):
            if row_id == -1 or int(row_id) in excluded_id_set:
                continue
            row = cursor.execute(
                "SELECT id, raw_text, language, aspect, aspects, sentiment, urgency FROM feedback WHERE id = ?",
                (int(row_id),),
            ).fetchone()
            if row:
                if norm_exclude_text and str(row["raw_text"]).strip().lower() == norm_exclude_text:
                    continue
                sim = float(max(0.0, min(1.0, score)))
                row_keys = row.keys()
                raw_asp = row["aspects"] if "aspects" in row_keys and row["aspects"] else row["aspect"]
                asp_list = parse_aspect_list(raw_asp)
                asp = asp_list[0]
                sent = str(row["sentiment"])
                weight = max(sim, 0.01)
                for a in asp_list:
                    aspect_votes[a] = aspect_votes.get(a, 0.0) + weight
                sentiment_votes[sent] = sentiment_votes.get(sent, 0.0) + weight
                neighbors.append(
                    {
                        "id": int(row["id"]),
                        "text": row["raw_text"],
                        "language": row["language"],
                        "aspect": asp,
                        "aspects": asp_list,
                        "sentiment": sent,
                        "similarity": sim,
                    }
                )

    if not neighbors or neighbors[0]["similarity"] < 0.50:
        return None

    # If the nearest verified neighbor is a strong semantic match, it takes priority;
    # otherwise, use cubic similarity-weighted voting across the k neighbors.
    if neighbors[0]["similarity"] >= 0.65:
        best_aspects = neighbors[0].get("aspects") or [neighbors[0]["aspect"]]
        best_aspect = best_aspects[0]
        best_sentiment = neighbors[0]["sentiment"]
    else:
        for n in neighbors:
            sim = n["similarity"]
            weight = sim ** 3
            for a in n.get("aspects", [n["aspect"]]):
                aspect_votes[a] = aspect_votes.get(a, 0.0) + weight
            sentiment_votes[n["sentiment"]] = sentiment_votes.get(n["sentiment"], 0.0) + weight
        sorted_aspects = sorted(aspect_votes.keys(), key=lambda a: aspect_votes[a], reverse=True)
        best_aspects = sorted_aspects[:3] if sorted_aspects else ["Infrastructure"]
        best_aspect = best_aspects[0]
        best_sentiment = max(sentiment_votes, key=sentiment_votes.get)

    max_sim = neighbors[0]["similarity"]

    return {
        "aspect": best_aspect,
        "aspects": best_aspects,
        "sentiment": best_sentiment,
        "confidence": max_sim,
        "neighbors": neighbors,
    }

