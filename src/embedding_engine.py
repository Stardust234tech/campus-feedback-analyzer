"""Module 2: Multilingual Embeddings.

Goal:
    Convert English, Hindi, and Tamil feedback text into mathematically
    comparable vector embeddings for semantic search.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from typing import Any

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSION = 384

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def _resolve_model_name(model_name: str | None = None) -> str:
    """Resolve the embedding model name from argument, environment, or default."""
    load_dotenv()
    resolved = (model_name or os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
    if not resolved:
        return DEFAULT_EMBEDDING_MODEL
    return resolved


def get_model(model_name: str | None = None) -> SentenceTransformer:
    """Lazily load and cache the SentenceTransformer model (offline-first if cached)."""
    resolved_name = _resolve_model_name(model_name)
    if resolved_name not in _MODEL_CACHE:
        try:
            _MODEL_CACHE[resolved_name] = SentenceTransformer(
                resolved_name,
                local_files_only=True,
            )
        except Exception:
            _MODEL_CACHE[resolved_name] = SentenceTransformer(resolved_name)
    return _MODEL_CACHE[resolved_name]


def clear_model_cache() -> None:
    """Clear cached SentenceTransformer instances."""
    _MODEL_CACHE.clear()


def _to_float_list(vector: Any) -> list[float]:
    """Convert a numpy array, tensor, or iterable into a plain Python list[float]."""
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(value) for value in vector]


def get_embedding(
    text: str,
    *,
    model_name: str | None = None,
    model: Any | None = None,
    normalize: bool = True,
) -> list[float]:
    """Return a 384-dimensional vector embedding list for the given text.

    Args:
        text: Feedback or query text in English, Hindi, or Tamil.
        model_name: Optional override for `EMBEDDING_MODEL`.
        model: Optional pre-loaded/mocked encoder exposing `.encode(...)`.
        normalize: Whether to L2-normalize the output vector (recommended for
            cosine similarity and ChromaDB).

    Returns:
        A list of floats representing the semantic embedding vector.

    Raises:
        ValueError: If `text` is not a non-empty string.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must be a non-empty string.")

    encoder = model if model is not None else get_model(model_name)
    raw_embedding = encoder.encode(text.strip(), normalize_embeddings=normalize)
    return _to_float_list(raw_embedding)


def get_embeddings(
    texts: Sequence[str],
    *,
    model_name: str | None = None,
    model: Any | None = None,
    normalize: bool = True,
) -> list[list[float]]:
    """Batch-encode multiple feedback texts into vector embedding lists.

    Args:
        texts: Non-empty sequence of non-empty text strings.
        model_name: Optional override for `EMBEDDING_MODEL`.
        model: Optional pre-loaded/mocked encoder exposing `.encode(...)`.
        normalize: Whether to L2-normalize each output vector.

    Returns:
        List of float embedding lists aligned with `texts`.

    Raises:
        ValueError: If `texts` is empty or contains invalid/empty strings.
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence) or len(texts) == 0:
        raise ValueError("Input texts must be a non-empty sequence of strings.")

    cleaned: list[str] = []
    for index, item in enumerate(texts):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Input text at index {index} must be a non-empty string.")
        cleaned.append(item.strip())

    encoder = model if model is not None else get_model(model_name)
    raw_embeddings = encoder.encode(cleaned, normalize_embeddings=normalize)
    return [_to_float_list(vec) for vec in raw_embeddings]
