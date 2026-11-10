"""Tests for Module 2: Multilingual Embeddings."""

from __future__ import annotations

import math
import os
from unittest.mock import MagicMock

from huggingface_hub import try_to_load_from_cache
import numpy as np
import pytest

from src.embedding_engine import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    clear_model_cache,
    get_embedding,
    get_embeddings,
)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    return dot / (norm_a * norm_b)


def _model_is_cached(model_name: str) -> bool:
    try:
        cached = try_to_load_from_cache(repo_id=model_name, filename="modules.json")
        return isinstance(cached, str)
    except Exception:
        return False


def test_get_embedding_returns_float_list():
    mock_model = MagicMock()
    mock_model.encode.return_value = np.ones(EMBEDDING_DIMENSION, dtype=np.float32)

    vector = get_embedding("  Hostel Wi-Fi is down  ", model=mock_model)

    assert isinstance(vector, list)
    assert len(vector) == EMBEDDING_DIMENSION
    assert all(isinstance(x, float) for x in vector)
    mock_model.encode.assert_called_once_with(
        "Hostel Wi-Fi is down",
        normalize_embeddings=True,
    )


def test_get_embedding_respects_normalize_flag():
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    vector = get_embedding("Sample text", model=mock_model, normalize=False)

    assert vector == [1.0, 2.0, 3.0]
    mock_model.encode.assert_called_once_with("Sample text", normalize_embeddings=False)


def test_get_embedding_supports_plain_list_return():
    mock_model = MagicMock()
    mock_model.encode.return_value = [0.25, -0.5, 0.75]

    vector = get_embedding("Mess food quality", model=mock_model)

    assert vector == [0.25, -0.5, 0.75]


def test_get_embedding_reads_env_and_caches_model(monkeypatch):
    clear_model_cache()
    custom_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    monkeypatch.setenv("EMBEDDING_MODEL", custom_model)

    mock_encoder = MagicMock()
    mock_encoder.encode.return_value = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    mock_cls = MagicMock(return_value=mock_encoder)
    monkeypatch.setattr("src.embedding_engine.SentenceTransformer", mock_cls)

    vec1 = get_embedding("First feedback")
    vec2 = get_embedding("Second feedback")

    mock_cls.assert_called_once_with(custom_model, local_files_only=True)
    assert len(vec1) == EMBEDDING_DIMENSION
    assert len(vec2) == EMBEDDING_DIMENSION
    assert mock_encoder.encode.call_count == 2
    clear_model_cache()


def test_get_embedding_falls_back_when_not_cached(monkeypatch):
    clear_model_cache()
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    monkeypatch.setenv("EMBEDDING_MODEL", model_name)

    mock_encoder = MagicMock()
    mock_encoder.encode.return_value = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)

    calls = []

    def fake_sentence_transformer(name, **kwargs):
        calls.append((name, kwargs))
        if kwargs.get("local_files_only"):
            raise OSError("Not in local cache")
        return mock_encoder

    monkeypatch.setattr("src.embedding_engine.SentenceTransformer", fake_sentence_transformer)

    vector = get_embedding("Uncached model test")

    assert len(vector) == EMBEDDING_DIMENSION
    assert calls == [
        (model_name, {"local_files_only": True}),
        (model_name, {}),
    ]
    clear_model_cache()


@pytest.mark.parametrize("bad_input", ["", "   \n\t ", None, 42])
def test_get_embedding_rejects_invalid_input(bad_input):
    mock_model = MagicMock()

    with pytest.raises(ValueError):
        get_embedding(bad_input, model=mock_model)

    mock_model.encode.assert_not_called()


def test_get_embeddings_batch_returns_aligned_vectors():
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array(
        [
            [0.1] * EMBEDDING_DIMENSION,
            [0.2] * EMBEDDING_DIMENSION,
        ],
        dtype=np.float32,
    )

    vectors = get_embeddings(["  First text ", "Second text  "], model=mock_model)

    assert len(vectors) == 2
    assert all(len(vec) == EMBEDDING_DIMENSION for vec in vectors)
    assert all(isinstance(val, float) for vec in vectors for val in vec)
    mock_model.encode.assert_called_once_with(
        ["First text", "Second text"],
        normalize_embeddings=True,
    )


@pytest.mark.parametrize(
    "bad_inputs",
    [[], "not a sequence of texts", ["valid", ""], ["valid", None]],
)
def test_get_embeddings_rejects_empty_or_invalid_sequence(bad_inputs):
    mock_model = MagicMock()

    with pytest.raises(ValueError):
        get_embeddings(bad_inputs, model=mock_model)

    mock_model.encode.assert_not_called()


@pytest.mark.integration
@pytest.mark.parametrize(
    "sample_text",
    [
        "The hostel Wi-Fi has been down for three days.",
        "हॉस्टल का वाई-फाई तीन दिनों से बंद है।",
        "விடுதியில் மூன்று நாட்களாக வைஃபை வேலை செய்யவில்லை.",
    ],
)
def test_live_embedding_dimensions_and_normalization(sample_text):
    model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    force_live = os.getenv("RUN_EMBEDDING_INTEGRATION") == "1"

    if not force_live and not _model_is_cached(model_name):
        pytest.skip(
            f"Embedding model '{model_name}' not cached locally; "
            "set RUN_EMBEDDING_INTEGRATION=1 to download and run live tests."
        )

    vector = get_embedding(sample_text, model_name=model_name)

    assert isinstance(vector, list)
    assert len(vector) == EMBEDDING_DIMENSION
    assert all(isinstance(v, float) for v in vector)
    norm = math.sqrt(sum(v * v for v in vector))
    assert norm == pytest.approx(1.0, abs=1e-4)


@pytest.mark.integration
def test_live_cross_lingual_semantic_alignment():
    model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    force_live = os.getenv("RUN_EMBEDDING_INTEGRATION") == "1"

    if not force_live and not _model_is_cached(model_name):
        pytest.skip(
            f"Embedding model '{model_name}' not cached locally; "
            "set RUN_EMBEDDING_INTEGRATION=1 to download and run live tests."
        )

    en_wifi = get_embedding("The hostel Wi-Fi is not working.", model_name=model_name)
    hi_wifi = get_embedding("हॉस्टल का वाई-फाई काम नहीं कर रहा है।", model_name=model_name)
    ta_wifi = get_embedding("விடுதியில் வைஃபை வேலை செய்யவில்லை.", model_name=model_name)
    unrelated_food = get_embedding("The canteen dosa and sambar are delicious.", model_name=model_name)

    sim_en_hi = _cosine_similarity(en_wifi, hi_wifi)
    sim_en_ta = _cosine_similarity(en_wifi, ta_wifi)
    sim_en_unrelated = _cosine_similarity(en_wifi, unrelated_food)

    assert sim_en_hi > sim_en_unrelated
    assert sim_en_ta > sim_en_unrelated
