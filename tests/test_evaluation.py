"""Tests for Module 4: Evaluation & Bias Metrics."""

from __future__ import annotations

import os
from pathlib import Path

import ollama
import pandas as pd
import pytest

from src.evaluation import (
    DEFAULT_TEST_DATASET_PATH,
    calculate_metrics,
    evaluate_csv,
    evaluate_predictions,
    load_labelled_dataset,
)
from src.llm_engine import ASPECTS, SENTIMENTS, URGENCY_LEVELS


def _ollama_is_ready(model: str, host: str) -> bool:
    try:
        client = ollama.Client(host=host)
        models_response = client.list()
        available = [m.model for m in getattr(models_response, "models", [])]
        return any(name == model or name.startswith(f"{model}:") for name in available)
    except Exception:
        return False


def test_calculate_metrics_perfect_predictions():
    true = ["Positive", "Negative", "Positive", "Negative", "Positive", "Negative"]
    pred = ["Positive", "Negative", "Positive", "Negative", "Positive", "Negative"]
    langs = ["en", "en", "hi", "hi", "ta", "ta"]

    metrics = calculate_metrics(true, pred, langs)

    assert metrics["global_f1"] == pytest.approx(1.0)
    assert metrics["global_accuracy"] == pytest.approx(1.0)
    assert metrics["language_breakdown"] == {
        "en": pytest.approx(1.0),
        "hi": pytest.approx(1.0),
        "ta": pytest.approx(1.0),
    }
    assert metrics["max_language_gap"] == pytest.approx(0.0)
    assert metrics["total_samples"] == 6


def test_calculate_metrics_detects_cross_language_gap():
    true = ["Positive", "Negative", "Positive", "Negative", "Positive", "Negative"]
    # Perfect on en and hi; misses one in ta -> lower F1 for ta
    pred = ["Positive", "Negative", "Positive", "Negative", "Negative", "Negative"]
    langs = ["en", "en", "hi", "hi", "ta", "ta"]

    metrics = calculate_metrics(true, pred, langs)

    assert metrics["language_breakdown"]["en"] == pytest.approx(1.0)
    assert metrics["language_breakdown"]["hi"] == pytest.approx(1.0)
    assert metrics["language_breakdown"]["ta"] < 0.5
    assert metrics["best_language"] in {"en", "hi"}
    assert metrics["worst_language"] == "ta"
    assert metrics["max_language_gap"] > 0.5
    assert metrics["language_details"]["ta"]["support"] == 2


def test_calculate_metrics_handles_none_and_whitespace():
    metrics = calculate_metrics(
        ["Positive", "Negative"],
        [None, " Negative "],
        ["en", "ta"],
    )

    assert metrics["language_breakdown"]["en"] == pytest.approx(0.0)
    assert metrics["language_breakdown"]["ta"] == pytest.approx(1.0)
    assert metrics["total_samples"] == 2


@pytest.mark.parametrize(
    ("true_labels", "pred_labels", "languages"),
    [
        ([], [], []),
        (["Positive"], ["Positive", "Negative"], ["en"]),
        (["Positive", "Negative"], ["Positive", "Negative"], ["en"]),
    ],
)
def test_calculate_metrics_validates_inputs(true_labels, pred_labels, languages):
    with pytest.raises(ValueError):
        calculate_metrics(true_labels, pred_labels, languages)


def test_human_labelled_test_dataset_schema_and_balance():
    df = load_labelled_dataset(DEFAULT_TEST_DATASET_PATH)

    assert len(df) == 15
    assert set(df["language"].unique()) == {"en", "hi", "ta"}
    assert (df["language"].value_counts() == 5).all()
    assert set(df["sentiment"].unique()).issubset(set(SENTIMENTS))
    assert set(df["aspect"].unique()) == set(ASPECTS)
    assert set(df["urgency"].unique()).issubset(set(URGENCY_LEVELS))
    assert df["raw_text"].astype(str).str.strip().ne("").all()
    assert df["theme"].astype(str).str.strip().ne("").all()


def test_load_labelled_dataset_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_labelled_dataset(tmp_path / "missing.csv")

    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("raw_text,language\nhello,en\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_labelled_dataset(bad_cols)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("raw_text,language,sentiment,aspect\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_labelled_dataset(empty_csv)


def test_evaluate_predictions_tracks_errors_and_dimensions():
    ground_truth = pd.DataFrame(
        [
            {"raw_text": "a", "language": "en", "sentiment": "Negative", "aspect": "Hostel", "urgency": "High"},
            {"raw_text": "b", "language": "hi", "sentiment": "Positive", "aspect": "Food", "urgency": "Low"},
        ]
    )
    preds = [
        {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High", "theme": "Fix wifi"},
        {"error": "Ollama timeout"},
    ]

    report = evaluate_predictions(ground_truth, preds)

    assert report["total_samples"] == 2
    assert report["error_count"] == 1
    assert report["sentiment"]["language_breakdown"]["en"] == pytest.approx(1.0)
    assert report["sentiment"]["language_breakdown"]["hi"] == pytest.approx(0.0)
    assert report["aspect"]["max_language_gap"] == pytest.approx(1.0)
    assert report["urgency"]["global_accuracy"] == pytest.approx(0.5)


def test_evaluate_csv_with_mock_predictor(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "raw_text,language,sentiment,aspect,urgency\n"
        "Wi-Fi down,en,Negative,Hostel,High\n"
        "Good class,ta,Positive,Academics,Low\n",
        encoding="utf-8",
    )

    def fake_predict(text: str) -> dict[str, str]:
        if "Wi-Fi" in text:
            return {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High", "theme": "Fix Wi-Fi"}
        return {"sentiment": "Positive", "aspect": "Academics", "urgency": "Low", "theme": "Great class"}

    report = evaluate_csv(csv_path, predict_fn=fake_predict)

    assert report["total_samples"] == 2
    assert report["error_count"] == 0
    assert report["sentiment"]["global_f1"] == pytest.approx(1.0)
    assert report["aspect"]["global_f1"] == pytest.approx(1.0)
    assert report["urgency"]["global_f1"] == pytest.approx(1.0)

    limited = evaluate_csv(csv_path, predict_fn=fake_predict, limit=1)
    assert limited["total_samples"] == 1


@pytest.mark.integration
def test_live_evaluate_csv_subset_with_ollama():
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    force_live = os.getenv("RUN_OLLAMA_INTEGRATION") == "1"

    if not force_live and not _ollama_is_ready(model=model, host=host):
        pytest.skip(
            f"Ollama server with model '{model}' not reachable at {host}; "
            "set RUN_OLLAMA_INTEGRATION=1 to require live execution."
        )

    df = load_labelled_dataset(DEFAULT_TEST_DATASET_PATH)
    # Pick 1 sample per language (en, hi, ta) for fast end-to-end verification
    subset = df.groupby("language", sort=False).head(1)
    from src.llm_engine import analyze_feedback

    preds = [analyze_feedback(text, model=model, host=host) for text in subset["raw_text"]]
    report = evaluate_predictions(subset, preds)

    assert report["total_samples"] == 3
    assert report["error_count"] == 0
    assert 0.0 <= report["sentiment"]["global_f1"] <= 1.0
    assert 0.0 <= report["aspect"]["global_f1"] <= 1.0
    assert set(report["sentiment"]["language_breakdown"].keys()) == {"en", "hi", "ta"}
