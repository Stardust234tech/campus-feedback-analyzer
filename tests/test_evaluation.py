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
    clear_eval_cache,
    compare_engines_evaluation,
    evaluate_csv,
    evaluate_engine,
    evaluate_predictions,
    get_combined_evaluation_dataset,
    load_eval_cache,
    load_labelled_dataset,
    save_eval_cache,
)
from src.llm_engine import ASPECTS, SENTIMENTS, URGENCY_LEVELS, parse_aspect_list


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

    assert len(df) == 50
    assert set(df["language"].unique()) == {"en", "hi", "ta", "he", "te"}
    assert (df["language"].value_counts() == 10).all()
    assert set(df["sentiment"].unique()).issubset(set(SENTIMENTS))
    all_aspects = {asp for raw in df["aspect"] for asp in parse_aspect_list(raw)}
    assert all_aspects.issubset(set(ASPECTS))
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
    # Pick 1 sample per primary language (en, hi, ta) for fast end-to-end verification
    subset = df[df["language"].isin(["en", "hi", "ta"])].groupby("language", sort=False).head(1)
    from src.llm_engine import analyze_feedback

    preds = [analyze_feedback(text, model=model, host=host) for text in subset["raw_text"]]
    report = evaluate_predictions(subset, preds)

    assert report["total_samples"] == 3
    assert report["error_count"] == 0
    assert 0.0 <= report["sentiment"]["global_f1"] <= 1.0
    assert 0.0 <= report["aspect"]["global_f1"] <= 1.0
    assert set(report["sentiment"]["language_breakdown"].keys()) == {"en", "hi", "ta"}


def test_calculate_metrics_includes_class_breakdown():
    true = ["Positive", "Negative", "Positive", "Neutral"]
    pred = ["Positive", "Negative", "Negative", "Neutral"]
    langs = ["en", "en", "hi", "hi"]

    metrics = calculate_metrics(true, pred, langs)
    assert "class_breakdown" in metrics
    assert "Positive" in metrics["class_breakdown"]
    assert "Negative" in metrics["class_breakdown"]
    assert "Neutral" in metrics["class_breakdown"]
    assert metrics["class_breakdown"]["Neutral"] == pytest.approx(1.0)


def test_eval_cache_operations(tmp_path):
    cache_file = tmp_path / "test_cache.json"

    assert load_eval_cache(cache_file) == {}

    data = {"jev::hostel wifi broken": {"sentiment": "Negative", "aspect": "Hostel"}}
    save_eval_cache(data, cache_file)

    loaded = load_eval_cache(cache_file)
    assert loaded == data

    assert clear_eval_cache(cache_file) is True
    assert load_eval_cache(cache_file) == {}
    assert clear_eval_cache(cache_file) is False


def test_get_combined_evaluation_dataset_with_db(tmp_path):
    from src.db_manager import store_feedback

    db_file = tmp_path / "eval_combined.db"
    chroma_dir = tmp_path / "chroma_eval"

    # Store 1 verified feedback and 1 unverified feedback
    store_feedback(
        "New live library feedback from student",
        "en",
        {"sentiment": "Positive", "aspect": "Infrastructure", "urgency": "Low", "theme": "Good library"},
        [1.0, 0.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )
    store_feedback(
        "Mess dinner food needs improvement",
        "en",
        {"sentiment": "Negative", "aspect": "Food", "urgency": "High", "theme": "Improve food"},
        [0.0, 1.0, 0.0],
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    from src.db_manager import mark_feedback_verified

    mark_feedback_verified(
        2,
        verified=True,
        sentiment="Negative",
        aspect="Food",
        urgency="High",
        db_path=db_file,
        chroma_path=chroma_dir,
    )

    base_only = get_combined_evaluation_dataset(include_verified_db=False, db_path=db_file)
    assert len(base_only) == 50

    combined = get_combined_evaluation_dataset(include_verified_db=True, db_path=db_file)
    assert len(combined) == 51
    assert any("Mess dinner food" in text for text in combined["raw_text"])


def test_calculate_metrics_multi_label_aspect():
    true_aspects = [["Faculty", "Academics"], ["Hostel"], ["Library", "Electrical & Plumbing"]]
    pred_aspects = [["Faculty"], ["Hostel", "Internet & IT"], ["Library", "Electrical & Plumbing"]]
    langs = ["en", "hi", "ta"]

    report = calculate_metrics(true_aspects, pred_aspects, langs)
    assert 0.0 < report["global_f1"] <= 1.0
    assert 0.0 < report["global_accuracy"] <= 1.0
    assert "Faculty" in report["class_breakdown"]
    assert "Hostel" in report["class_breakdown"]
    assert report["total_samples"] == 3


def test_evaluate_engine_and_compare_mocked(tmp_path):
    cache_file = tmp_path / "engine_cache.json"

    df = pd.DataFrame(
        [
            {"raw_text": "Wi-Fi down in hostel", "language": "en", "sentiment": "Negative", "aspect": "Hostel", "urgency": "High"},
            {"raw_text": "Good math lectures", "language": "en", "sentiment": "Positive", "aspect": "Academics", "urgency": "Low"},
        ]
    )

    def fake_llm(text: str) -> dict[str, str]:
        if "Wi-Fi" in text:
            return {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High"}
        return {"sentiment": "Positive", "aspect": "Academics", "urgency": "Low"}

    def fake_jev(text: str) -> dict[str, str]:
        if "Wi-Fi" in text:
            return {"sentiment": "Negative", "aspect": "Hostel", "urgency": "High"}
        return {"sentiment": "Neutral", "aspect": "Academics", "urgency": "Low"}

    llm_report = evaluate_engine(df, engine="llm", use_cache=True, cache_path=cache_file, predict_fn=fake_llm)
    assert llm_report["engine"] == "llm"
    assert llm_report["sentiment"]["global_f1"] == pytest.approx(1.0)
    assert llm_report["cache_hits"] == 0
    assert llm_report["live_calls"] == 2

    # Second call should hit the cache for both texts!
    llm_report_cached = evaluate_engine(df, engine="llm", use_cache=True, cache_path=cache_file, predict_fn=fake_llm)
    assert llm_report_cached["cache_hits"] == 2
    assert llm_report_cached["live_calls"] == 0

    comp = compare_engines_evaluation(
        df,
        use_cache=True,
        cache_path=cache_file,
        predict_llm_fn=fake_llm,
        predict_jev_fn=fake_jev,
    )
    assert "llm" in comp and "jev" in comp and "comparison" in comp
    assert comp["comparison"]["sentiment_f1"]["llm"] == pytest.approx(1.0)
    assert comp["comparison"]["aspect_f1"]["delta"] == pytest.approx(0.0)


def test_select_balanced_subset_stratification():
    from src.evaluation import select_balanced_subset, load_labelled_dataset

    df = load_labelled_dataset()
    assert len(df) == 50

    subset_15 = select_balanced_subset(df, 15)
    assert len(subset_15) == 15
    counts_15 = subset_15["language"].value_counts().to_dict()
    assert counts_15.get("ta") == 3
    assert counts_15.get("en") == 3
    assert counts_15.get("hi") == 3
    assert counts_15.get("he") == 3
    assert counts_15.get("te") == 3

    subset_5 = select_balanced_subset(df, 5)
    assert len(subset_5) == 5
    counts_5 = subset_5["language"].value_counts().to_dict()
    assert counts_5.get("ta") == 1

    assert len(select_balanced_subset(df, 1)) == 1
    assert len(select_balanced_subset(df, 50)) == 50
    assert len(select_balanced_subset(df, None)) == 50


def test_predict_hybrid_pipeline_and_evaluation(monkeypatch, tmp_path):
    from src.llm_engine import predict_hybrid_pipeline
    from src.evaluation import evaluate_engine

    monkeypatch.setattr(
        "src.llm_engine.analyze_feedback_multimode",
        lambda text, **kw: {
            "sentiment": "Negative",
            "aspect": "Classroom",
            "aspects": ["Classroom"],
            "urgency": "High",
            "theme": "Issue reported",
            "engine": "llm",
        },
    )

    res = predict_hybrid_pipeline("The faculty members explain concepts very patiently", use_knn=False)
    assert res["aspect"] == "Faculty"
    assert res["engine"] == "hybrid"

    df = pd.DataFrame([
        {"raw_text": "The faculty was helpful", "language": "en", "sentiment": "Positive", "aspect": "Faculty", "urgency": "Low"},
        {"raw_text": "The hostel room is dirty", "language": "en", "sentiment": "Negative", "aspect": "Hostel", "urgency": "High"},
    ])
    cache_path = tmp_path / "hybrid_cache.json"
    report = evaluate_engine(df, engine="hybrid", use_cache=False, cache_path=cache_path)
    assert report["engine"] == "hybrid"
    assert "sentiment" in report and "aspect" in report



