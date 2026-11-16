"""Module 4: Evaluation & Bias Metrics.

Goal:
    Track system quality, compute macro and per-class F1 scores, measure per-language
    performance disparities across English, Hindi, Tamil, Hinglish, and Tanglish feedback,
    and enable side-by-side benchmarking between local LLM and JEV decision engines.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import closing
import json
from pathlib import Path
import time
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

DEFAULT_TEST_DATASET_PATH = Path("data/human_labelled_test.csv")
DEFAULT_EVAL_CACHE_PATH = Path("data/jev_eval_cache.json")
REQUIRED_DATASET_COLUMNS = ("raw_text", "language", "sentiment", "aspect")


def _clean_label(value: Any) -> str:
    """Normalize a predicted or ground-truth label value to a non-empty string."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Unknown"
    cleaned = str(value).strip()
    return cleaned if cleaned else "Unknown"


def load_eval_cache(cache_path: str | Path | None = None) -> dict[str, Any]:
    """Load cached model predictions from JSON file."""
    path = Path(cache_path or DEFAULT_EVAL_CACHE_PATH)
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_eval_cache(cache_data: dict[str, Any], cache_path: str | Path | None = None) -> None:
    """Save cached model predictions to JSON file atomically."""
    path = Path(cache_path or DEFAULT_EVAL_CACHE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)
        temp_path.replace(path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()


def clear_eval_cache(cache_path: str | Path | None = None) -> bool:
    """Delete the evaluation cache file if it exists."""
    path = Path(cache_path or DEFAULT_EVAL_CACHE_PATH)
    if path.exists():
        path.unlink()
        return True
    return False


def calculate_metrics(
    true_labels: Sequence[Any],
    predicted_labels: Sequence[Any],
    languages: Sequence[Any],
) -> dict[str, Any]:
    """Calculate global macro F1, accuracy, per-class F1, and cross-language fairness metrics.

    Args:
        true_labels: Ground-truth labels (e.g., sentiments or aspects).
        predicted_labels: Model-predicted labels aligned with `true_labels`.
        languages: Language codes (e.g., 'en', 'hi', 'ta', 'he', 'te') aligned with `true_labels`.

    Returns:
        Dictionary containing:
            - global_f1: Overall macro F1 score across all samples
            - global_accuracy: Overall accuracy across all samples
            - class_breakdown: Mapping from class label to F1 score
            - language_breakdown: Mapping from language code to macro F1 score
            - language_details: Per-language F1, accuracy, and sample support
            - max_language_gap: Difference between highest and lowest language F1
            - best_language: Language code with highest macro F1
            - worst_language: Language code with lowest macro F1
            - total_samples: Total number of evaluated samples

    Raises:
        ValueError: If inputs are empty or have mismatched lengths.
    """
    true_list = list(true_labels)
    pred_list = list(predicted_labels)
    lang_list = list(languages)

    if not true_list:
        raise ValueError("Input label sequences must not be empty.")
    if not (len(true_list) == len(pred_list) == len(lang_list)):
        raise ValueError(
            "true_labels, predicted_labels, and languages must have the same length."
        )

    df = pd.DataFrame(
        {
            "true": [_clean_label(v) for v in true_list],
            "pred": [_clean_label(v) for v in pred_list],
            "lang": [_clean_label(v) for v in lang_list],
        }
    )

    global_f1 = float(f1_score(df["true"], df["pred"], average="macro", zero_division=0))
    global_accuracy = float(accuracy_score(df["true"], df["pred"]))

    # Per-class F1 scores
    unique_classes = sorted(list(set(df["true"]).union(set(df["pred"]))))
    class_f1_array = f1_score(
        df["true"], df["pred"], labels=unique_classes, average=None, zero_division=0
    )
    class_breakdown: dict[str, float] = {
        cls_name: float(score) for cls_name, score in zip(unique_classes, class_f1_array)
    }

    lang_scores: dict[str, float] = {}
    lang_details: dict[str, dict[str, float | int]] = {}
    for lang in df["lang"].unique():
        subset = df[df["lang"] == lang]
        lang_f1 = float(
            f1_score(subset["true"], subset["pred"], average="macro", zero_division=0)
        )
        lang_acc = float(accuracy_score(subset["true"], subset["pred"]))
        lang_scores[lang] = lang_f1
        lang_details[lang] = {
            "f1": lang_f1,
            "accuracy": lang_acc,
            "support": int(len(subset)),
        }

    best_language = max(lang_scores, key=lang_scores.get)
    worst_language = min(lang_scores, key=lang_scores.get)
    max_language_gap = float(lang_scores[best_language] - lang_scores[worst_language])

    return {
        "global_f1": global_f1,
        "global_accuracy": global_accuracy,
        "class_breakdown": class_breakdown,
        "language_breakdown": lang_scores,
        "language_details": lang_details,
        "max_language_gap": max_language_gap,
        "best_language": best_language,
        "worst_language": worst_language,
        "total_samples": int(len(df)),
    }


def load_labelled_dataset(csv_path: str | Path = DEFAULT_TEST_DATASET_PATH) -> pd.DataFrame:
    """Load and validate a ground-truth CSV dataset for evaluation."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    df = pd.read_csv(path, encoding="utf-8")
    missing = [col for col in REQUIRED_DATASET_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Evaluation dataset missing required columns: {missing}")
    if df.empty:
        raise ValueError(f"Evaluation dataset is empty: {path}")
    return df


def get_combined_evaluation_dataset(
    csv_path: str | Path = DEFAULT_TEST_DATASET_PATH,
    *,
    include_verified_db: bool = True,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load base benchmark CSV and optionally append human-verified SQLite records.

    Deduplicates against base benchmark entries by normalized text.
    """
    base_df = load_labelled_dataset(csv_path)

    if not include_verified_db:
        return base_df

    try:
        from src.db_manager import init_relational_db

        with closing(init_relational_db(db_path=db_path)) as conn:
            cursor = conn.cursor()
            rows = cursor.execute(
                "SELECT raw_text, language, sentiment, aspect, urgency, theme "
                "FROM feedback WHERE human_verified = 1"
            ).fetchall()

        if not rows:
            return base_df

        existing_texts = {str(t).strip().lower() for t in base_df["raw_text"]}
        verified_items = []
        for row in rows:
            text = str(row["raw_text"]).strip()
            if text.lower() not in existing_texts and text:
                verified_items.append(
                    {
                        "raw_text": text,
                        "language": str(row["language"]).strip() or "en",
                        "sentiment": str(row["sentiment"]).strip() or "Neutral",
                        "aspect": str(row["aspect"]).strip() or "Admin",
                        "urgency": str(row["urgency"]).strip() or "Low",
                        "theme": str(row["theme"] or "").strip(),
                    }
                )
                existing_texts.add(text.lower())

        if verified_items:
            verified_df = pd.DataFrame(verified_items)
            return pd.concat([base_df, verified_df], ignore_index=True)

        return base_df
    except Exception:
        return base_df


def evaluate_predictions(
    ground_truth: pd.DataFrame,
    predictions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a sequence of prediction dicts against a ground-truth DataFrame."""
    if len(ground_truth) == 0:
        raise ValueError("ground_truth DataFrame must not be empty.")
    if len(ground_truth) != len(predictions):
        raise ValueError(
            "ground_truth and predictions must have the same number of rows."
        )

    languages = ground_truth["language"].tolist()
    pred_list = list(predictions)
    error_count = sum(1 for item in pred_list if isinstance(item, dict) and "error" in item)

    pred_sentiments = [
        item.get("sentiment") if isinstance(item, dict) else None for item in pred_list
    ]
    pred_aspects = [
        item.get("aspect") if isinstance(item, dict) else None for item in pred_list
    ]

    misclassifications: list[dict[str, Any]] = []
    for i, (_, row) in enumerate(ground_truth.iterrows()):
        p_asp = _clean_label(pred_aspects[i]) if i < len(pred_aspects) else "Unknown"
        p_sent = _clean_label(pred_sentiments[i]) if i < len(pred_sentiments) else "Unknown"
        t_asp = _clean_label(row.get("aspect"))
        t_sent = _clean_label(row.get("sentiment"))
        if p_asp != t_asp or p_sent != t_sent:
            misclassifications.append(
                {
                    "text": str(row.get("raw_text", "")),
                    "language": str(row.get("language", "")),
                    "true_aspect": t_asp,
                    "pred_aspect": p_asp,
                    "true_sentiment": t_sent,
                    "pred_sentiment": p_sent,
                }
            )

    report: dict[str, Any] = {
        "total_samples": int(len(ground_truth)),
        "error_count": int(error_count),
        "misclassifications": misclassifications,
        "sentiment": calculate_metrics(
            ground_truth["sentiment"].tolist(),
            pred_sentiments,
            languages,
        ),
        "aspect": calculate_metrics(
            ground_truth["aspect"].tolist(),
            pred_aspects,
            languages,
        ),
    }

    if "urgency" in ground_truth.columns:
        pred_urgencies = [
            item.get("urgency") if isinstance(item, dict) else None for item in pred_list
        ]
        report["urgency"] = calculate_metrics(
            ground_truth["urgency"].tolist(),
            pred_urgencies,
            languages,
        )

    return report


def evaluate_engine(
    dataset: pd.DataFrame,
    *,
    engine: str = "llm",
    use_cache: bool = True,
    cache_path: str | Path | None = None,
    api_key: str | None = None,
    endpoint: str | None = None,
    limit: int | None = None,
    predict_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a selected engine (LLM or JEV) across a dataset with caching and latency tracking."""
    if dataset.empty:
        raise ValueError("Evaluation dataset must not be empty.")

    eval_df = dataset.head(limit).copy() if limit is not None and limit > 0 else dataset.copy()
    resolved_engine = str(engine).strip().lower()

    cache = load_eval_cache(cache_path) if use_cache else {}
    predictions: list[dict[str, Any]] = []
    cache_hits = 0
    live_calls = 0

    start_time = time.perf_counter()

    for text in eval_df["raw_text"]:
        clean_text = str(text).strip()
        cache_key = f"{resolved_engine}::{clean_text}"

        if use_cache and cache_key in cache:
            predictions.append(cache[cache_key])
            cache_hits += 1
            continue

        if predict_fn is not None:
            pred = predict_fn(clean_text)
        else:
            from src.llm_engine import analyze_feedback_multimode

            pred = analyze_feedback_multimode(
                clean_text,
                mode=resolved_engine,
                api_key=api_key,
                endpoint=endpoint,
            )

        predictions.append(pred)
        live_calls += 1

        if use_cache and isinstance(pred, dict) and "error" not in pred:
            cache[cache_key] = pred

    elapsed_seconds = float(time.perf_counter() - start_time)

    if use_cache and live_calls > 0:
        save_eval_cache(cache, cache_path)

    report = evaluate_predictions(eval_df, predictions)
    report["engine"] = resolved_engine
    report["total_latency_seconds"] = round(elapsed_seconds, 2)
    report["avg_latency_seconds"] = round(elapsed_seconds / max(1, len(eval_df)), 3)
    report["cache_hits"] = cache_hits
    report["live_calls"] = live_calls
    report["predictions"] = predictions
    return report


def compare_engines_evaluation(
    dataset: pd.DataFrame,
    *,
    use_cache: bool = True,
    cache_path: str | Path | None = None,
    api_key: str | None = None,
    endpoint: str | None = None,
    limit: int | None = None,
    predict_llm_fn: Callable[[str], dict[str, Any]] | None = None,
    predict_jev_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run evaluation for both LLM and JEV engines and generate side-by-side comparison metrics."""
    llm_report = evaluate_engine(
        dataset,
        engine="llm",
        use_cache=use_cache,
        cache_path=cache_path,
        limit=limit,
        predict_fn=predict_llm_fn,
    )
    jev_report = evaluate_engine(
        dataset,
        engine="jev",
        use_cache=use_cache,
        cache_path=cache_path,
        api_key=api_key,
        endpoint=endpoint,
        limit=limit,
        predict_fn=predict_jev_fn,
    )

    comparison = {
        "sentiment_f1": {
            "llm": llm_report["sentiment"]["global_f1"],
            "jev": jev_report["sentiment"]["global_f1"],
            "delta": round(jev_report["sentiment"]["global_f1"] - llm_report["sentiment"]["global_f1"], 3),
        },
        "aspect_f1": {
            "llm": llm_report["aspect"]["global_f1"],
            "jev": jev_report["aspect"]["global_f1"],
            "delta": round(jev_report["aspect"]["global_f1"] - llm_report["aspect"]["global_f1"], 3),
        },
        "sentiment_accuracy": {
            "llm": llm_report["sentiment"]["global_accuracy"],
            "jev": jev_report["sentiment"]["global_accuracy"],
            "delta": round(jev_report["sentiment"]["global_accuracy"] - llm_report["sentiment"]["global_accuracy"], 3),
        },
        "aspect_accuracy": {
            "llm": llm_report["aspect"]["global_accuracy"],
            "jev": jev_report["aspect"]["global_accuracy"],
            "delta": round(jev_report["aspect"]["global_accuracy"] - llm_report["aspect"]["global_accuracy"], 3),
        },
        "latency": {
            "llm_total": llm_report["total_latency_seconds"],
            "jev_total": jev_report["total_latency_seconds"],
            "llm_avg": llm_report["avg_latency_seconds"],
            "jev_avg": jev_report["avg_latency_seconds"],
        },
        "total_samples": llm_report["total_samples"],
    }

    if "urgency" in llm_report and "urgency" in jev_report:
        comparison["urgency_f1"] = {
            "llm": llm_report["urgency"]["global_f1"],
            "jev": jev_report["urgency"]["global_f1"],
            "delta": round(jev_report["urgency"]["global_f1"] - llm_report["urgency"]["global_f1"], 3),
        }

    return {
        "llm": llm_report,
        "jev": jev_report,
        "comparison": comparison,
    }


def evaluate_csv(
    csv_path: str | Path = DEFAULT_TEST_DATASET_PATH,
    *,
    predict_fn: Callable[[str], dict[str, Any]] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run an analyzer function over a labelled CSV and return F1 and bias metrics."""
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError("limit must be a positive integer when provided.")

    df = load_labelled_dataset(csv_path)
    if limit is not None:
        df = df.head(limit).copy()

    if predict_fn is None:
        from src.llm_engine import analyze_feedback

        predict_fn = analyze_feedback

    predictions = [predict_fn(str(text)) for text in df["raw_text"].tolist()]
    return evaluate_predictions(df, predictions)
