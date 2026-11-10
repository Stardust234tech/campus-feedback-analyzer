"""Module 4: Evaluation & Bias Metrics.

Goal:
    Track system quality, compute macro F1 scores, and measure per-language
    performance disparities across English, Hindi, and Tamil feedback.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

DEFAULT_TEST_DATASET_PATH = Path("data/human_labelled_test.csv")
REQUIRED_DATASET_COLUMNS = ("raw_text", "language", "sentiment", "aspect")


def _clean_label(value: Any) -> str:
    """Normalize a predicted or ground-truth label value to a non-empty string."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Unknown"
    cleaned = str(value).strip()
    return cleaned if cleaned else "Unknown"


def calculate_metrics(
    true_labels: Sequence[Any],
    predicted_labels: Sequence[Any],
    languages: Sequence[Any],
) -> dict[str, Any]:
    """Calculate global macro F1, accuracy, and cross-language fairness metrics.

    Args:
        true_labels: Ground-truth labels (e.g., sentiments or aspects).
        predicted_labels: Model-predicted labels aligned with `true_labels`.
        languages: Language codes (e.g., 'en', 'hi', 'ta') aligned with `true_labels`.

    Returns:
        Dictionary containing:
            - global_f1: Overall macro F1 score across all samples
            - global_accuracy: Overall accuracy across all samples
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


def evaluate_predictions(
    ground_truth: pd.DataFrame,
    predictions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a sequence of Module 1 prediction dicts against a ground-truth DataFrame."""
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

    report: dict[str, Any] = {
        "total_samples": int(len(ground_truth)),
        "error_count": int(error_count),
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
