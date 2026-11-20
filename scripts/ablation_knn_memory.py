"""Ablation Condition 3: Local LLM + k-NN Vector Memory (Without Rules).

Evaluates the exact contribution of the semantic k-NN vector memory layer
combined with the LLM, with self-leakage protection (exclude_text), but
strictly WITHOUT rule-based linguistic overrides (refine_sentiment_by_linguistic_cues).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.db_manager import predict_aspect_sentiment_knn
from src.embedding_engine import get_embedding
from src.evaluation import calculate_metrics, load_labelled_dataset
from src.llm_engine import anchor_aspect_by_keywords, analyze_feedback_multimode

DEFAULT_DATASET = Path("data/development_set.csv") if Path("data/development_set.csv").exists() else Path("data/human_labelled_test.csv")
OUTPUT_PATH = Path("data/ablation_knn.json")


def run_knn_ablation(
    dataset_path: str | Path = DEFAULT_DATASET,
    limit: int | None = None,
    k: int = 5,
    knn_threshold: float = 0.65,
) -> dict[str, Any]:
    """Run evaluation for LLM + k-NN Memory condition (without rules)."""
    df = load_labelled_dataset(dataset_path)
    if limit and limit > 0:
        df = df.head(limit)

    predictions: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    print(f"[*] Running Ablation 3 (LLM + k-NN Memory, No Rules) on {len(df)} samples...")
    for idx, row in df.iterrows():
        text = str(row["raw_text"]).strip()

        # 1. k-NN Retrieval with self-leakage prevention
        knn_pred = None
        try:
            vec = get_embedding(text)
            knn_pred = predict_aspect_sentiment_knn(
                vec,
                k=k,
                exclude_text=text,
            )
        except Exception:
            knn_pred = None

        # 2. Base Multimode LLM prediction
        ai_res = analyze_feedback_multimode(text, mode="hybrid")
        if not isinstance(ai_res, dict) or "error" in ai_res:
            ai_res = {"sentiment": "Neutral", "aspect": "Infrastructure", "aspects": ["Infrastructure"]}

        # 3. Apply k-NN override if confidence >= threshold
        if knn_pred and float(knn_pred.get("confidence", 0.0)) >= knn_threshold:
            ai_res["aspect"] = knn_pred["aspect"]
            ai_res["aspects"] = knn_pred.get("aspects") or [knn_pred["aspect"]]
            ai_res["sentiment"] = knn_pred["sentiment"]
            ai_res["knn_confidence"] = knn_pred["confidence"]

        # 4. Keyword anchoring (without linguistic cue overrides!)
        anchored = anchor_aspect_by_keywords(text, ai_res.get("aspects") or [ai_res.get("aspect")])
        ai_res["aspects"] = anchored
        ai_res["aspect"] = anchored[0]
        # Notice: refine_sentiment_by_linguistic_cues is intentionally NOT called here!

        predictions.append(ai_res)

    elapsed = float(time.perf_counter() - start_time)

    pred_sentiments = [p.get("sentiment", "Neutral") for p in predictions]
    pred_aspects = [p.get("aspects") or [p.get("aspect", "Infrastructure")] for p in predictions]

    sent_metrics = calculate_metrics(df["sentiment"].tolist(), pred_sentiments, df["language"].tolist())
    asp_metrics = calculate_metrics(df["aspect"].tolist(), pred_aspects, df["language"].tolist())

    result = {
        "condition": "3. LLM + k-NN Memory",
        "total_samples": len(df),
        "sentiment_f1": round(float(sent_metrics["global_f1"]), 4),
        "sentiment_accuracy": round(float(sent_metrics["global_accuracy"]), 4),
        "aspect_f1": round(float(asp_metrics["global_f1"]), 4),
        "aspect_accuracy": round(float(asp_metrics["global_accuracy"]), 4),
        "total_latency_sec": round(elapsed, 2),
        "avg_latency_sec": round(elapsed / max(1, len(df)), 3),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"[✓] k-NN Memory Completed: Sentiment F1 = {result['sentiment_f1']:.3f}, Aspect F1 = {result['aspect_f1']:.3f}")
    return result


if __name__ == "__main__":
    res = run_knn_ablation()
    print(json.dumps(res, indent=2))
