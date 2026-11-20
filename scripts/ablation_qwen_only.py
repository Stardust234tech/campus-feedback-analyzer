"""Ablation Condition 1: Pure Local Qwen LLM.

Evaluates feedback sentiment and aspect classification using strictly the
local LLM (Qwen) without JEV routing, without k-NN memory, and without
rule-based sentiment overrides.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.evaluation import calculate_metrics, load_labelled_dataset
from src.llm_engine import analyze_feedback_multimode

DEFAULT_DATASET = Path("data/development_set.csv") if Path("data/development_set.csv").exists() else Path("data/human_labelled_test.csv")
OUTPUT_PATH = Path("data/ablation_qwen.json")


def run_qwen_ablation(
    dataset_path: str | Path = DEFAULT_DATASET,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run evaluation for Qwen standalone condition."""
    df = load_labelled_dataset(dataset_path)
    if limit and limit > 0:
        df = df.head(limit)

    predictions: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    print(f"[*] Running Ablation 1 (Qwen LLM Only) on {len(df)} samples...")
    for idx, row in df.iterrows():
        text = str(row["raw_text"]).strip()
        # Call Qwen strictly in LLM mode (no JEV, no k-NN, no rule overrides)
        res = analyze_feedback_multimode(text, mode="llm")
        predictions.append(res if isinstance(res, dict) else {"sentiment": "Neutral", "aspect": "Infrastructure"})

    elapsed = float(time.perf_counter() - start_time)

    pred_sentiments = [p.get("sentiment", "Neutral") for p in predictions]
    pred_aspects = [p.get("aspects") or [p.get("aspect", "Infrastructure")] for p in predictions]

    sent_metrics = calculate_metrics(df["sentiment"].tolist(), pred_sentiments, df["language"].tolist())
    asp_metrics = calculate_metrics(df["aspect"].tolist(), pred_aspects, df["language"].tolist())

    result = {
        "condition": "1. Qwen LLM Only",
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

    print(f"[✓] Qwen Only Completed: Sentiment F1 = {result['sentiment_f1']:.3f}, Aspect F1 = {result['aspect_f1']:.3f}")
    return result


if __name__ == "__main__":
    res = run_qwen_ablation()
    print(json.dumps(res, indent=2))
