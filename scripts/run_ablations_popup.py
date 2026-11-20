"""Central Ablation Orchestrator & Native Popup Viewer.

Runs or aggregates all 4 system conditions:
  1. Qwen LLM Only
  2. JEV Cloud Decision Only
  3. LLM + k-NN Vector Memory (Without Rules)
  4. Full Hybrid Pipeline (LLM + JEV + k-NN + Rules)

Displays a side-by-side comparative ablation table in the terminal and in an
independent native desktop popup window (Tkinter).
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
from src.evaluation import calculate_metrics, load_labelled_dataset
from src.llm_engine import predict_hybrid_pipeline

DEFAULT_DATASET = Path("data/development_set.csv") if Path("data/development_set.csv").exists() else Path("data/human_labelled_test.csv")
MASTER_OUTPUT_PATH = Path("data/ablation_master_results.json")


def evaluate_full_pipeline(
    dataset_path: str | Path = DEFAULT_DATASET,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run evaluation for Condition 4: Full Production Hybrid Pipeline."""
    df = load_labelled_dataset(dataset_path)
    if limit and limit > 0:
        df = df.head(limit)

    predictions: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    print(f"[*] Running Condition 4 (Full Hybrid Pipeline) on {len(df)} samples...")
    for idx, row in df.iterrows():
        text = str(row["raw_text"]).strip()
        res = predict_hybrid_pipeline(text, exclude_text=text)
        predictions.append(res if isinstance(res, dict) else {"sentiment": "Neutral", "aspect": "Infrastructure"})

    elapsed = float(time.perf_counter() - start_time)

    pred_sentiments = [p.get("sentiment", "Neutral") for p in predictions]
    pred_aspects = [p.get("aspects") or [p.get("aspect", "Infrastructure")] for p in predictions]

    sent_metrics = calculate_metrics(df["sentiment"].tolist(), pred_sentiments, df["language"].tolist())
    asp_metrics = calculate_metrics(df["aspect"].tolist(), pred_aspects, df["language"].tolist())

    return {
        "condition": "4. Full Hybrid Pipeline (Ours)",
        "total_samples": len(df),
        "sentiment_f1": round(float(sent_metrics["global_f1"]), 4),
        "sentiment_accuracy": round(float(sent_metrics["global_accuracy"]), 4),
        "aspect_f1": round(float(asp_metrics["global_f1"]), 4),
        "aspect_accuracy": round(float(asp_metrics["global_accuracy"]), 4),
        "total_latency_sec": round(elapsed, 2),
        "avg_latency_sec": round(elapsed / max(1, len(df)), 3),
    }


def collect_or_run_all(limit: int | None = None) -> list[dict[str, Any]]:
    """Collect results from all 4 conditions, running them if missing or requested."""
    results: list[dict[str, Any]] = []

    # 1. Qwen Only
    qwen_path = Path("data/ablation_qwen.json")
    if qwen_path.exists():
        with open(qwen_path, "r", encoding="utf-8") as f:
            results.append(json.load(f))
    else:
        from scripts.ablation_qwen_only import run_qwen_ablation
        results.append(run_qwen_ablation(limit=limit))

    # 2. JEV Only
    jev_path = Path("data/ablation_jev.json")
    if jev_path.exists():
        with open(jev_path, "r", encoding="utf-8") as f:
            results.append(json.load(f))
    else:
        from scripts.ablation_jev_only import run_jev_ablation
        results.append(run_jev_ablation(limit=limit))

    # 3. LLM + k-NN Memory
    knn_path = Path("data/ablation_knn.json")
    if knn_path.exists():
        with open(knn_path, "r", encoding="utf-8") as f:
            results.append(json.load(f))
    else:
        from scripts.ablation_knn_memory import run_knn_ablation
        results.append(run_knn_ablation(limit=limit))

    # 4. Full Pipeline
    results.append(evaluate_full_pipeline(limit=limit))

    MASTER_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MASTER_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


def show_popup_window(results: list[dict[str, Any]]) -> None:
    """Display the ablation comparison table in a Tkinter desktop popup window."""
    try:
        import tkinter as tk
        from tkinter import ttk
    except ImportError:
        print("[!] Tkinter is not installed; skipping popup window.")
        return

    try:
        root = tk.Tk()
        root.title("Architecture Ablation Benchmark — Campus Feedback Analyzer")
        root.geometry("880x380")
        root.configure(bg="#18181b")

        title_label = tk.Label(
            root,
            text="Ablation Analysis: Architecture & Component Contributions",
            font=("Helvetica", 14, "bold"),
            bg="#18181b",
            fg="#f4f4f5",
            pady=12,
        )
        title_label.pack()

        subtitle = tk.Label(
            root,
            text="Evaluated on the standardized multilingual campus benchmark across 14 aspects and 5 languages.",
            font=("Helvetica", 10),
            bg="#18181b",
            fg="#a1a1aa",
            pady=4,
        )
        subtitle.pack()

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background="#27272a",
            foreground="#f4f4f5",
            rowheight=28,
            fieldbackground="#27272a",
            font=("Helvetica", 10),
        )
        style.configure(
            "Treeview.Heading",
            background="#3f3f46",
            foreground="#ffffff",
            font=("Helvetica", 10, "bold"),
        )
        style.map("Treeview", background=[("selected", "#4f46e5")])

        cols = ("Condition", "Sentiment F1", "Aspect F1", "Sentiment Acc", "Aspect Acc", "Avg Latency (s)")
        tree = ttk.Treeview(root, columns=cols, show="headings", height=len(results))

        widths = (260, 110, 110, 110, 110, 120)
        for col, width in zip(cols, widths):
            tree.heading(col, text=col)
            tree.column(col, width=width, anchor="center" if col != "Condition" else "w")

        for r in results:
            tree.insert(
                "",
                "end",
                values=(
                    r["condition"],
                    f"{r['sentiment_f1']:.3f}",
                    f"{r['aspect_f1']:.3f}",
                    f"{r['sentiment_accuracy']:.1%}",
                    f"{r['aspect_accuracy']:.1%}",
                    f"{r['avg_latency_sec']}s",
                ),
            )

        tree.pack(fill="x", padx=24, pady=16)

        btn_frame = tk.Frame(root, bg="#18181b")
        btn_frame.pack(pady=8)
        close_btn = tk.Button(
            btn_frame,
            text="Close Window",
            command=root.destroy,
            bg="#3b82f6",
            fg="#ffffff",
            font=("Helvetica", 10, "bold"),
            padx=16,
            pady=6,
            relief="flat",
        )
        close_btn.pack()

        root.mainloop()
    except Exception as exc:
        print(f"[*] Note: Desktop popup skipped ({exc}); results printed above in terminal.")


def main():
    print("=" * 80)
    print("    SYSTEM ARCHITECTURE ABLATION STUDY — CAMPUS FEEDBACK ANALYZER")
    print("=" * 80)

    # Run on a quick sample (e.g. 15 or 30 samples for fast synchronous demo)
    results = collect_or_run_all(limit=25)

    print("\n" + "-" * 88)
    print(f"{'Condition':<35} | {'Sent F1':<8} | {'Asp F1':<8} | {'Sent Acc':<8} | {'Asp Acc':<8} | {'Latency':<8}")
    print("-" * 88)
    for r in results:
        print(
            f"{r['condition']:<35} | "
            f"{r['sentiment_f1']:<8.3f} | "
            f"{r['aspect_f1']:<8.3f} | "
            f"{r['sentiment_accuracy']:<8.1%} | "
            f"{r['aspect_accuracy']:<8.1%} | "
            f"{r['avg_latency_sec']:<6}s"
        )
    print("-" * 88)

    print("\n[*] Opening native desktop popup window...")
    show_popup_window(results)


if __name__ == "__main__":
    main()
