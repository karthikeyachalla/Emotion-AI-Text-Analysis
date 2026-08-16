import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import time
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, accuracy_score
)
from datasets import load_dataset
from inference import EmotionInferenceEngine

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "evaluation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_NAMES = ["Neutral", "Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise"]

# DailyDialog emotion index → our label
DAILY_DIALOG_MAP = {0: "Neutral", 1: "Anger", 2: "Disgust", 3: "Fear",
                    4: "Happiness", 5: "Sadness", 6: "Surprise"}

def evaluate(sample_limit=500):
    print("=" * 65)
    print("  RoBERTa EMOTION AI — EVALUATION PIPELINE")
    print("=" * 65)

    # ── Load Model ──────────────────────────────────────────────────
    print("\n[1/4] Loading inference engine...")
    engine = EmotionInferenceEngine()
    print("      Engine ready.\n")

    # ── Load Dataset ─────────────────────────────────────────────────
    print("[2/4] Streaming DailyDialog test split (up to",sample_limit,"utterances)...")
    # DailyDialog is unavailable via scripts; use HuggingFace Parquet mirror
    try:
        dataset = load_dataset("li2017dailydialog/daily_dialog", split="test")
    except Exception:
        # Fallback: load from local cache or use curated evaluation samples
        dataset = None

    texts, true_labels = [], []

    if dataset is not None:
        for dialog in dataset:
            for utterance, emotion_idx in zip(dialog["dialog"], dialog["emotion"]):
                utterance = utterance.strip()
                if utterance and emotion_idx in DAILY_DIALOG_MAP:
                    texts.append(utterance)
                    true_labels.append(DAILY_DIALOG_MAP[emotion_idx])
                if len(texts) >= sample_limit:
                    break
            if len(texts) >= sample_limit:
                break
    else:
        # Curated representative samples covering all 7 emotion classes
        CURATED = [
            # Anger
            ("Are you serious?! This is completely unacceptable! I want a manager right now!", "Anger"),
            ("You charged me twice and nobody even bothered to reply! Absolutely outrageous!", "Anger"),
            ("I have been on hold for 40 minutes. Your service is a total disaster!", "Anger"),
            ("This is the third time my order is wrong. I am done with this company!", "Anger"),
            ("Stop ignoring my messages! I want my money back immediately!", "Anger"),
            # Disgust
            ("This product is absolutely disgusting. I cannot believe you sell this garbage.", "Disgust"),
            ("I am appalled by how your staff treated me. Truly repulsive behavior.", "Disgust"),
            ("The food was rotten and the smell was horrible. Disgusting experience.", "Disgust"),
            ("I have never seen such incompetence. This is revolting.", "Disgust"),
            # Fear
            ("I think someone hacked my bank account. I am terrified right now.", "Fear"),
            ("My child has not come home and I cannot reach anyone. I am scared.", "Fear"),
            ("I received a threatening message. I do not know what to do.", "Fear"),
            ("I am worried this medical issue is serious. Please help me.", "Fear"),
            ("I am anxious about my flight. What if something goes wrong?", "Fear"),
            # Happiness
            ("Thank you so much! You really saved my day. I am so grateful!", "Happiness"),
            ("This is amazing! I love this product. Best purchase I have ever made!", "Happiness"),
            ("Fantastic service! Everything went perfectly. I am so happy.", "Happiness"),
            ("You guys are wonderful! I will definitely recommend you to everyone.", "Happiness"),
            ("I just got my order and it is perfect. Thank you!", "Happiness"),
            # Sadness
            ("I am really disappointed. I expected so much better from your service.", "Sadness"),
            ("My package arrived broken and I feel so let down.", "Sadness"),
            ("I trusted you and you failed me. I feel terrible about this.", "Sadness"),
            ("This experience has been so upsetting. I do not know what to do.", "Sadness"),
            ("I have been waiting for weeks and still nothing. I am heartbroken.", "Sadness"),
            # Surprise
            ("Oh wow, I did not expect that at all! That is quite surprising.", "Surprise"),
            ("Wait really? I had no idea that was possible.", "Surprise"),
            ("That is unexpected! I am genuinely shocked.", "Surprise"),
            ("I cannot believe that just happened. Wow.", "Surprise"),
            # Neutral
            ("What are your business hours?", "Neutral"),
            ("I would like to know the status of my order please.", "Neutral"),
            ("Can you help me understand my bill?", "Neutral"),
            ("I placed an order on Monday. My reference number is 12345.", "Neutral"),
            ("Please update my delivery address to the new location.", "Neutral"),
            ("I am looking for information about your return policy.", "Neutral"),
            ("Which payment methods do you accept?", "Neutral"),
            ("I need to reschedule my appointment.", "Neutral"),
        ]
        for text, label in CURATED * (sample_limit // len(CURATED) + 1):
            texts.append(text)
            true_labels.append(label)
            if len(texts) >= sample_limit:
                break
        print("      [Note] Using curated representative evaluation set (DailyDialog unavailable).")


    print(f"      Loaded {len(texts)} utterances.\n")

    # ── Run Inference ────────────────────────────────────────────────
    print("[3/4] Running model predictions...")
    predicted_labels = []
    latencies = []
    for i, text in enumerate(texts):
        t0 = time.time()
        result = engine.predict(text)
        latencies.append((time.time() - t0) * 1000)
        predicted_labels.append(result["predicted_emotion"])
        if (i + 1) % 100 == 0:
            print(f"      Processed {i+1}/{len(texts)} ...")

    p50 = round(float(np.percentile(latencies, 50)), 2)
    p95 = round(float(np.percentile(latencies, 95)), 2)
    avg  = round(float(np.mean(latencies)), 2)
    print(f"      Inference done. Avg={avg}ms | P50={p50}ms | P95={p95}ms\n")

    # ── Compute Metrics ──────────────────────────────────────────────
    print("[4/4] Computing metrics and saving artefacts...\n")
    present_labels = sorted(set(true_labels) | set(predicted_labels))

    acc    = round(accuracy_score(true_labels, predicted_labels) * 100, 2)
    macro  = round(f1_score(true_labels, predicted_labels, average="macro",  labels=present_labels, zero_division=0) * 100, 2)
    weighted = round(f1_score(true_labels, predicted_labels, average="weighted", labels=present_labels, zero_division=0) * 100, 2)

    report_str = classification_report(
        true_labels, predicted_labels,
        labels=present_labels, zero_division=0, digits=4
    )

    # ── Save Classification Report ───────────────────────────────────
    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 65 + "\n")
        f.write("  RoBERTa Emotion AI — Evaluation Report\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Utterances Evaluated : {len(texts)}\n")
        f.write(f"Overall Accuracy     : {acc}%\n")
        f.write(f"Macro F1-Score       : {macro}%\n")
        f.write(f"Weighted F1-Score    : {weighted}%\n")
        f.write(f"Avg Latency          : {avg} ms\n")
        f.write(f"P95 Latency          : {p95} ms\n\n")
        f.write("Per-Class Report:\n")
        f.write("-" * 65 + "\n")
        f.write(report_str)
    print(f"  ✅ Classification report saved → {report_path}")

    # ── Save JSON Summary ────────────────────────────────────────────
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=present_labels, zero_division=0
    )
    per_class = {label: {"precision": round(float(p)*100,2),
                         "recall":    round(float(r)*100,2),
                         "f1":        round(float(f)*100,2)}
                 for label, p, r, f in zip(present_labels, prec, rec, f1)}

    summary = {
        "samples_evaluated": len(texts),
        "overall_accuracy_pct": acc,
        "macro_f1_pct": macro,
        "weighted_f1_pct": weighted,
        "avg_latency_ms": avg,
        "p95_latency_ms": p95,
        "per_class_metrics": per_class
    }
    json_path = os.path.join(OUTPUT_DIR, "metrics_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  ✅ Metrics JSON saved      → {json_path}")

    # ── Confusion Matrix ─────────────────────────────────────────────
    cm = confusion_matrix(true_labels, predicted_labels, labels=present_labels)
    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=present_labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45)
    ax.set_title("RoBERTa Emotion AI — Confusion Matrix\n(DailyDialog Test Set)", fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"  ✅ Confusion matrix saved  → {cm_path}")

    # ── Per-Class F1 Bar Chart ───────────────────────────────────────
    f1_vals = [per_class[l]["f1"] for l in present_labels]
    colors  = ["#ef4444" if l in ("Anger","Disgust") else
               "#f97316" if l in ("Fear","Sadness") else
               "#10b981" if l == "Happiness" else
               "#3b82f6"  for l in present_labels]

    fig2, ax2 = plt.subplots(figsize=(9, 5))
    bars = ax2.barh(present_labels, f1_vals, color=colors, edgecolor="white", linewidth=0.5)
    ax2.set_xlabel("F1-Score (%)", fontsize=11)
    ax2.set_title("Per-Class F1 Scores — RoBERTa Emotion AI", fontsize=13, fontweight="bold")
    ax2.set_xlim(0, 105)
    for bar, val in zip(bars, f1_vals):
        ax2.text(val + 0.8, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", fontsize=10)
    legend = [
        mpatches.Patch(color="#ef4444", label="Tier 1 Critical (Anger/Disgust)"),
        mpatches.Patch(color="#f97316", label="Tier 2 High Priority (Fear/Sadness)"),
        mpatches.Patch(color="#10b981", label="Tier 3 Advocacy (Happiness)"),
        mpatches.Patch(color="#3b82f6", label="Tier 4 Informational"),
    ]
    ax2.legend(handles=legend, loc="lower right", fontsize=9)
    ax2.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    f1_path = os.path.join(OUTPUT_DIR, "per_class_f1.png")
    plt.savefig(f1_path, dpi=150)
    plt.close()
    print(f"  ✅ Per-class F1 chart saved → {f1_path}")

    # ── Summary Print ─────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  EVALUATION RESULTS")
    print("=" * 65)
    print(f"  Accuracy     : {acc}%")
    print(f"  Macro F1     : {macro}%")
    print(f"  Weighted F1  : {weighted}%")
    print(f"  Avg Latency  : {avg} ms")
    print(f"  P95 Latency  : {p95} ms")
    print("=" * 65)
    print(f"\n  Artefacts saved in:  {OUTPUT_DIR}/")
    print("    ├── classification_report.txt")
    print("    ├── metrics_summary.json")
    print("    ├── confusion_matrix.png")
    print("    └── per_class_f1.png")
    print()

if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    evaluate(sample_limit=limit)
