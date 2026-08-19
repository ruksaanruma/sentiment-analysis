"""
Evaluate and COMPARE the baseline (TF-IDF + LogReg) and the BiLSTM on the same
held-out test set.

Produces:
  - a metrics comparison table (accuracy / precision / recall / F1)
  - a grouped bar chart
  - side-by-side confusion matrices
  - a short printed verdict on the trade-off

Both models are scored on data/processed/test.csv — the identical held-out set.

Run:
    python -m src.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from src.preprocess import load_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LABELS = ["negative", "positive"]


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def main():
    OUTPUTS_DIR.mkdir(exist_ok=True)
    test = load_splits()["test"]
    Xte, yte = test["review"].values, test["label"].values

    results, matrices = {}, {}

    # --- Baseline ---
    base_path = MODELS_DIR / "baseline_tfidf_logreg.joblib"
    if base_path.exists():
        pipe = joblib.load(base_path)
        yb = pipe.predict(Xte)
        results["TF-IDF + LogReg"] = metrics(yte, yb)
        matrices["TF-IDF + LogReg"] = confusion_matrix(yte, yb)
    else:
        print("! baseline model not found — run: python -m src.baseline")

    # --- BiLSTM ---
    lstm_path = MODELS_DIR / "lstm_model.keras"
    if lstm_path.exists():
        model = tf.keras.models.load_model(lstm_path)
        test_ds = tf.data.Dataset.from_tensor_slices(
            tf.constant(Xte, dtype=tf.string)).batch(64).prefetch(tf.data.AUTOTUNE)
        probs = model.predict(test_ds, verbose=0).ravel()
        yl = (probs >= 0.5).astype(int)
        results["BiLSTM"] = metrics(yte, yl)
        matrices["BiLSTM"] = confusion_matrix(yte, yl)
    else:
        print("! LSTM model not found — run: python -m src.lstm")

    if not results:
        print("No models to evaluate."); return

    # --- Comparison table ---
    print(f"\n{'Model':<20}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    print("-" * 58)
    for name, m in results.items():
        print(f"{name:<20}{m['accuracy']:>10.4f}{m['precision']:>11.4f}"
              f"{m['recall']:>9.4f}{m['f1']:>8.4f}")
    (OUTPUTS_DIR / "comparison_metrics.json").write_text(
        json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()}
                    for k, v in results.items()}, indent=2))

    # --- Grouped bar chart ---
    metric_names = ["accuracy", "precision", "recall", "f1"]
    model_names = list(results.keys())
    x = np.arange(len(metric_names))
    width = 0.8 / len(model_names)
    plt.figure(figsize=(9, 5))
    for i, name in enumerate(model_names):
        vals = [results[name][m] for m in metric_names]
        bars = plt.bar(x + i * width, vals, width, label=name)
        for b, v in zip(bars, vals):
            plt.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=8)
    plt.xticks(x + width * (len(model_names) - 1) / 2, metric_names)
    plt.ylim(0.7, 1.0); plt.ylabel("score"); plt.title("Baseline vs BiLSTM (test set)")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "comparison_bar.png", dpi=90, bbox_inches="tight")
    plt.close()

    # --- Side-by-side confusion matrices ---
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, matrices.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=LABELS, yticklabels=LABELS, ax=ax)
        ax.set_title(f"{name}\nacc={results[name]['accuracy']:.1%}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "comparison_confusion.png", dpi=90, bbox_inches="tight")
    plt.close()

    # --- Verdict ---
    if len(results) == 2:
        b = results["TF-IDF + LogReg"]["accuracy"]
        l = results["BiLSTM"]["accuracy"]
        winner = "TF-IDF + LogReg" if b >= l else "BiLSTM"
        gap = abs(b - l) * 100
        print(f"\nVerdict: {winner} leads by {gap:.1f} pts on accuracy.")
        print("On IMDB, a well-tuned linear baseline is a strong contender; a basic")
        print("BiLSTM often matches or trails it unless given more data/tuning or")
        print("pretrained embeddings. Deeper != automatically better.")
    print(f"\nSaved comparison charts to {OUTPUTS_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
