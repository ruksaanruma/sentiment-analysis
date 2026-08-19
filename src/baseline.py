"""
Baseline: TF-IDF + Logistic Regression for IMDB sentiment.

Why this baseline:
  - Fast to train, strong on text classification, and interpretable — we can
    read off the words that push a review positive or negative.
  - Sets the bar the LSTM has to beat.

Method:
  - TF-IDF with unigrams + bigrams (captures negations like "not good").
  - Pick the regularization strength C on the validation set, then report the
    final numbers on the held-out test set.

Run:
    python -m src.baseline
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import Pipeline

from src.preprocess import load_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LABELS = ["negative", "positive"]


def build_pipeline(C: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), min_df=5, max_features=50_000,
            sublinear_tf=True, strip_accents="unicode")),
        ("clf", LogisticRegression(C=C, max_iter=1000, solver="liblinear")),
    ])


def top_features(pipe: Pipeline, n: int = 15):
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_[0]
    order = coefs.argsort()
    neg = [(names[i], coefs[i]) for i in order[:n]]
    pos = [(names[i], coefs[i]) for i in order[-n:][::-1]]
    return pos, neg


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    splits = load_splits()
    Xtr, ytr = splits["train"]["review"], splits["train"]["label"]
    Xval, yval = splits["val"]["review"], splits["val"]["label"]
    Xte, yte = splits["test"]["review"], splits["test"]["label"]

    # --- Pick C on the validation set ---
    print("Tuning C on validation set:")
    best_C, best_val = None, -1.0
    for C in [0.1, 0.5, 1.0, 2.0, 4.0]:
        pipe = build_pipeline(C).fit(Xtr, ytr)
        acc = accuracy_score(yval, pipe.predict(Xval))
        print(f"  C={C:<4} val_acc={acc:.4f}")
        if acc > best_val:
            best_val, best_C = acc, C
    print(f"Best C = {best_C} (val_acc={best_val:.4f})")

    # --- Refit on train+val, evaluate on test ---
    import pandas as pd
    Xtrv = pd.concat([Xtr, Xval]); ytrv = pd.concat([ytr, yval])
    pipe = build_pipeline(best_C).fit(Xtrv, ytrv)

    y_pred = pipe.predict(Xte)
    acc = accuracy_score(yte, y_pred)
    f1 = f1_score(yte, y_pred)
    report = classification_report(yte, y_pred, target_names=LABELS, digits=3)
    print(f"\n=== TEST RESULTS (TF-IDF + LogReg) ===")
    print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}\n")
    print(report)

    # --- Confusion matrix ---
    cm = confusion_matrix(yte, y_pred)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS, cbar=False)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title(f"Baseline — TF-IDF + LogReg (acc={acc:.1%})")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "baseline_confusion.png", dpi=90, bbox_inches="tight")
    plt.close()

    # --- Interpretability: most sentiment-laden features ---
    pos, neg = top_features(pipe)
    print("Top POSITIVE features:", ", ".join(w for w, _ in pos))
    print("Top NEGATIVE features:", ", ".join(w for w, _ in neg))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5))
    a1.barh([w for w, _ in pos][::-1], [c for _, c in pos][::-1], color="#2ca02c")
    a1.set_title("Most positive words/bigrams")
    a2.barh([w for w, _ in neg][::-1], [c for _, c in neg][::-1], color="#d62728")
    a2.set_title("Most negative words/bigrams")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "baseline_features.png", dpi=90, bbox_inches="tight")
    plt.close()

    # --- Save model + metrics ---
    joblib.dump(pipe, MODELS_DIR / "baseline_tfidf_logreg.joblib")
    (OUTPUTS_DIR / "baseline_report.txt").write_text(
        f"TF-IDF + Logistic Regression (C={best_C})\n"
        f"Test accuracy: {acc:.4f}\nTest F1: {f1:.4f}\n\n{report}\n")
    metrics = {"model": "tfidf_logreg", "C": best_C,
               "test_accuracy": round(float(acc), 4), "test_f1": round(float(f1), 4)}
    (OUTPUTS_DIR / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model -> {MODELS_DIR / 'baseline_tfidf_logreg.joblib'}")


if __name__ == "__main__":
    main()
