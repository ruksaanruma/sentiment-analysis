"""
Classify the sentiment of new review text with a trained model.

Defaults to the TF-IDF + Logistic Regression baseline — it's fast, needs no
GPU/TensorFlow, and is the strongest model in this project, which makes it the
natural choice for a lightweight inference service.

Examples:
    python -m src.predict --text "An absolute masterpiece, loved every minute."
    python -m src.predict --text "Boring and way too long." --text "Brilliant!"
    echo "worst film of the year" | python -m src.predict
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

from src.preprocess import clean_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
LABELS = {0: "negative", 1: "positive"}


def load_model():
    path = MODELS_DIR / "baseline_tfidf_logreg.joblib"
    if not path.exists():
        sys.exit("Model not found. Train it first: python -m src.baseline")
    return joblib.load(path)


def predict(texts: list[str], model) -> list[dict]:
    cleaned = [clean_text(t) for t in texts]
    preds = model.predict(cleaned)
    proba = model.predict_proba(cleaned)  # LogReg supports probabilities
    out = []
    for text, p, pr in zip(texts, preds, proba):
        out.append({
            "text": text,
            "sentiment": LABELS[int(p)],
            "confidence": float(pr[int(p)]),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--text", action="append", default=[],
                    help="Review text to classify (repeatable).")
    args = ap.parse_args()

    texts = args.text
    if not texts and not sys.stdin.isatty():   # allow piped input
        piped = sys.stdin.read().strip()
        if piped:
            texts = [piped]
    if not texts:
        ap.error("Provide --text \"...\" or pipe text via stdin.")

    model = load_model()
    for r in predict(texts, model):
        print(f"[{r['sentiment']:>8}] ({r['confidence']:.1%})  {r['text'][:70]}")


if __name__ == "__main__":
    main()
