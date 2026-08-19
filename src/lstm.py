"""
Deep model: Embedding + Bidirectional LSTM for IMDB sentiment.

The Keras TextVectorization layer is baked into the model, so the saved model
takes raw review strings directly — no separate tokenizer to ship for inference.

Sequence length is capped at 300 tokens (median review ~173 words, 95th pct
~591) to balance coverage against compute.

Run (full):
    python -m src.lstm --epochs 8
Run (fast smoke test on a subset):
    python -m src.lstm --max-train 4000 --epochs 2 --seq-len 200
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from src.preprocess import load_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SEED = 42


def build_model(vectorizer, vocab_size, embed_dim=128, lstm_units=64):
    return tf.keras.Sequential([
        tf.keras.Input(shape=(), dtype=tf.string),
        vectorizer,
        tf.keras.layers.Embedding(vocab_size, embed_dim, mask_zero=True),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="lstm_sentiment")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab", type=int, default=20_000)
    ap.add_argument("--seq-len", type=int, default=300)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-train", type=int, default=None,
                    help="Cap training rows (for quick smoke tests).")
    args = ap.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    tf.random.set_seed(SEED)

    splits = load_splits()
    train, val, test = splits["train"], splits["val"], splits["test"]
    if args.max_train:
        train = train.sample(min(len(train), args.max_train), random_state=SEED)
        val = val.sample(min(len(val), args.max_train // 4), random_state=SEED)

    Xtr, ytr = train["review"].values, train["label"].values
    Xval, yval = val["review"].values, val["label"].values
    Xte, yte = test["review"].values, test["label"].values
    print(f"train={len(Xtr)} val={len(Xval)} test={len(Xte)} | "
          f"vocab={args.vocab} seq_len={args.seq_len}")

    # --- tf.data string datasets ---
    AUTOTUNE = tf.data.AUTOTUNE
    def to_ds(X, y, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((tf.constant(X, dtype=tf.string), y))
        if shuffle:
            ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
        return ds.batch(args.batch_size).prefetch(AUTOTUNE)

    train_ds = to_ds(Xtr, ytr, shuffle=True)
    val_ds = to_ds(Xval, yval)
    test_ds = to_ds(Xte, yte)

    # --- TextVectorization adapted on training text ---
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=args.vocab, output_sequence_length=args.seq_len)
    vectorizer.adapt(tf.constant(Xtr, dtype=tf.string))

    model = build_model(vectorizer, args.vocab, args.embed_dim)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
    ]
    hist = model.fit(train_ds, validation_data=val_ds,
                     epochs=args.epochs, callbacks=callbacks, verbose=2)

    # --- Evaluate on test ---
    probs = model.predict(test_ds, verbose=0).ravel()
    y_pred = (probs >= 0.5).astype(int)
    acc = accuracy_score(yte, y_pred)
    f1 = f1_score(yte, y_pred)
    print(f"\n=== TEST RESULTS (LSTM) ===\nAccuracy: {acc:.4f} | F1: {f1:.4f}")

    # --- Training curves ---
    h = hist.history
    ep = range(1, len(h["loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(ep, h["accuracy"], label="train"); a1.plot(ep, h["val_accuracy"], label="val")
    a1.set_title("Accuracy"); a1.set_xlabel("epoch"); a1.legend()
    a2.plot(ep, h["loss"], label="train"); a2.plot(ep, h["val_loss"], label="val")
    a2.set_title("Loss"); a2.set_xlabel("epoch"); a2.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "lstm_curves.png", dpi=90, bbox_inches="tight")
    plt.close()

    # --- Save ---
    model.save(MODELS_DIR / "lstm_model.keras")
    metrics = {"model": "bilstm", "test_accuracy": round(float(acc), 4),
               "test_f1": round(float(f1), 4), "epochs_run": len(h["loss"])}
    (OUTPUTS_DIR / "lstm_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model -> {MODELS_DIR / 'lstm_model.keras'}")


if __name__ == "__main__":
    main()
