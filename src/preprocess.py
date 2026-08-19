"""
Text cleaning and train/val/test split for the IMDB sentiment project.

Cleaning is intentionally light:
  - strip HTML tags (the raw reviews are ~58% full of <br /> tags)
  - remove URLs
  - lowercase and collapse whitespace

We do NOT remove stopwords or punctuation here — negations ("not", "n't")
carry sentiment signal, and the vectorizers downstream (TF-IDF / Keras
TextVectorization) handle tokenization and stopwords appropriately.

The split is stratified and saved as CSV manifests so the baseline and the LSTM
are trained and evaluated on identical data — the basis for a fair comparison.

Run:
    python -m src.preprocess
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "IMDB-Dataset.csv"
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample" / "IMDB-sample.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

_HTML = re.compile(r"<[^>]+>")
_URL = re.compile(r"http\S+|www\.\S+")
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = _HTML.sub(" ", text)     # drop HTML tags
    text = _URL.sub(" ", text)      # drop URLs
    text = text.lower()
    text = _WS.sub(" ", text)       # collapse whitespace
    return text.strip()


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """Load reviews, drop dupes/nulls, clean text, encode labels (neg=0, pos=1)."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["review", "sentiment"]).drop_duplicates()
    df["review"] = df["review"].astype(str).map(clean_text)
    df = df[df["review"].str.len() > 0]
    df["label"] = (df["sentiment"].str.lower() == "positive").astype(int)
    return df[["review", "label"]].reset_index(drop=True)


def make_splits(df: pd.DataFrame, save: bool = True) -> dict[str, pd.DataFrame]:
    """Stratified train/val/test split, optionally saved as CSV manifests."""
    train_val, test = train_test_split(
        df, test_size=TEST_FRACTION, stratify=df["label"], random_state=SEED)
    val_relative = VAL_FRACTION / (1 - TEST_FRACTION)
    train, val = train_test_split(
        train_val, test_size=val_relative, stratify=train_val["label"], random_state=SEED)

    splits = {"train": train.reset_index(drop=True),
              "val": val.reset_index(drop=True),
              "test": test.reset_index(drop=True)}
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        for name, part in splits.items():
            part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
    return splits


def load_splits() -> dict[str, pd.DataFrame]:
    """Load previously-saved split manifests."""
    return {name: pd.read_csv(PROCESSED_DIR / f"{name}.csv")
            for name in ("train", "val", "test")}


if __name__ == "__main__":
    src = RAW_CSV if RAW_CSV.exists() else SAMPLE_CSV
    print(f"Loading: {src.relative_to(PROJECT_ROOT)}")

    raw = pd.read_csv(src)
    df = load_and_clean(src)
    print(f"Rows: {len(raw):,} -> {len(df):,} after dedup/clean")

    # Before/after cleaning demo
    example = pd.read_csv(src)["review"].iloc[0]
    print("\n--- BEFORE ---\n", example[:250])
    print("\n--- AFTER  ---\n", clean_text(example)[:250])

    splits = make_splits(df)
    print("\nSplit sizes:", {k: len(v) for k, v in splits.items()})
    for name, part in splits.items():
        bal = part["label"].value_counts(normalize=True).round(3).to_dict()
        print(f"  {name}: balance {bal}")
    print(f"\nSaved manifests to {PROCESSED_DIR.relative_to(PROJECT_ROOT)}/")
