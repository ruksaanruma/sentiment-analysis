# Data

The full dataset is **not** committed (it's 64 MB and lives in `.gitignore`).
A small sample is provided in `data/sample/` so the code runs out of the box.

## Source
**IMDB 50K Movie Reviews** — 50,000 reviews labeled `positive` / `negative`,
split evenly (25k each). Two columns: `review`, `sentiment`.

- Kaggle: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- Original: https://ai.stanford.edu/~amaas/data/sentiment/

## Get the full dataset
```bash
bash scripts/download_data.sh github   # from a GitHub mirror (no account)
bash scripts/download_data.sh kaggle   # official (needs ~/.kaggle/kaggle.json)
```

## Notes
- ~418 exact-duplicate rows — dropped during cleaning.
- ~58% of reviews contain `<br />` HTML tags — stripped during preprocessing.
- Median length ≈ 173 words; 95th percentile ≈ 591 words (informs the LSTM's
  sequence-length cap).
