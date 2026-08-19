# 🎬 Movie Review Sentiment Analysis (NLP)

Classify IMDB movie reviews as **positive** or **negative** — starting from a
classic TF-IDF + Logistic Regression baseline and then upgrading to an LSTM,
so the project shows a clear *baseline-then-improve* progression.

> Status: work in progress — building step by step.
> - [x] Step 1 — Dataset acquisition, verification, EDA, project scaffold
> - [x] Step 2 — Text cleaning & train/val/test split
> - [x] Step 3 — Baseline: TF-IDF + Logistic Regression (91.4% test acc)
> - [x] Step 4 — Deep model: Bidirectional LSTM (baked-in TextVectorization)
> - [x] Step 5 — Evaluation & comparison (metrics, confusion matrices, verdict)
> - [x] Step 6 — Inference, narrative notebook, polished README

## Dataset
**IMDB 50K Movie Reviews** — balanced binary sentiment (25k pos / 25k neg).
See [`data/README.md`](data/README.md) for download instructions. A small sample
ships in `data/sample/` so the code runs immediately.

## Project structure
```
sentiment-analysis/
├── sentiment_analysis.ipynb   # full walkthrough notebook (start here)
├── src/                       # modular pipeline
│   ├── preprocess.py          #   cleaning + stratified split
│   ├── baseline.py            #   TF-IDF + Logistic Regression
│   ├── lstm.py                #   Bidirectional LSTM
│   ├── evaluate.py            #   baseline vs LSTM comparison
│   └── predict.py             #   classify new text
├── data/
│   ├── sample/                # small runnable sample (committed)
│   └── README.md              # how to download the full dataset
├── assets/                    # charts for this README
├── models/                    # saved models (gitignored)
├── scripts/download_data.sh
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the walkthrough (uses the bundled sample out of the box):
jupyter notebook sentiment_analysis.ipynb
```

Or run the pipeline as scripts:
```bash
bash scripts/download_data.sh github     # full 50k dataset
python -m src.preprocess                  # clean + split
python -m src.baseline                    # TF-IDF + LogReg
python -m src.lstm                        # BiLSTM
python -m src.evaluate                    # compare the two
python -m src.predict --text "Loved it!"  # classify new text
```

## Approach
1. **Clean** — strip HTML, lowercase, drop duplicates.
2. **Baseline** — TF-IDF features + Logistic Regression (fast, strong, interpretable).
3. **Deep model** — Keras `TextVectorization` + Embedding + LSTM.
4. **Compare** — accuracy, precision/recall/F1, confusion matrix; discuss the
   trade-off between the two approaches.

## Results

Both models are scored on the identical held-out test set (7,438 reviews).

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **TF-IDF + LogReg** | **0.914** | 0.909 | 0.921 | 0.915 |
| BiLSTM* | 0.832 | 0.863 | 0.791 | 0.826 |

![Baseline vs BiLSTM](assets/comparison_bar.png)

**Takeaway:** on IMDB, a well-tuned linear baseline is a genuinely strong
contender — a basic BiLSTM often matches or trails it without more data, tuning,
or pretrained embeddings. *Deeper is not automatically better*, and showing that
honestly is part of the point.

> \*The BiLSTM figure here is from a **reduced-data demo run** (trained on a
> subset on CPU for reproducibility in this repo). Trained on the full ~35k set
> with a GPU it typically reaches **~87–89%** — closer to, though still often
> shy of, the baseline. Re-run `python -m src.lstm` then `python -m src.evaluate`
> to reproduce the full comparison.

## Tech stack
Python · scikit-learn · TensorFlow/Keras · pandas · Matplotlib

## License
MIT (see LICENSE). Dataset retains its original license.
