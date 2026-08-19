#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Download the IMDB 50K Movie Reviews dataset into data/raw/IMDB-Dataset.csv
#
#   bash scripts/download_data.sh github   # from a GitHub mirror (no account)
#   bash scripts/download_data.sh kaggle   # official source (needs kaggle.json)
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
METHOD="${1:-github}"

case "$METHOD" in
  github)
    echo ">> Fetching IMDB-Dataset.csv from GitHub mirror..."
    rm -rf .imdb_tmp
    git clone --depth 1 --filter=blob:none --no-checkout \
      https://github.com/SK7here/Movie-Review-Sentiment-Analysis.git .imdb_tmp
    ( cd .imdb_tmp
      git sparse-checkout init --no-cone
      git sparse-checkout set "IMDB-Dataset.csv"
      git checkout )
    mv .imdb_tmp/IMDB-Dataset.csv data/raw/IMDB-Dataset.csv
    rm -rf .imdb_tmp
    ;;
  kaggle)
    # Requires ~/.kaggle/kaggle.json
    echo ">> Downloading from Kaggle..."
    kaggle datasets download -d lakshmi25npathi/imdb-dataset-of-50k-movie-reviews -p data/raw --unzip
    # The file unzips as 'IMDB Dataset.csv'; normalize the name:
    [ -f "data/raw/IMDB Dataset.csv" ] && mv "data/raw/IMDB Dataset.csv" data/raw/IMDB-Dataset.csv
    ;;
  *)
    echo "Unknown method: $METHOD"; echo "Use: github | kaggle"; exit 1;;
esac

echo ">> Done. Rows: $(($(wc -l < data/raw/IMDB-Dataset.csv) - 1))"
