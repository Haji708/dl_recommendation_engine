#!/usr/bin/env bash
# Download the H&M Personalized Fashion Recommendations CSVs (no images) into data/raw.
# Needs: a Kaggle API token (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN) and the
# competition rules accepted on the Kaggle website.
set -euo pipefail
COMP="h-and-m-personalized-fashion-recommendations"
RAW="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW"
cd "$RAW"
for f in articles.csv customers.csv transactions_train.csv; do
  if [[ -f "$f" ]]; then echo "ok: $f already present"; continue; fi
  kaggle competitions download -c "$COMP" -f "$f" -p .
  if [[ -f "$f.zip" ]]; then unzip -o -q "$f.zip" && rm -f "$f.zip"; fi
  [[ -f "$f" ]] || { echo "error: $f missing after download" >&2; exit 1; }
done
ls -lh "$RAW"
