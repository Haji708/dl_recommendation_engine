# Team 04 — Two-Stage Neural Recommendation Engine for Fashion Retail

## Setup (Python 3.11+, tested on 3.13)

```bash
cd team_04
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt   # always `python -m pip`, not plain `pip`
```

On a server whose system Python is older than 3.11: `uv venv -p 3.13 .venv` or
`conda create -n recsys python=3.13`.

## Data

H&M Personalized Fashion Recommendations (Kaggle). Create a Kaggle API token (kaggle.com ->
Settings -> API), save it as `~/.kaggle/kaggle.json` with `chmod 600` (or
`export KAGGLE_API_TOKEN=...`), accept the competition rules on the competition's Data page
with your own account, then:

```bash
make data-download   # articles.csv, customers.csv, transactions_train.csv -> data/raw (no images)
make data            # Parquet, ID maps, time splits, features -> data/
make data-dev        # optional 5% customer sample -> data/dev/
make eda             # split table + figures for the paper
make pipeline        # tests -> dev -> full -> eda in one go; log in data/logs/pipeline.log
```

Split protocol, loaders and column conventions: [src/data/README.md](src/data/README.md).

## Tests

```bash
make test
```

## Demo and API

The API and demo page currently return a **placeholder item list**; the trained models are not connected yet.

```bash
docker build -t recommender .
docker run -p 8000:8000 recommender
```

Without Docker: `uvicorn src.serving.main:app --reload`

Demo: http://127.0.0.1:8000 · API docs: http://127.0.0.1:8000/docs
