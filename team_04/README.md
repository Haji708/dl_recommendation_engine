# Team 04 — Two-Stage Neural Recommendation Engine for Fashion Retail

## Setup (Python 3.13)

```bash
cd team_04
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

H&M Personalized Fashion Recommendations (Kaggle). Create a Kaggle API token, accept the
competition rules on the competition's Data page, then:

```bash
make data-download   # articles.csv, customers.csv, transactions_train.csv -> data/raw (no images)
make data            # Parquet, ID maps, time splits, features -> data/
make data-dev        # optional 5% customer sample -> data/dev/
```

Split protocol, loaders and column conventions: [src/data/README.md](src/data/README.md).

## Tests

```bash
make test
```
