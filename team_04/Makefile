PY ?= python

.PHONY: data-download data data-dev eda eda-dev test pipeline

# ---------- data module ----------
data-download:  ## download the three H&M CSVs from Kaggle into data/raw
	bash scripts/download_data.sh

data:           ## full pipeline: parquet, ID maps, splits, features
	$(PY) -m src.data.build --variant full

data-dev:       ## same on a deterministic 5% customer sample (data/dev)
	$(PY) -m src.data.build --variant dev

eda:            ## split table + dataset figures for the paper
	$(PY) -m src.data.eda --variant full

eda-dev:
	$(PY) -m src.data.eda --variant dev

pipeline:       ## tests -> dev -> full -> eda, logged to data/logs/pipeline.log
	bash scripts/run_data_pipeline.sh

# ---------- tests ----------
test:
	$(PY) -m pytest -q
