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

# ---------- evaluation module ----------
.PHONY: eval eval-dev

eval-dev:       ## three baselines on the dev sample's val -> runs/eval/dev/val
	$(PY) -m src.evaluation.evaluate --variant dev --split val --baseline popularity_1w
	$(PY) -m src.evaluation.evaluate --variant dev --split val --baseline popularity_26w
	$(PY) -m src.evaluation.evaluate --variant dev --split val --baseline recent
	$(PY) -m src.evaluation.plots --variant dev

eval:           ## three baselines on the full val -> runs/eval/full/val
	$(PY) -m src.evaluation.evaluate --variant full --split val --baseline popularity_1w
	$(PY) -m src.evaluation.evaluate --variant full --split val --baseline popularity_26w
	$(PY) -m src.evaluation.evaluate --variant full --split val --baseline recent
	$(PY) -m src.evaluation.plots --variant full

# ---------- serving module ----------
.PHONY: serve-export latency

serve-export:   ## API files -> artifacts/serving (two-tower too if checkpoints/best_twotower.pt exists)
	$(PY) -m src.serving.export --variant full

latency:        ## p50/p95/p99, memory, size -> runs/serving/latency.json, report/tables/serving_latency.*
	$(PY) scripts/latency.py
