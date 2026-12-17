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

# ---------- ranking module ----------
.PHONY: rank-dev rank-lgbm rank-neural rank-blend rank-compare rank-compare-dev rank-experiments

rank-dev:       ## train LightGBM + Neural on dev sample and compare on val
	$(PY) -m src.ranking.train --model lightgbm --variant dev
	$(PY) -m src.ranking.train --model neural --variant dev --device auto
	$(PY) -m src.ranking.compare --variant dev --split val

rank-lgbm:      ## train LightGBM lambdarank on full ranker_train -> val
	$(PY) -m src.ranking.train --model lightgbm --variant full

rank-neural:    ## train Neural DIN+DCNv2 (listnet) on full ranker_train -> val
	$(PY) -m src.ranking.train --model neural --variant full --device auto

rank-blend:     ## tune RRF ensemble combining full val LightGBM + Neural predictions
	$(PY) -m src.ranking.blend --variant full --split val --method rrf --tune-weight \
		--preds-a data/predictions/ranking/lgbm_lambdarank_val.parquet \
		--preds-b data/predictions/ranking/neural_listnet_val.parquet

rank-compare:   ## generate full val LightGBM vs Neural tables and figure
	$(PY) -m src.ranking.compare --variant full --split val

rank-compare-dev:
	$(PY) -m src.ranking.compare --variant dev --split val

rank-experiments:  ## full benchmark + ablations + blend + compare (logged to data/logs/)
	bash scripts/run_ranking_experiments.sh
