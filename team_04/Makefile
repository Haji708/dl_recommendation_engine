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

# ---------- serving module ----------
.PHONY: serve-export latency serve docker-build docker-run docker-latency

serve-export:   ## API files -> artifacts/serving (two-tower too if checkpoints/best_twotower.pt exists)
	$(PY) -m src.serving.export --variant full

latency:        ## p50/p95/p99, memory, size -> runs/serving/latency.json, report/tables/serving_latency.*
	$(PY) scripts/latency.py

serve:          ## API + demo without Docker: http://127.0.0.1:8000
	$(PY) -m uvicorn src.serving.main:app --port 8000

docker-build:   ## CPU image with the API and artifacts/serving (run serve-export first)
	docker build -t team04-recommender .

docker-run:     ## demo: http://127.0.0.1:8000
	docker run --rm -p 8000:8000 team04-recommender

docker-latency: ## latency/memory of the container -> runs/serving/latency_docker.json
	docker run -d --rm --name team04-bench -p 8766:8000 team04-recommender
	sleep 3
	$(PY) scripts/latency.py --url http://127.0.0.1:8766 --tag docker --docker-image team04-recommender; \
	status=$$?; docker stop team04-bench >/dev/null; exit $$status

# ---------- report ----------
.PHONY: report

report:         ## report/report.pdf (IEEE); needs tectonic (brew install tectonic)
	cd report && tectonic -X compile report.tex

slides:         ## presentation/presentation.pdf: charts from runs/, then the deck (needs tectonic)
	$(PY) presentation/make_figures.py
	cd presentation && tectonic -X compile presentation.tex
