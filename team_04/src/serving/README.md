# Serving module (owner: Ibrahim Aghazada)

Code: `src/serving/`. Tests: `tests/test_serving.py`. Benchmark: `scripts/latency.py`.
Run every command from `team_04/`.

## How it works

```
offline (make serve-export)                          online (make serve / docker-run)
processed data (serve cutoff 2020-09-23) ──┐
evaluation baselines (popular, recent) ────┼─> artifacts/serving/ ──> FastAPI: customer_id -> 12 articles
retrieval TwoTower + checkpoint ───────────┘    (numpy files)          numpy + FAISS, no PyTorch
```

`export.py` runs everything heavy once: it fits the popularity baseline, takes every customer's
recent purchases and, if `checkpoints/best_twotower.pt` exists, runs the two towers over all
articles and customers. The API only looks vectors up and searches a FAISS index, so the
container needs neither PyTorch nor the training data.

Every list is computed from data before the `serve` cutoff (2020-09-23, the day after the data
ends), with the same leak-free loaders as the experiments.

## Models and fallbacks

| Model | Recommends | Serves a customer when | Otherwise |
|---|---|---|---|
| `two_tower` | top-k articles by user · item vector, FAISS search | the customer was in the retriever's training window (`ranker_train` history, 738,405 customers) | `recent` |
| `recent` | the customer's last distinct purchases, filled with popular items | the customer bought anything before the cutoff (1,362,281 customers) | `popular` |
| `popular` | best sellers of the last week | always | — |

Customers outside the training window get no two-tower list because their ID embedding was never
trained. An unknown `customer_id` (a new customer) gets the popular list: the cold-start case.

`popular` and `recent` call `PopularityBaseline` and `recent_items()` of `src/evaluation/baselines.py`;
`tests/test_serving.py` checks that the API returns exactly what the evaluation scored
(for the evaluated K = 12; above 12 `recent` is filled with popular items).
The default model is `two_tower` when exported, else `recent` (`RECSYS_DEFAULT_MODEL` overrides it).

The reranker is not connected yet: when the ranking module exports a model, it goes between the
two-tower candidates and the response.

## Plugging in the trained two-tower

The checkpoint is not in Git. Put the retrieval module's `best_twotower.pt` into `checkpoints/`
(it must match `configs/model_kwargs.json`), then:

```bash
make serve-export      # adds tt_item_emb.npy, tt_user_rows.npy, tt_user_emb.npy (~120 MB)
make latency           # re-measure: flat and HNSW index
make docker-build      # the image picks the new artifacts up
```

## API

| Endpoint | |
|---|---|
| `GET /` | demo page: random known customer, new (unknown) customer, model switch, purchase history |
| `GET /recommend?customer_id=…&k=12&model=…` | `k` 1–100; `model` = `two_tower`, `recent` or `popular` |
| `GET /customers/sample` | 24 real customer_ids with 8+ past purchases, for the demo and the benchmark |
| `GET /health` | loaded models, index type, startup time, peak memory, artifact manifest |
| `GET /docs` | interactive OpenAPI documentation |

```json
{"customer_id": "15fab3…", "known_customer": true, "model": "two_tower", "served_by": "recent",
 "items": ["0537116001", "…"], "details": [{"article_id": "0537116001", "name": "Tara turtleneck top",
 "type": "Sweater", "colour": "Black", "group": "Ladieswear"}, "…"], "scores": null,
 "history": ["…"], "took_ms": 0.03}
```

`served_by` differs from `model` when a fallback answered. Wrong input gives HTTP 422; missing
artifacts give 503.

| Variable | Default | |
|---|---|---|
| `RECSYS_SERVING_DIR` | `artifacts/serving` | artifact folder |
| `RECSYS_DEFAULT_MODEL` | `two_tower` if exported, else `recent` | model when the request names none |
| `RECSYS_INDEX` | `flat` | `flat` = exact inner product (same ranking as offline evaluation); `hnsw` = approximate |

## Measured (MacBook Air, Apple silicon, CPU, one worker, 1000 sequential requests, k = 12)

| | Native | Docker |
|---|---:|---:|
| p50 / p95, known customer (`recent`) | 0.48 / 0.53 ms | 0.88 / 1.12 ms |
| p50 / p95, unknown customer (`popular`) | 0.44 / 0.47 ms | 0.81 / 0.99 ms |
| Peak memory of the API | 171 MB | 158 MB |
| Artifacts / image | 72.5 MB | 484.5 MB image |
| Startup | 0.02 s | 0.04 s |

Two-tower numbers will be added after the trained checkpoint is exported. Full tables:
`report/tables/serving_latency*.md`; raw runs: `runs/serving/latency*.json`.

## Limitations

- A snapshot: lists and vectors are as of 2020-09-23. New purchases need a new export
  (offline, about 5 s for the base artifacts on a laptop).
- `customer_id` is looked up by its first 16 hex digits; the export fails if two customers
  ever share them (none do in H&M).
- Latency is measured with sequential requests on one worker; it is not a load test.
- No product images: the image folder of the Kaggle dataset is not downloaded.
