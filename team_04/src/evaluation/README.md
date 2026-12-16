# Evaluation module

Code: `src/evaluation/`. Tests: `tests/test_eval.py`. Run every command from `team_04/`.

| Output | Path |
|---|---|
| Run logs | `runs/eval/<variant>/<split>/<model>.json` (`dev` runs are gitignored) |
| Result tables | `report/tables/eval_results.{tex,md}` |
| Cold-start figure | `report/figures/eval_cold_start.png` |

Dev outputs end in `_dev`. Dev numbers are for debugging only: never report them.

Metrics are MAP@12 (primary), NDCG@12 and Recall@K over **all** rows of `load_targets(split)`.
A user without predictions scores 0.

p95 latency is **not** measured or reported here: it belongs to Deployment.

## Prediction file (Retrieval and Ranking)

One Parquet file per model and split, one row per (user, article):

| Column | Type | |
|---|---|---|
| `customer_idx` | int | shared index from `src.data.api` |
| `article_idx` | int | shared index; `0` is padding and is dropped |
| `rank` | int | **1-based**, 1 = best, no ties within a user |
| `score` | float | optional, ignored: `rank` decides the order |

Retrieval: ranks up to 500. Reranking: ranks 1 to 12.

Export with polars, from arrays `customer_idx`, `article_idx`, `score` of equal length:

```python
import polars as pl
df = pl.DataFrame({"customer_idx": customer_idx, "article_idx": article_idx, "score": score})
df = df.with_columns(pl.col("score").fill_nan(None))  # NaN would otherwise rank first
df = df.sort(["customer_idx", "score", "article_idx"], descending=[False, True, False], nulls_last=True)
df = df.unique(["customer_idx", "article_idx"], keep="first", maintain_order=True)  # keeps the best score
df = df.with_columns(pl.col("score").rank("ordinal", descending=True).over("customer_idx").alias("rank"))
df.filter(pl.col("rank") <= 500).write_parquet("preds_val.parquet")  # reranker: <= 12
```

## Scoring

Baselines, on the dev sample and then on the full data:

```bash
python -m src.evaluation.evaluate --variant dev  --baseline popularity_1w
python -m src.evaluation.evaluate --variant full --baseline popularity_1w
python -m src.evaluation.evaluate --variant full --baseline popularity_26w
python -m src.evaluation.evaluate --variant full --baseline recent
```

Your model:

```bash
python -m src.evaluation.evaluate --variant full --stage retrieval --model two_tower --preds preds_val.parquet
python -m src.evaluation.evaluate --variant full --stage rerank --model lightgbm --preds preds_val.parquet
```

- `--variant` defaults to `RECSYS_DATA`, else `dev`. **Pass `--variant full` for real numbers.**
- `--split` defaults to `val`. A rerun with the same model name overwrites its log.

> **Test lock.** `--split test` is refused without `--confirm-test`. The test week is touched
> once, for the final numbers, after every choice has been made on `val`:
> `python -m src.evaluation.evaluate --variant full --split test --confirm-test --model <name> --preds <file>`

## Tables and figure

```bash
python -m src.evaluation.plots                  # full runs
python -m src.evaluation.plots --variant dev    # *_dev files
```

Both read `val` and, if present, `test`. `--split val|test` keeps one split only and
**overwrites the same files**. All runs of a split must cover the same users, and the figure
holds at most 8 of them.

`make eval-dev` and `make eval` run the three baselines on `val` and then the plots.

## Known limitations

- A retrieval file (500 candidates for every `val` user) is about 36 million rows. It is
  converted in chunks (measured: 20 million synthetic rows in 5 s with a 2 GB peak), but the
  full size has not been run.
- Rows with a null or `NaN` score are left out by the export snippet above.
- `--pop-weeks` (`n_weeks`) turns the history into Python lists, which is likely slow for long
  windows. Aggregate in polars instead.
