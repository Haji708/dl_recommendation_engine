# Ranking module (owner: Sahib Aliyev)

Stage-2 candidate reranking for the H&M Two-Stage Neural Recommendation Engine:
**LightGBM (`lambdarank` / `binary`)** vs **PyTorch Neural Reranker (`DIN + DCNv2`, `listnet` / `bce`)**.

Code: `src/ranking/`. Config: `configs/ranking.yaml`. Tests: `tests/test_ranking*.py`,
`tests/test_lgbm_ranker.py`, `tests/test_neural_ranker.py`. Run every command from `team_04/`.

| Output | Path |
|---|---|
| Run logs | `runs/ranking/<variant>/<split>/<run_name>.json` (`dev` runs are gitignored) |
| Checkpoints | `checkpoints/ranking/<variant>/<run_name>_<train_split>/` (gitignored) |
| Prediction Parquets | `data/predictions/ranking/<run_name>_<split>.parquet` (gitignored) |
| Comparison tables | `report/tables/ranking_comparison.{md,tex}` (`*_dev.*` for dev) |
| Comparison figure | `report/figures/ranking_comparison.png` (`*_dev.png` for dev) |

## Two-stage protocol (zero leakage)

- **Tuning & model selection**: fit on `ranker_train` labels (`t_dat < 2020-09-02`), evaluate on `val` (`< 2020-09-09`).
- **Final test evaluation (locked)**: refit chosen hyperparameters on `val` labels and evaluate **once** on `test` (`< 2020-09-16`) with `--confirm-test`. Early stopping on `test` labels is disabled automatically.
- **Serving (`serve`, `2020-09-23`)**: pure inference via `--checkpoint` with zero target access.
- Every training/inference run enforces `api.check_fit(train_split, eval_split, strict=True)`.

## Features (64 total, strictly pre-cutoff)

Defined in `src/ranking/features.py` and shared identically by both models:
- **15 categorical features** (`Int32`, `0 = padding/unknown`, sized from `vocab.json` + `age_bucket=6`).
- **49 numerical features** (`Float32`, finite, zero nulls): retrieval rank/score distribution, user & item popularity/momentum stats, and user × item repurchase, taxonomy affinity, favourite-group match, and cold-user-safe price features.
- The Neural Reranker additionally encodes the user's last-50 purchase sequence (`user_seq.parquet`) using **DIN-style target-item attention** (exact zero vector for cold users).

## Quick start (local dev vs GPU server)

Run tests on synthetic data (no Kaggle CSVs or GPU needed):

```bash
make test
```

On the **AI Academy GPU server** (Linux + CUDA), install `requirements.txt` (with a CUDA PyTorch wheel if needed) and build the dataset (`make data-dev` / `make data`), then run:

```bash
# 1. Fast sanity check on the 5% dev sample (never report dev numbers)
make rank-dev

# 2. Full validation runs + ablations + hybrid blend in one logged script
VARIANT=full DEVICE=cuda bash scripts/run_ranking_experiments.sh

# Or run individual models / ablations:
python -m src.ranking.train --model lightgbm --variant full
python -m src.ranking.train --model lightgbm --objective binary --variant full
python -m src.ranking.train --model lightgbm --feature-set no_interactions --variant full
python -m src.ranking.train --model neural --variant full --device cuda
python -m src.ranking.train --model neural --loss bce --variant full --device cuda
python -m src.ranking.train --model neural --no-sequence --variant full --device cuda

# 3. Hybrid LightGBM + Neural ensemble (RRF or per-user z-score blend; tune weight on val only)
python -m src.ranking.blend --variant full --split val --method rrf --tune-weight \
    --preds-a data/predictions/ranking/lgbm_lambdarank_val.parquet \
    --preds-b data/predictions/ranking/neural_listnet_val.parquet

# 4. Side-by-side comparison tables and figure
python -m src.ranking.compare --variant full --split val
```

### Using Two-Tower retrieval candidates

Pass any Retrieval candidate Parquet (`customer_idx`, `article_idx`, `rank`, optional `score`):

```bash
python -m src.ranking.train --model lightgbm --variant full \
    --train-candidates data/candidates/two_tower_ranker_train.parquet \
    --eval-candidates  data/candidates/two_tower_val.parquet

python -m src.ranking.train --model neural --variant full --device cuda \
    --train-candidates data/candidates/two_tower_ranker_train.parquet \
    --eval-candidates  data/candidates/two_tower_val.parquet
```

### Final locked test run (run once after all choices are frozen on `val`)

```bash
python -m src.ranking.train --model lightgbm --variant full \
    --train-split val --eval-split test --confirm-test --n-estimators <best_iter>

python -m src.ranking.train --model neural --variant full --device cuda \
    --train-split val --eval-split test --confirm-test --epochs <best_epoch>
```

## Handoff to Evaluation (`src/evaluation/`)

Every run writes a top-12 Parquet (`customer_idx`, `article_idx`, 1-based unique `rank <= 12`, `score`) directly accepted by the Evaluation module:

```bash
python -m src.evaluation.evaluate --variant full --stage rerank \
    --model lgbm_lambdarank --preds data/predictions/ranking/lgbm_lambdarank_val.parquet

python -m src.evaluation.evaluate --variant full --stage rerank \
    --model neural_listnet --preds data/predictions/ranking/neural_listnet_val.parquet
```

## Handoff to Deployment / Serving (`src/serving/`)

Both models expose the same checkpoint load + `predict_top_k` interface:

```python
from src.ranking import LightGBMReranker, build_ranking_frame
from src.ranking.neural_dataset import UserSequenceTable
from src.ranking.neural_ranker import NeuralReranker

# Build pre-cutoff features for retrieved candidates on the "serve" split:
frame = build_ranking_frame(candidates_df, split="serve", variant="full")

# Option A: LightGBM
lgbm = LightGBMReranker.load("checkpoints/ranking/full/lgbm_lambdarank_val")
top12 = lgbm.predict_top_k(frame, top_k=12)

# Option B: Neural Reranker (DIN+DCNv2)
neural = NeuralReranker.load("checkpoints/ranking/full/neural_listnet_val", device="cpu")
seqs = UserSequenceTable.from_split("serve", users=frame["customer_idx"].unique(), variant="full")
top12 = neural.predict_top_k(frame, seq_table=seqs, top_k=12)
```
