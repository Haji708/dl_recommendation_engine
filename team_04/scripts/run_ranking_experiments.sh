#!/usr/bin/env bash
# Runs the full Stage-2 ranking benchmark + ablations + hybrid blend + report tables/plots
# and logs everything (including GPU & peak memory) to data/logs/ranking_<variant>.log.
#
# Usage (from team_04, venv active):
#   VARIANT=dev  bash scripts/run_ranking_experiments.sh
#   VARIANT=full DEVICE=cuda bash scripts/run_ranking_experiments.sh
#   VARIANT=full DEVICE=cuda TRAIN_CANDS=cands_train.parquet EVAL_CANDS=cands_val.parquet \
#       bash scripts/run_ranking_experiments.sh lgbm neural blend compare
set -uo pipefail
cd "$(dirname "$0")/.."

VARIANT=${VARIANT:-full}
DEVICE=${DEVICE:-auto}
PY=${PY:-python}
TRAIN_CANDS=${TRAIN_CANDS:-}
EVAL_CANDS=${EVAL_CANDS:-}

mkdir -p data/logs
LOG="data/logs/ranking_${VARIANT}.log"

STEPS=("$@")
if [[ ${#STEPS[@]} -eq 0 ]]; then
  STEPS=(tests lgbm lgbm_binary lgbm_no_inter neural neural_bce neural_no_seq blend compare)
fi

CAND_ARGS=()
if [[ -n "$TRAIN_CANDS" ]]; then
  CAND_ARGS+=(--train-candidates "$TRAIN_CANDS")
fi
if [[ -n "$EVAL_CANDS" ]]; then
  CAND_ARGS+=(--eval-candidates "$EVAL_CANDS")
fi

if [[ "$VARIANT" == "dev" ]]; then
  PRED_DIR="data/dev/predictions/ranking"
else
  PRED_DIR="data/predictions/ranking"
fi

{
  echo "===== $(date '+%F %T')  variant=$VARIANT  device=$DEVICE  steps: ${STEPS[*]}"
  echo "python: $($PY --version 2>&1)"
  echo "libs:   $($PY -c 'import polars, lightgbm, torch; print(f"polars={polars.__version__} lightgbm={lightgbm.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()}")' 2>&1)"
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "gpu:    $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1)"
  fi
} | tee "$LOG"

run() {
  local name=$1
  shift
  echo "----- [$name] $*" | tee -a "$LOG"
  local t0=$SECONDS
  local cmd=("$@")
  if [[ "$(uname)" == "Darwin" && -x /usr/bin/time ]]; then
    cmd=(/usr/bin/time -l "$@")
  elif /usr/bin/time -v true >/dev/null 2>&1; then
    cmd=(/usr/bin/time -v "$@")
  fi
  if "${cmd[@]}" >>"$LOG" 2>&1; then
    echo "----- [$name] OK in $((SECONDS - t0))s" | tee -a "$LOG"
  else
    echo "----- [$name] FAILED after $((SECONDS - t0))s (see $LOG)" | tee -a "$LOG"
    exit 1
  fi
}

for step in "${STEPS[@]}"; do
  case "$step" in
    tests)
      run tests "$PY" -m pytest -q
      ;;
    lgbm)
      run lgbm "$PY" -m src.ranking.train --model lightgbm --objective lambdarank \
        --variant "$VARIANT" "${CAND_ARGS[@]}"
      ;;
    lgbm_binary)
      run lgbm_binary "$PY" -m src.ranking.train --model lightgbm --objective binary \
        --variant "$VARIANT" "${CAND_ARGS[@]}"
      ;;
    lgbm_no_inter)
      run lgbm_no_inter "$PY" -m src.ranking.train --model lightgbm --objective lambdarank \
        --feature-set no_interactions --variant "$VARIANT" "${CAND_ARGS[@]}"
      ;;
    neural)
      run neural "$PY" -m src.ranking.train --model neural --loss listnet \
        --device "$DEVICE" --variant "$VARIANT" "${CAND_ARGS[@]}"
      ;;
    neural_bce)
      run neural_bce "$PY" -m src.ranking.train --model neural --loss bce \
        --device "$DEVICE" --variant "$VARIANT" "${CAND_ARGS[@]}"
      ;;
    neural_no_seq)
      run neural_no_seq "$PY" -m src.ranking.train --model neural --loss listnet \
        --no-sequence --device "$DEVICE" --variant "$VARIANT" "${CAND_ARGS[@]}"
      ;;
    blend)
      run blend "$PY" -m src.ranking.blend --variant "$VARIANT" --split val \
        --method rrf --tune-weight \
        --preds-a "${PRED_DIR}/lgbm_lambdarank_val.parquet" \
        --preds-b "${PRED_DIR}/neural_listnet_val.parquet"
      ;;
    compare)
      run compare "$PY" -m src.ranking.compare --variant "$VARIANT" --split val
      ;;
    *)
      echo "unknown step: $step" | tee -a "$LOG"
      exit 2
      ;;
  esac
done

echo "===== ALL DONE $(date '+%F %T')" | tee -a "$LOG"
