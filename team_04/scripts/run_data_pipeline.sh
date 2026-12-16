#!/usr/bin/env bash
# Runs the whole data module and logs everything to data/logs/pipeline.log:
#   tests -> dev sample -> full data -> EDA (split table + figures)
# Usage (from team_04, venv active):  bash scripts/run_data_pipeline.sh [tests|dev|full|eda ...]
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/logs
LOG=data/logs/pipeline.log
STEPS=("$@"); [[ ${#STEPS[@]} -eq 0 ]] && STEPS=(tests dev full eda)
PY=${PY:-python}

{
  echo "===== $(date '+%F %T')  steps: ${STEPS[*]}"
  echo "python: $($PY --version 2>&1)  polars: $($PY -c 'import polars; print(polars.__version__)' 2>&1)"
  mem_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null)
  mem_b=${mem_kb:+$((mem_kb * 1024))}
  echo "machine: $(uname -sm)  RAM: $(( ${mem_b:-$(sysctl -n hw.memsize 2>/dev/null || echo 0)} / 1073741824 )) GB"
} | tee "$LOG"

run() {
  local name=$1; shift
  echo "----- [$name] $*" | tee -a "$LOG"
  local t0=$SECONDS
  local cmd=("$@")
  if [[ "$(uname)" == "Darwin" && -x /usr/bin/time ]]; then
    cmd=(/usr/bin/time -l "$@")        # macOS: also logs peak memory
  elif /usr/bin/time -v true >/dev/null 2>&1; then
    cmd=(/usr/bin/time -v "$@")        # Linux (GNU time): also logs peak memory
  fi
  if "${cmd[@]}" >>"$LOG" 2>&1; then
    echo "----- [$name] OK in $((SECONDS - t0))s" | tee -a "$LOG"
  else
    echo "----- [$name] FAILED after $((SECONDS - t0))s (see $LOG)" | tee -a "$LOG"
    exit 1
  fi
}

for s in "${STEPS[@]}"; do
  case $s in
    tests) run tests $PY -m pytest -q ;;
    dev)   run dev   $PY -m src.data.build --variant dev ;;
    full)  run full  $PY -m src.data.build --variant full ;;
    eda)   run eda   $PY -m src.data.eda --variant full ;;
    *) echo "unknown step $s"; exit 2 ;;
  esac
done
echo "===== ALL DONE $(date '+%F %T')" | tee -a "$LOG"
