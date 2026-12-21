#!/usr/bin/env bash
# Real GPU smoke: four datasets, one small training run and one strict checkpoint test each.
# Does not overwrite formal runs; uses explicit SMOKE_TEST=1 and a unique temporary output root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="${SMOKE_OUTPUT_ROOT:-$PWD/model_pth/SMOKE_ACCEPTANCE}"
mkdir -p "$root"
root="$(cd "$root" && pwd -P)"
run="$(mktemp -d "$root/acceptance_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
export FOREGROUND=1 SMOKE_TEST=1 MAX_EPOCHS=1
export BATCH_SIZE="${BATCH_SIZE:-1}" MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-1}" MAX_EVAL_CASES="${MAX_EVAL_CASES:-1}"
export BEST_DICE_THRESHOLD=0 SAVE_LAST=1 SELECTION_METRIC=loss
# Smoke-only: no TopN candidate or full formal dataset claim. Formal defaults unchanged.
export TOP_N_ENABLED=0
unset TOP_N_THRESHOLD TOP_N_LOSS_THRESHOLD
export SAVE_PNG="${SAVE_PNG:-1}"
export USE_PRETRAIN="${USE_PRETRAIN:-1}"
# Dataset-specific input paths can be set independently.
for dataset in synapse isic17 isic18 colondb; do
  train="$run/$dataset/train"
  test="$run/$dataset/test"
  mkdir -p "$train" "$test"
  case "$dataset" in
    synapse|colondb) isic_root="" ;;
    isic17) isic_root="${ISIC17_ROOT:-}" ;;
    isic18) isic_root="${ISIC18_ROOT:-}" ;;
  esac
  echo "[SMOKE] train $dataset directory=$train"
  ISIC_ROOT="$isic_root" RUN_DIR="$train" bash "sh/start_train_${dataset}.sh"
  [[ -s "$train/best.pth" && -s "$train/config.json" ]] || { echo "[ERROR] Missing smoke checkpoint: $train" >&2; exit 1; }
  echo "[SMOKE] test $dataset directory=$test"
  ISIC_ROOT="$isic_root" RUN_DIR="$test" CHECKPOINT="$train/best.pth" bash "sh/start_test_${dataset}.sh"
  [[ -s "$test/metrics.json" ]] || { echo "[ERROR] Missing smoke metrics: $test" >&2; exit 1; }
  echo "[SMOKE] PASS $dataset"
done
echo "[SMOKE] all four datasets passed; artifacts=$run; this is not a full training/evaluation result"
