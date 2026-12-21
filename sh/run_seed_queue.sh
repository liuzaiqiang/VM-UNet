#!/usr/bin/env bash
# 队列仅在前一个训练 Python 进程退出后才启动下一个。重复种子合法。
# SELECTION_METRIC=loss|dice 可通过环境变量传递给各次训练；Synapse TopN 自动使用同一策略。
# BEST_DICE_THRESHOLD=75 独立传递给各次训练（Dice 严格大于75%，0关闭门槛）。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
if (( $# < 2 )); then echo "Usage: $0 synapse|isic17|isic18|colondb seed [seed...]"; exit 2; fi
dataset="$1"; shift
case "$dataset" in synapse|isic17|isic18|colondb) ;; *) exit 2;; esac
for seed in "$@"; do [[ "$seed" =~ ^[0-9]+$ ]] || exit 2; done
mkdir -p logs
if [[ "${QUEUE_CHILD:-0}" != 1 && "${FOREGROUND:-0}" != 1 ]]; then
  log="logs/queue_${dataset}_$(date +%Y%m%d_%H%M%S)_$$.log"
  QUEUE_CHILD=1 nohup bash "$SCRIPT_DIR/run_seed_queue.sh" "$dataset" "$@" >"$log" 2>&1 </dev/null &
  echo "$!" >"${log%.log}.pid"
  echo "QUEUE_PID=$! LOG=$log"
  exit 0
fi
active=""
trap 'if [[ -n "$active" ]]; then kill -TERM "$active" 2>/dev/null || true; wait "$active" || true; fi; exit 130' TERM INT
failed=0
for seed in "$@"; do
  echo "[QUEUE] start seed=$seed $(date -Is)"
  SEED="$seed" FOREGROUND=1 bash "sh/start_train_${dataset}.sh" &
  active=$!
  if wait "$active"; then
    echo "[QUEUE] done seed=$seed $(date -Is)"
  else
    rc=$?; failed=1
    echo "[QUEUE] failed seed=$seed exit=$rc"
    [[ "${CONTINUE_ON_ERROR:-0}" == 1 ]] || exit "$rc"
  fi
  active=""
done
exit "$failed"
