#!/usr/bin/env bash
# 共用启动入口：默认 nohup，队列使用 FOREGROUND=1 以等待真实训练退出。
set -euo pipefail
MODE="$1"; DATASET="$2"; shift 2
cd "$(dirname "${BASH_SOURCE[0]}")/.."


# SAVE_LAST 仅控制最后一轮权重：0 不保存；1 正常结束训练后仅保存一次。
# 不会逐轮写入或覆盖 last.pth；必须在重新加载 best.pth 之前保存。
SAVE_LAST="${SAVE_LAST:-1}"


# 物理 GPU 编号由外部指定，Python 不再覆盖。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${CUDA_DEVICE:-1}}"
# 默认作者实验随机种子，允许队列覆盖；同一 seed 可重复。
export PYTHONHASHSEED="${SEED:-42}"

# 同一个选择参数同时决定 Best 与 Synapse TopN 的排序方向。
SELECTION_METRIC="${SELECTION_METRIC:-dice}"

# 安装、训练、测试共享配置，自动定位 Base；自定义值在 sh/env_config.sh。
source sh/env_config.sh
source sh/_conda_env.sh

case "$SKIP_CONDA" in
  0) vmunet_resolve_conda; vmunet_activate_conda ;;
  1) echo "[CONDA] Explicit SKIP_CONDA=1; using current Python: $(command -v python)" ;;
  *) vmunet_die "SKIP_CONDA must be 0 or 1"; exit 2 ;;
esac



case "$SAVE_LAST" in
  0|1) ;;
  *) echo "[ERROR] SAVE_LAST must be 0 or 1: $SAVE_LAST" >&2; exit 2 ;;
esac



case "$SELECTION_METRIC" in
  loss|dice) ;;
  *) echo "[ERROR] SELECTION_METRIC must be loss or dice: $SELECTION_METRIC" >&2; exit 2 ;;
esac

# 训练轮数、batch、学习率均可覆盖，不强制和 EMCAD 相同。
if [[ "$DATASET" == colondb ]]; then
  default_batch=16; default_epochs=200; default_lr=0.0001; default_wd=0.0001; default_eta=0.000001
else
  default_batch=8; default_epochs=300; default_lr=0.001; default_wd=0.01; default_eta=0.00001
fi
args=("$MODE" "$DATASET" --seed "${SEED:-42}" --batch-size "${BATCH_SIZE:-$default_batch}" --epochs "${MAX_EPOCHS:-$default_epochs}" --lr "${BASE_LR:-$default_lr}" --eta-min "${ETA_MIN:-$default_eta}" --weight-decay "${WEIGHT_DECAY:-$default_wd}" --drop-path "${DROP_PATH:-0.2}" --num-workers "${NUM_WORKERS:-0}" --amp "${USE_AMP:-0}" --save-last "$SAVE_LAST" --selection-metric "$SELECTION_METRIC" --top-n-enabled "${TOP_N_ENABLED:-0}" --top-n "${TOP_N:-5}" --smoke "${SMOKE_TEST:-0}" --max-train-batches "${MAX_TRAIN_BATCHES:-2}" --max-eval-cases "${MAX_EVAL_CASES:-1}" --save-png "${SAVE_PNG:-1}" --save-probability "${SAVE_PROBABILITY:-0}" --pretrain "${USE_PRETRAIN:-1}")



# 默认路径由 Python 解析上四级；显式环境变量仅在用户设置后覆盖。
for pair in BEST_DICE_THRESHOLD:best-dice-threshold TOP_N_THRESHOLD:top-n-threshold TOP_N_LOSS_THRESHOLD:top-n-loss-threshold IMG_SIZE:img-size T_MAX:t-max DATA_ROOT:data-root PRETRAINED_WEIGHT:pretrained-weight OUTPUT_ROOT:output-root CHECKPOINT:checkpoint ISIC_ROOT:isic-root ROOT_PATH:root-path VOLUME_PATH:volume-path LIST_DIR:list-dir RUN_DIR:run-dir COLON_ROOT:colon-root CLIP:clip USE_AUGMENTATION:augmentation THRESHOLD:threshold PRED_NORMALIZE:pred-normalize SCALE_RATES:scale-rates COLON_SCHEDULER:colon-scheduler; do
  key="${pair%%:*}"; flag="${pair#*:}"
  if [[ -n "${!key:-}" ]]; then args+=("--$flag" "${!key}"); fi
done
# Resolve interpreter before nohup; capture a missing Python before launching a job.
command -v python >/dev/null 2>&1 || { echo "[ERROR] Python not found" >&2; exit 2; }
case "${FOREGROUND:-0}" in 0|1) ;; *) echo "[ERROR] FOREGROUND must be 0 or 1" >&2; exit 2;; esac
mkdir -p logs
stamp="$(date +%Y%m%d_%H%M%S)_$$"
log="logs/${MODE}_${DATASET}_seed${SEED:-42}_${stamp}.log"
printf '[START] GPU=%s LOG=%s COMMAND=' "$CUDA_VISIBLE_DEVICES" "$log"
printf '%q ' python -u -X faulthandler research_run.py "${args[@]}" "$@"
printf '\n'
# The supervisor records the real Python PID and exit status even for native crashes.
if [[ "${FOREGROUND:-0}" == 1 ]]; then
  exec bash sh/_run_logged.sh "$log" python -u -X faulthandler research_run.py "${args[@]}" "$@"
fi
nohup bash sh/_run_logged.sh "$log" python -u -X faulthandler research_run.py "${args[@]}" "$@" </dev/null >/dev/null 2>&1 &
echo "SUPERVISOR_PID=$!; LOG=$log; PYTHON_PID_FILE=${log%.log}.pid; EXIT_FILE=${log%.log}.exit"
