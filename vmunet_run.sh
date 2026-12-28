#!/usr/bin/env bash
# 从当前实验分支的项目根目录调用，也可以用 PROJECT_DIR=/path/to/VM-UNet 指定目录。
# MODE=queue DATASET=synapse SEEDS="42 43 44" bash vmunet_run.sh
# MODE=train DATASET=isic17 SEED=42 bash vmunet_run.sh
# MODE=test DATASET=colondb CHECKPOINT=/path/to/best.pth bash vmunet_run.sh
set -euo pipefail
die() { printf '错误：%s\n' "$*" >&2; exit 2; }
cd "${PROJECT_DIR:-$PWD}"
[[ -f research_run.py && -f models/vmunet/innovations/registry.py && -f sh/_launch.sh ]] || die "请进入 261228_3M 系列分支根目录，或指定 PROJECT_DIR"
mode=${MODE:-}
ds=${DATASET:-synapse}
case "$ds" in synapse|isic17|isic18|colondb) ;; *) die "DATASET 支持 synapse、isic17、isic18、colondb" ;; esac
[[ ${FOREGROUND:-0} =~ ^[01]$ ]] || die "FOREGROUND 应为 0 或 1"
opts=("CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" "NUM_WORKERS=${NUM_WORKERS:-0}")
case "$mode" in
  queue|train)
    [[ -z ${CHECKPOINT:-} ]] || die "训练入口不接受测试用 CHECKPOINT"
    for i in 1 2 3; do
      k="MODULE${i}_ENABLED"
      flag=${!k-1}
      [[ $flag =~ ^[01]$ ]] || die "$k 应为 0 或 1"
      opts+=("$k=$flag")
    done
    if [[ $ds == synapse ]]; then
      opts+=("TOP_N_ENABLED=${TOP_N_ENABLED:-1}" "TOP_N=${TOP_N:-5}")
      if [[ ${SELECTION_METRIC:-dice} == dice ]]; then
        [[ -z ${TOP_N_LOSS_THRESHOLD:-} ]] || die 'Dice 模式不能使用 TOP_N_LOSS_THRESHOLD'
        opts+=("TOP_N_THRESHOLD=${TOP_N_THRESHOLD:-80}")
      else
        [[ -z ${TOP_N_THRESHOLD:-} ]] || die 'loss 模式请使用 TOP_N_LOSS_THRESHOLD'
      fi
    fi
    if [[ $mode == queue ]]; then
      [[ -z ${RUN_DIR:-} ]] || die "多种子队列请使用 OUTPUT_ROOT，避免 RUN_DIR 被重复使用"
      [[ -z ${SEED:-} ]] || die "多种子使用 SEEDS，请移除 SEED"
      raw=${SEEDS-42 43 44}
      raw=${raw//,/ }
      [[ $raw != *$'\n'* ]] || die "SEEDS 应写在一行"
      read -r -a seeds <<< "$raw"
      (( ${#seeds[@]} )) || die "SEEDS 不能为空"
      for s in "${seeds[@]}"; do [[ $s =~ ^[0-9]+$ ]] || die "错误的种子 $s"; done
      args=(sh/run_seed_queue.sh "$ds" "${seeds[@]}")
    else
      [[ -z ${SEEDS:-} && ${SEED:-42} =~ ^[0-9]+$ ]] || die "单次训练请用 SEED=42，移除 SEEDS"
      args=("sh/start_train_${ds}.sh")
    fi ;;
  test)
    [[ -n ${CHECKPOINT:-} && -f "$CHECKPOINT" && -r "$CHECKPOINT" ]] || die "请指定可读取的 CHECKPOINT 文件"
    [[ -r "$(dirname -- "$(realpath -- "$CHECKPOINT")")/config.json" ]] || die "权重目录缺少 config.json"
    args=("sh/start_test_${ds}.sh") ;;
  *) die "必须指定 MODE=queue、train 或 test" ;;
esac
if [[ $ds != synapse ]]; then
  [[ ${TOP_N_ENABLED:-0} == 0 && ${USE_AMP:-0} == 0 ]] || die "只有 Synapse 支持 Top-N 和 AMP"
fi
[[ -f ${args[0]} ]] || die "缺少启动文件 ${args[0]}"
printf '项目 %s，模式 %s，数据集 %s，入口 %s\n' "$PWD" "$mode" "$ds" "${args[0]}"
printf '%s\n' "${opts[@]}"
exec env "${opts[@]}" bash "${args[@]}"
