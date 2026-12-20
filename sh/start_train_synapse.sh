#!/usr/bin/env bash
# synapse train：所有公共参数在 _launch.sh 中集中解释；可用环境变量或 CLI 覆盖。
# 作者默认 BATCH_SIZE=32；本工程默认 8（显存适配），可显式 BATCH_SIZE=32 恢复。
# SEED=42 MAX_EPOCHS=300 BASE_LR=0.001 为作者代码默认。
# IMG_SIZE/T_MAX 不设置时按数据集采用作者代码值；Synapse 224/100，ISIC 256/50。
# 最后一轮权重保存开关：0=完全不保存 last.pth；1=所有训练轮次正常结束后，仅保存一次最后一轮模型权重。
# 不影响 best.pth 或 TopN；队列中每个 seed 独立执行本规则。可用外部 SAVE_LAST=0/1 覆盖。
export SAVE_LAST="${SAVE_LAST:-1}"
# loss：训练集平均 Loss 最小；dice：12病例 test_vol Dice 最大（并非独立验证集）。
# 同一参数同时控制 best.pth 与 TopN 排名；默认 dice。
export SELECTION_METRIC="${SELECTION_METRIC:-dice}"
# Best 独立保存门槛（百分数）：Dice 模式须严格超过该值且创历史新高；0 关闭门槛，Loss 模式不受影响。
# 所有轮次未达标时不生成 best.pth；仍记录历史最高值，TopN 和 last.pth 不受影响。
export BEST_DICE_THRESHOLD="${BEST_DICE_THRESHOLD:-75}"
# 固定每个 Epoch 在12病例 test_vol 上只计算 Dice 并记录耗时；仅 TopN 入榜候选补算完整指标。
# 0/1 控制是否启用 TopN；榜单数量默认5。Best 不受榜单门槛影响。
export TOP_N_ENABLED="${TOP_N_ENABLED:-1}"
export TOP_N="${TOP_N:-5}"

# Dice 模式可设 TOP_N_THRESHOLD=80（百分数，最低 Dice）；未设默认80。
# Loss 模式可设 TOP_N_LOSS_THRESHOLD=0.3（原始 Loss，最高允许值）；未设无门槛。
# 两类阈值不可混用。需要时在启动命令前设置，或取消下方相应注释。
if [[ "$SELECTION_METRIC" == dice ]]; then
    export TOP_N_THRESHOLD="${TOP_N_THRESHOLD:-80}"
fi
# export TOP_N_LOSS_THRESHOLD=0.3


# TOP_N_ENABLED 只适用于 Synapse。
# 训练全部结束后不自动测试；若生成 best.pth 则日志记录绝对路径，否则报告未达门槛。需要时手动运行 start_test_synapse.sh。
# CHECKPOINT 为测试权重绝对路径；必须同时保留同目录 config.json。
# 正式训练默认精简日志。故障排查可显式开启：BATCH_LOG_INTERVAL=1 CASE_LOG_ENABLED=1。
# BATCH_LOG_INTERVAL=0 关闭逐 batch 诊断；正整数表示间隔。CASE_LOG_ENABLED=0/1 控制病例诊断。
# CONDA_BASE / CONDA_ENV_PREFIX 可针对每台服务器覆盖。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/_launch.sh" train synapse "$@"
