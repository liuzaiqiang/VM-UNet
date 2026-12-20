#!/usr/bin/env bash
# isic18 train：所有公共参数在 _launch.sh 中集中解释；可用环境变量或 CLI 覆盖。
# 作者默认 BATCH_SIZE=32；本工程默认 8（显存适配），可显式 BATCH_SIZE=32 恢复。
# SEED=42 MAX_EPOCHS=300 BASE_LR=0.001 为作者代码默认。
# IMG_SIZE/T_MAX 不设置时按数据集采用作者代码值；Synapse 224/100，ISIC 256/50。
# 最后一轮权重保存开关：0=完全不保存 last.pth；1=所有训练轮次正常结束后，仅保存一次最后一轮模型权重。
# 不影响 best.pth 或 TopN；队列中每个 seed 独立执行本规则。可用外部 SAVE_LAST=0/1 覆盖。
export SAVE_LAST="${SAVE_LAST:-1}"
# loss：作者 val（与最终测试共用）平均 Loss 最小；dice：作者共享 val/test 集全局 Dice 最大（不是独立测试）。
export SELECTION_METRIC="${SELECTION_METRIC:-loss}"
# Best 独立保存门槛（百分数）：Dice 模式须严格超过该值且创历史新高；0 关闭门槛，Loss 模式不受影响。
# 所有轮次未达标时不生成 best.pth；仍记录历史最高值，TopN 和 last.pth 不受影响。
export BEST_DICE_THRESHOLD="${BEST_DICE_THRESHOLD:-75}"
# 固定每个 Epoch 评价一次，不设周期跳过开关；使用作者共享 val/test 集，记录验证 Loss 和 Dice。
# TOP_N_ENABLED 只适用于 Synapse。
# CHECKPOINT 为测试权重绝对路径；必须同时保留同目录 config.json。
# ISIC_ROOT 可覆盖作者预划分目录；默认上四级 data/isic/vmunet/ISIC2018。
# 只读取 train/images、train/masks、val/images、val/masks；不使用 EMCAD target 或独立 test。
# CONDA_BASE / CONDA_ENV_PREFIX 可针对每台服务器覆盖。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/_launch.sh" train isic18 "$@"
