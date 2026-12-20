#!/usr/bin/env bash
# isic18 test：所有公共参数在 _launch.sh 中集中解释；可用环境变量或 CLI 覆盖。
# 作者默认 BATCH_SIZE=32；本工程默认 8（显存适配），可显式 BATCH_SIZE=32 恢复。
# SEED=42 MAX_EPOCHS=300 BASE_LR=0.001 为作者代码默认。
# IMG_SIZE/T_MAX 不设置时按数据集采用作者代码值；Synapse 224/100，ISIC 256/50。
# SAVE_LAST=0 不写 last.pth；1 写最后一轮权重。TOP_N_ENABLED 只适用于 Synapse。
# CHECKPOINT 为测试权重绝对路径；必须同时保留同目录 config.json。
# ISIC_ROOT 可覆盖作者预划分目录；默认上四级 data/isic/vmunet/ISIC2018。
# 只读取 train/images、train/masks、val/images、val/masks；不使用 EMCAD target 或独立 test。
# CONDA_BASE / CONDA_ENV_PREFIX 可针对每台服务器覆盖。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/_launch.sh" test isic18 "$@"
