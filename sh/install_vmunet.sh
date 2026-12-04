#!/usr/bin/env bash
# 原作者环境：Python3.8、Torch1.13/CUDA11.7、Mamba1.0.1。3090Ti 兼容性需实机确认。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs
if [[ "${INSTALL_CHILD:-0}" != 1 ]]; then
  log="logs/install_vmunet_$(date +%Y%m%d_%H%M%S)_$$.log"
  INSTALL_CHILD=1 nohup bash "$0" >"$log" 2>&1 </dev/null &
  echo "$!" >"${log%.log}.pid"; echo "PID=$! LOG=$log"; exit 0
fi
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-/home/mlf/anaconda3/envs/vmunet}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
# 创建独立环境，不覆盖 EMCAD。
if [[ ! -d "$CONDA_ENV_PREFIX/conda-meta" ]]; then conda create -y -p "$CONDA_ENV_PREFIX" python=3.8; fi
conda activate "$CONDA_ENV_PREFIX"
python -m pip install torch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install packaging timm==0.4.12 pytest chardet yacs termcolor submitit tensorboardX triton==2.0.0 scikit-learn matplotlib thop h5py SimpleITK scikit-image medpy ml-collections segmentation-mask-overlay==0.3.4 einops
# 官方提供的 wheel 可用绝对路径覆盖；否则 pip 尝试安装对应版本，失败立即退出。
python -m pip install "${CAUSAL_CONV_WHEEL:-causal_conv1d==1.0.0}" "${MAMBA_WHEEL:-mamba_ssm==1.0.1}"
python -c 'import torch, mamba_ssm, causal_conv1d; print(torch.__version__,torch.version.cuda,torch.cuda.is_available())'
