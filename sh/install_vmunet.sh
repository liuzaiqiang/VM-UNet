#!/usr/bin/env bash
# ================= 用户配置：环境变量优先，也可直接编辑 sh/env_config.sh =================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd -P)"
cd "$PROJECT_DIR"
source "$SCRIPT_DIR/env_config.sh"
source "$SCRIPT_DIR/_conda_env.sh"
# 固定原作者核心依赖；补充兼容约束见 requirements_vmunet.txt。
# 默认自动探测 Conda；不安装到 base，不修改未经授权的已有环境。
vmunet_resolve_conda
for value in "$ALLOW_EXISTING_ENV" "$VERIFY_GPU" "$INSTALL_BACKGROUND"; do
  [[ "$value" == 0 || "$value" == 1 ]] || { vmunet_die "Boolean configuration must be 0 or 1"; exit 2; }
done
WHEEL_DIR="$(realpath -m -- "${WHEEL_DIR:-$PROJECT_DIR/../../../../wheels/vmunet}")"
CAUSAL_NAME='causal_conv1d-1.0.0+cu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl'
MAMBA_NAME='mamba_ssm-1.0.1+cu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl'
CAUSAL_URL='https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.0.0/causal_conv1d-1.0.0%2Bcu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl'
MAMBA_URL='https://github.com/state-spaces/mamba/releases/download/v1.0.1/mamba_ssm-1.0.1%2Bcu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl'
choose_wheel() {
  local override="$1" name="$2" url="$3" file=""
  if [[ -n "$override" ]]; then
    file="$(realpath -m -- "$override")"
    [[ -f "$file" && "$(basename "$file")" == "$name" ]] || { vmunet_die "Expected exact wheel $name; got $file"; return 1; }
    printf '%s\n' "$file"
  elif [[ -f "$WHEEL_DIR/$name" ]]; then printf '%s\n' "$WHEEL_DIR/$name"
  else printf '%s\n' "$url"
  fi
}
CAUSAL_SOURCE="$(choose_wheel "$CAUSAL_CONV_WHEEL" "$CAUSAL_NAME" "$CAUSAL_URL")"
MAMBA_SOURCE="$(choose_wheel "$MAMBA_WHEEL" "$MAMBA_NAME" "$MAMBA_URL")"
export WHEEL_DIR CAUSAL_CONV_WHEEL MAMBA_WHEEL ALLOW_EXISTING_ENV VERIFY_GPU INSTALL_BACKGROUND
mkdir -p logs
if [[ "${INSTALL_CHILD:-0}" != 1 && "$INSTALL_BACKGROUND" == 1 ]]; then
  log="$PROJECT_DIR/logs/install_vmunet_$(date +%Y%m%d_%H%M%S)_$$.log"
  INSTALL_CHILD=1 INSTALL_LOG="$log" nohup bash "$SCRIPT_DIR/install_vmunet.sh" >"$log" 2>&1 </dev/null &
  echo "$!" >"${log%.log}.pid"
  printf 'PID=%s LOG=%s\n' "$!" "$log"
  exit 0
fi
if [[ -z "${INSTALL_LOG:-}" ]]; then
  INSTALL_LOG="$PROJECT_DIR/logs/install_vmunet_$(date +%Y%m%d_%H%M%S)_$$.log"
  exec > >(tee -a "$INSTALL_LOG") 2>&1
  echo "$$" >"${INSTALL_LOG%.log}.pid"
fi
trap 'rc=$?; printf "[INSTALL] exit=%s at %s\n" "$rc" "$(date -Is)"; exit "$rc"' EXIT
echo "[INSTALL] $(date -Is) BASE=$CONDA_BASE PREFIX=$CONDA_ENV_PREFIX VERIFY_GPU=$VERIFY_GPU"
echo "[WHEEL] $CAUSAL_SOURCE"
echo "[WHEEL] $MAMBA_SOURCE"
[[ "$(uname -m)" == x86_64 && "$(uname -s)" == Linux ]] || { vmunet_die "Official wheels require Linux x86_64"; exit 2; }
mkdir -p "$(dirname "$CONDA_ENV_PREFIX")"
# Prevent simultaneous installs into the same environment.
if command -v flock >/dev/null 2>&1; then
  exec 9>"$CONDA_ENV_PREFIX.vmunet-install.lock"
  flock -n 9 || { vmunet_die "Another installation is using this prefix"; exit 2; }
fi
marker="$CONDA_ENV_PREFIX/conda-meta/vmunet-installer-managed"
if [[ -d "$CONDA_ENV_PREFIX/conda-meta" ]]; then
  [[ -f "$marker" || "$ALLOW_EXISTING_ENV" == 1 ]] || { vmunet_die "Existing unmanaged environment protected. Choose a new prefix or explicitly set ALLOW_EXISTING_ENV=1."; exit 2; }
else
  [[ ! -e "$CONDA_ENV_PREFIX" ]] || { vmunet_die "Target exists but is not a Conda environment: $CONDA_ENV_PREFIX"; exit 2; }
  "$CONDA_BASE/bin/conda" create -y -p "$CONDA_ENV_PREFIX" python=3.8 pip
  touch "$marker"
fi
vmunet_activate_conda
python -c 'import sys; assert sys.version_info[:2]==(3,8), "Python 3.8 required for cp38 wheels"'
python -m pip install 'pip<25.1' 'setuptools<70' wheel
# Explicit CUDA 11.7 build rather than accepting any torch==1.13.0 variant.
python -m pip install --index-url https://download.pytorch.org/whl/cu117 --extra-index-url https://pypi.org/simple 'torch==1.13.0+cu117' 'torchvision==0.14.0+cu117' 'torchaudio==0.13.0'
python -c 'import torch; assert torch.__version__=="1.13.0+cu117"; assert torch.version.cuda=="11.7"; assert not torch._C._GLIBCXX_USE_CXX11_ABI'
# Install and constrain transitive dependencies before installing the binary wheels.
python -m pip install -r "$PROJECT_DIR/requirements_vmunet.txt"
# Exact local files or verified official release assets; no source-build fallback.
python -m pip install --no-deps "$CAUSAL_SOURCE" "$MAMBA_SOURCE"
python -m pip check
python -u "$SCRIPT_DIR/verify_vmunet_env.py" --gpu "$VERIFY_GPU"
python -m pip freeze >"${INSTALL_LOG%.log}.freeze.txt"
echo "[INSTALL] SUCCESS; environment=$CONDA_ENV_PREFIX; GPU verification=$VERIFY_GPU"
