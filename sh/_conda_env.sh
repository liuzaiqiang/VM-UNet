# 由安装、训练、测试共同调用。此文件只定义函数，不主动修改环境。
vmunet_die() { printf '[ERROR] %s\n' "$*" >&2; return 1; }

vmunet_resolve_conda() {
  local candidate="" found="" exe=""
  if [[ -n "$CONDA_BASE" ]]; then
    candidate="$CONDA_BASE"
    [[ -x "$candidate/bin/conda" && -f "$candidate/etc/profile.d/conda.sh" ]] || { vmunet_die "Invalid CONDA_BASE: $candidate"; return 1; }
  else
    if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
      found="$("$CONDA_EXE" info --base 2>/dev/null)" || found=""
      if [[ -x "$found/bin/conda" && -f "$found/etc/profile.d/conda.sh" ]]; then candidate="$found"; fi
    fi
    if [[ -z "$candidate" ]] && command -v conda >/dev/null 2>&1; then
      found="$(conda info --base 2>/dev/null)" || found=""
      if [[ -x "$found/bin/conda" && -f "$found/etc/profile.d/conda.sh" ]]; then candidate="$found"; fi
    fi
    if [[ -z "$candidate" ]]; then
      for found in "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3" "$HOME/mambaforge" "/opt/conda" "/opt/anaconda3" "/opt/miniconda3" "/usr/local/anaconda3" "/usr/local/miniconda3" "/root/anaconda3" "/root/miniconda3"; do
        if [[ -x "$found/bin/conda" && -f "$found/etc/profile.d/conda.sh" ]]; then candidate="$found"; break; fi
      done
    fi
    [[ -n "$candidate" ]] || { vmunet_die "Conda not found. Set CONDA_BASE in sh/env_config.sh or the command line."; return 1; }
  fi
  CONDA_BASE="$(cd "$candidate" && pwd -P)" || return 1
  [[ "$CONDA_ENV_NAME" =~ ^[a-zA-Z0-9_.-]+$ && "$CONDA_ENV_NAME" != "." && "$CONDA_ENV_NAME" != ".." && "$CONDA_ENV_NAME" != "base" ]] || { vmunet_die "Invalid CONDA_ENV_NAME: $CONDA_ENV_NAME"; return 1; }
  CONDA_ENV_PREFIX="$(realpath -m -- "${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/$CONDA_ENV_NAME}")" || return 1
  # Never install into base itself, an ancestor, or the internal base package/bin directories.
  if [[ "$CONDA_ENV_PREFIX" == "$CONDA_BASE" || "$CONDA_BASE/" == "$CONDA_ENV_PREFIX/"* || "$CONDA_ENV_PREFIX" == "$CONDA_BASE/bin"* || "$CONDA_ENV_PREFIX" == "$CONDA_BASE/pkgs"* ]]; then
    vmunet_die "Unsafe environment prefix: $CONDA_ENV_PREFIX"; return 1
  fi
  export CONDA_BASE CONDA_ENV_PREFIX CONDA_ENV_NAME
  printf '[CONDA] BASE=%s\n[CONDA] ENV_PREFIX=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX"
}

vmunet_activate_conda() {
  [[ -d "$CONDA_ENV_PREFIX/conda-meta" ]] || { vmunet_die "Environment missing: $CONDA_ENV_PREFIX; run sh/install_vmunet.sh first"; return 1; }
  # Older conda activation hooks can reference undefined variables. Restore nounset after activation.
  local rc=0
  set +u
  source "$CONDA_BASE/etc/profile.d/conda.sh" || rc=$?
  if (( rc == 0 )); then conda activate "$CONDA_ENV_PREFIX" || rc=$?; fi
  set -u
  (( rc == 0 )) || return "$rc"
  [[ "$(realpath -m -- "${CONDA_PREFIX:-/nonexistent}")" == "$CONDA_ENV_PREFIX" ]] || { vmunet_die "Conda activated wrong prefix: ${CONDA_PREFIX:-unset}"; return 1; }
}
