# VM-UNet 安装/训练/测试共用的用户配置。优先级：命令行环境变量 > 此文件 > 自动探测。
# 只需修改本文件顶部，所有脚本一致生效。空字符串表示自动查找，不写死任何用户或服务器路径。
CONDA_BASE="${CONDA_BASE:-/home/mlf/anaconda3}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/home/mlf/anaconda3/envs/vmunet}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-vmunet}"
# 可手动指定 Wheel 文件或目录。空目录默认项目上四级 wheels/vmunet；缺失则下载官方 release。
WHEEL_DIR="${WHEEL_DIR:-}"
#自定义两个 Mamba Wheel 文件
CAUSAL_CONV_WHEEL="${CAUSAL_CONV_WHEEL:-}"
MAMBA_WHEEL="${MAMBA_WHEEL:-}"
# 0=保护未经本脚本创建的已有环境，1=明确允许安装到该已有 Python3.8 环境。
ALLOW_EXISTING_ENV="${ALLOW_EXISTING_ENV:-0}"
# 1=安装后真实 GPU 前向/反向检查；0=仅 CPU 导入检查（无卡节点使用，不能视为 GPU 验收）。
VERIFY_GPU="${VERIFY_GPU:-1}"
# 1=后台安装；0=前台安装。训练脚本不使用此开关。
INSTALL_BACKGROUND="${INSTALL_BACKGROUND:-1}"
# 仅训练/测试：1=使用调用者当前已激活环境；0=正常自动查找并激活 vmunet。
SKIP_CONDA="${SKIP_CONDA:-0}"
