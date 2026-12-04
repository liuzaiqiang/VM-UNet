"""公共资产默认路径：与 EMCAD 的 PROJECT_ROOT/SHARED_ROOT 约定一致。"""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DATA_ROOT = Path(os.environ.get("DATA_ROOT") or SHARED_ROOT / "data").expanduser().resolve()
PRETRAINED_WEIGHT = Path(os.environ.get("PRETRAINED_WEIGHT") or SHARED_ROOT / "pretrained_pth" / "vmamba" / "vmamba_small_e238_ema.pth").expanduser().resolve()
