"""共享 Best/TopN 选择策略；纯 Python，无 GPU 依赖。"""
import math
from decimal import Decimal

def validate_metric(metric):
    if metric not in ("loss", "dice"):
        raise ValueError("SELECTION_METRIC must be loss or dice")

def valid_value(value, metric):
    validate_metric(metric)
    return value is not None and math.isfinite(value) and value >= 0 and (metric != "dice" or value <= 1)

def better(value, previous, metric):
    """严格比较；同分保留较早轮次，非法数值不允许入榜。"""
    if not valid_value(value, metric):
        return False
    if previous is None:
        return True
    if not valid_value(previous, metric):
        raise ValueError("Invalid previous selection value")
    return value < previous if metric == "loss" else value > previous

def validate_topn(n, threshold, metric):
    validate_metric(metric)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("TOP_N must be a positive integer")
    if threshold is None:
        return
    if not math.isfinite(threshold) or threshold < 0 or (metric == "dice" and threshold > 100):
        raise ValueError("Dice threshold must be in [0,100]; loss threshold must be finite and nonnegative")

def rank_value(entry, metric):
    # 兼容旧 Dice 榜单纯函数调用；新记录明确包含 selection_metric/value。
    if entry.get("selection_metric", metric) != metric:
        raise ValueError("Cannot mix loss and dice leaderboard entries")
    value = entry["selection_value"] if "selection_value" in entry else entry[metric]
    if not valid_value(value, metric):
        raise ValueError("Invalid leaderboard value")
    return value

def admits(value, board, n, threshold, metric="dice"):
    validate_topn(n, threshold, metric)
    if not valid_value(value, metric):
        return False
    if threshold is not None:
        if metric == "dice" and Decimal(str(value))*100 < Decimal(str(threshold)):
            return False
        if metric == "loss" and value > threshold:
            return False
    values = [rank_value(entry, metric) for entry in board]
    if len(values) < n:
        return True
    worst = max(values) if metric == "loss" else min(values)
    return better(value, worst, metric)

def insert(board, entry, n, metric="dice"):
    validate_topn(n, None, metric)
    direction = 1 if metric == "loss" else -1
    rows = sorted([*board, entry], key=lambda x: (direction*rank_value(x, metric), x["epoch"]))
    return rows[:n], rows[n:]

def selection_split(dataset, metric):
    validate_metric(metric)
    if dataset == "synapse":
        return "train" if metric == "loss" else "test_vol"
    if dataset in ("isic17", "isic18"):
        return "val"
    raise ValueError("Unknown dataset")

def selection_value(dataset, metric, train_loss, val):
    split = selection_split(dataset, metric)
    if split == "train":
        value = train_loss
    elif metric == "loss":
        value = val["loss"]
    elif dataset == "synapse":
        value = val["dice"]
    else:
        # 作者 ISIC 指标：缩放空间全局混淆矩阵 Dice，而非逐图宏平均。
        value = val["author_global_dice"]
    if not valid_value(value, metric):
        raise ValueError(f"Invalid {metric} selection value: {value}")
    return value

def topn_checkpoint_name(epoch, dice, hd95):
    """TopN filenames contain actual Dice (%) and HD95, independent of ranking mode."""
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError("Invalid checkpoint epoch")
    if not valid_value(dice, "dice") or hd95 is None or not math.isfinite(hd95) or hd95 < 0:
        raise ValueError("Invalid checkpoint Dice or HD95")
    return f"epoch_{epoch:03d}_dice_{dice*100:.2f}_hd95_{hd95:.2f}.pth"


SYNAPSE_ORGAN_SHORT = ("Aorta","GB","KL","KR","Liver","PC","SP","SM")

def evaluated_checkpoint_name(epoch, full, prefix="epoch", smoke=False):
    if not smoke and full["cases"] != 12:
        raise ValueError("Expected all 12 Synapse test cases")
    values = full["organ_dice"]
    if len(values) != 8 or not all(valid_value(v, "dice") for v in values):
        raise ValueError("Expected eight valid foreground Dice values")
    base = topn_checkpoint_name(epoch, full["dice"], full["hd95"])[:-4]
    if prefix != "epoch":
        base = prefix + "_" + base
    return base + "_" + "_".join(f"{n}{v*100:.2f}" for n,v in zip(SYNAPSE_ORGAN_SHORT,values)) + ".pth"
