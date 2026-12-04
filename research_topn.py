"""Synapse 监控榜：采用作者 Dice 口径，规则与指定 EMCAD 分支一致。"""
import math
from decimal import Decimal

def admits(dice, board, n, threshold):
    if n < 1 or not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("TOP_N must be >=1; TOP_N_THRESHOLD must be in [0,100]")
    return (math.isfinite(dice) and Decimal(str(dice))*100 >= Decimal(str(threshold))
            and (len(board) < n or dice > min(x["dice"] for x in board)))

def insert(board, entry, n):
    rows = sorted([*board, entry], key=lambda x: (-x["dice"], x["epoch"]))
    return rows[:n], rows[n:]
