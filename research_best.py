"""Independent Best checkpoint Dice gate (no TopN dependencies)."""
import math
from decimal import Decimal


def validate_best_dice_threshold(threshold):
    """Validate a percentage in [0, 100]; zero disables the gate."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("BEST_DICE_THRESHOLD must be a finite percentage in [0,100]")


def best_dice_eligible(value, mode, threshold):
    """Apply only to Best saving, after the historical record improves."""
    validate_best_dice_threshold(threshold)
    if mode == "loss":
        return True
    if mode != "dice":
        raise ValueError("Unknown Best selection metric")
    if value is None or not math.isfinite(value) or not 0 <= value <= 1:
        return False
    # Compare unrounded Dice with a percentage threshold. Exact equality fails.
    return threshold == 0 or Decimal(str(value)) * 100 > Decimal(str(threshold))
