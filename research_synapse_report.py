"""Synapse report formatting and macro means; no GPU/NumPy dependencies."""
from math import fsum

METRICS = ("dice", "hd95", "iou", "assd_grid")


def metric_means(rows):
    """Average each metric independently, retaining zero and excluding only None."""
    result = {}
    for key in METRICS:
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = fsum(values) / len(values) if values else None
    for key in ('TP', 'TN', 'FP', 'FN'):
        if rows and all(key in row for row in rows):
            result[key] = sum(int(row[key]) for row in rows)
    return result


def format_metrics(row):
    """Use original unrounded values for aggregation, round only display."""
    def value(key):
        v = row[key]
        return "N/A" if v is None else f"{v:.6f}"

    def percent(key):
        v = row[key]
        return "N/A" if v is None else f"{100*v:.4f}%"

    return (f"dice={value('dice')} dice_percent={percent('dice')} "
            f"hd95_grid={value('hd95')} iou={value('iou')} "
            f"iou_percent={percent('iou')} assd_grid={value('assd_grid')}") + ''.join(
                f" {key}={row[key]}" for key in ('TP', 'TN', 'FP', 'FN') if key in row)
