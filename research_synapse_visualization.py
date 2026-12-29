"""Synapse 论文可视化：严格复用指定 EMCAD 分支的 PNG 导出协议。

可独立从已保存的病例 NPZ 重新绘图，无须加载模型、CUDA 或重新测试。
"""
import argparse
import gc
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt

# 与 EMCAD test_synapse.py 中的 1..8 标签顺序一致；0 是背景。
CLASSES = ["aorta", "gallbladder", "left kidney", "right kidney",
           "liver", "pancreas", "spleen", "stomach"]
# EMCAD utils/utils.py 先选取八种颜色，再按 CSS4 名称排序构造字典。
# 不能直接按照原始 my_colors 列表的排列顺序分配颜色。
COLOR_NAMES = sorted(["red", "darkorange", "yellow", "forestgreen",
                      "blue", "purple", "magenta", "cyan"])
EMCAD_CMAP = {k: colors.CSS4_COLORS[k] for k in COLOR_NAMES}


def save_emcad_slice(output, case, index, image, gt, pred):
    """与 EMCAD 使用同一颜色字典、类别顺序、透明度、DPI 和文件名。"""
    from segmentation_mask_overlay import overlay_masks

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for kind, labels in (("gt", gt), ("pred", pred)):
        if image.ndim != 2 or labels.shape != image.shape:
            raise ValueError(f"Invalid Synapse slice shape: {case}/{index}/{kind}")
        # 只叠加前景 1..8；背景 0 不染色，保留原始 CT。
        masks = [labels == c for c in range(1, 9)]
        # Keep the original renderer on compatible installations. Newer
        # releases changed both the mask layout and the blending contract.
        from inspect import signature
        prior = set(plt.get_fignums())
        fig = None
        try:
            if "mask_alpha" in signature(overlay_masks).parameters:
                fig = overlay_masks(image, masks, labels=CLASSES,
                                    colors=EMCAD_CMAP.copy(), mask_alpha=0.5)
            else:
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.imshow(image, cmap="gray", interpolation="nearest")
                rgba = np.zeros((*image.shape, 4), dtype=np.float32)
                for mask, color in zip(masks, EMCAD_CMAP.values()):
                    rgba[mask] = colors.to_rgba(color, alpha=.5)
                ax.imshow(rgba, interpolation="nearest")
                ax.set_axis_off()
            fig.savefig(output / f"{case}_{index}_{kind}.png",
                        bbox_inches="tight", dpi=300)
        finally:
            try:
                if fig is not None:
                    fig.clear()
            finally:
                if fig is not None:
                    plt.close(fig)
                for number in set(plt.get_fignums()) - prior:
                    plt.close(number)
        del fig, masks


def check_synapse_png():
    """Exercise the real renderer before any expensive volume inference."""
    from tempfile import TemporaryDirectory
    image = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    labels = np.arange(64, dtype=np.uint8).reshape(8, 8) % 9
    try:
        with TemporaryDirectory() as directory:
            save_emcad_slice(directory, "preflight", 0, image, labels, labels)
            for kind in ("gt", "pred"):
                if not (Path(directory) / f"preflight_0_{kind}.png").is_file():
                    raise RuntimeError("Expected PNG was not created")
    except Exception as exc:
        raise RuntimeError("Synapse PNG preflight failed; verify segmentation-mask-overlay and Matplotlib in the selected environment, or explicitly use SAVE_PNG=0") from exc


def main():
    parser = argparse.ArgumentParser(description="从 Synapse 病例 NPZ 重绘 EMCAD 风格叠加图（CPU）")
    parser.add_argument("source", type=Path, help="病例 .npz 或包含病例 .npz 的 predictions 目录")
    parser.add_argument("--output", type=Path, help="输出目录；默认另建 emcad_overlays，不覆盖旧结果")
    parser.add_argument("--slice-index", type=int, nargs="+", help="可选：仅重绘指定零基切片编号")
    args = parser.parse_args()
    source = args.source.resolve()
    files = sorted(source.glob("*.npz")) if source.is_dir() else [source]
    if not files or any(not f.is_file() or f.suffix != ".npz" for f in files):
        parser.error("未找到病例 NPZ 文件")
    output = args.output or (source if source.is_dir() else source.parent) / "emcad_overlays"
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            image, gt, pred = (data[k] for k in ("image", "gt", "pred"))
        if image.ndim != 3 or image.shape != gt.shape or image.shape != pred.shape:
            raise ValueError(f"不是有效的 Synapse 三维病例: {path}")
        indices = args.slice_index if args.slice_index is not None else range(len(gt))
        for count,index in enumerate(indices,1):
            if not 0 <= index < len(gt):
                raise ValueError(f"切片越界: {path.name} index={index}, depth={len(gt)}")
            save_emcad_slice(output, path.stem, index, image[index], gt[index], pred[index])
            if count % 25 == 0:
                gc.collect()
        del image, gt, pred
        gc.collect()
        print(f"[VIS] {path.stem} -> {output}", flush=True)


if __name__ == "__main__":
    main()
