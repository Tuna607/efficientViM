# -*- coding: utf-8 -*-
"""混淆矩阵可视化（报告 图 5-6）：20 超类聚合热图（完整版 vs α 消融）+ 高频细类混淆对。

只读 experiments/runs/*/confusion_matrix.json（已入库产物，不依赖本地 best.pt），
用于区分"整体判别能力不足"与"特定类系统性混淆"两个假设。

统计输出（stdout）同时供报告 5.4 节正文引用，全部现算、禁止手抄。

用法：
    python scripts/plot_confusion.py
    python scripts/plot_confusion.py --dpi 150
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cifar100 import get_class_names  # noqa: E402

FIG_DIR = PROJECT_ROOT / "experiments" / "figures"
RUNS_DIR = PROJECT_ROOT / "experiments" / "runs"
RUN_FULL = "P1_EfficientViM_efficientvim_m1_seed42"
RUN_ALPHA = "P1_EfficientViM_ablation_alpha_none_seed42"

# CIFAR-100 官方 20 超类标准划分（成员为类名表中文名对应英文名）
SUPERCLASSES = {
    "aquatic mammals": ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food containers": ["bottle", "bowl", "can", "cup", "plate"],
    "fruit & vegetables": ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household devices": ["clock", "keyboard", "lamp", "telephone", "television"],
    "furniture": ["bed", "chair", "couch", "table", "wardrobe"],
    "insects": ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large carnivores": ["bear", "leopard", "lion", "tiger", "wolf"],
    "large man-made": ["bridge", "castle", "house", "road", "skyscraper"],
    "large natural": ["cloud", "forest", "mountain", "plain", "sea"],
    "large herbivores": ["camel", "cattle", "chimpanzee", "elephant", "kangaroo"],
    "medium mammals": ["fox", "porcupine", "possum", "raccoon", "skunk"],
    "invertebrates": ["crab", "lobster", "snail", "spider", "worm"],
    "people": ["baby", "boy", "girl", "man", "woman"],
    "reptiles": ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
    "small mammals": ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
    "trees": ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "vehicles 1": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "vehicles 2": ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
}

# 与 make_figures.py 同一套配色
GREEN = "#2E8B57"    # EfficientViM-M1（完整版）
RED = "#B22222"      # 跨超类混淆
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def load_confusion(run_id: str) -> np.ndarray:
    path = RUNS_DIR / run_id / "confusion_matrix.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = np.array(data["counts"], dtype=float)  # counts[true][pred]
    assert counts.shape == (100, 100), f"unexpected shape {counts.shape}"
    return counts


def aggregate_superclass(counts: np.ndarray, name_to_idx: dict) -> np.ndarray:
    """100×100 计数聚合到 20×20 超类，行归一化为比例。"""
    labels = list(SUPERCLASSES)
    row_of = {name: i for i, name in enumerate(labels)}
    k = len(labels)
    agg = np.zeros((k, k), dtype=float)
    for true_name, members in SUPERCLASSES.items():
        for pred_name in labels:
            s = 0.0
            for m in members:
                for p in SUPERCLASSES[pred_name]:
                    s += counts[name_to_idx[m], name_to_idx[p]]
            agg[row_of[true_name], row_of[pred_name]] = s
    return agg / agg.sum(axis=1, keepdims=True)


def draw_heat(ax, mat: np.ndarray, labels):
    im = ax.imshow(mat * 100, cmap="Blues", vmin=0, vmax=100)
    k = len(labels)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticklabels(labels, fontsize=6.5)
    # 只在对角线标注数值，避免 400 格数字过密
    for i in range(k):
        v = mat[i, i] * 100
        ax.annotate(f"{v:.0f}", (i, i), ha="center", va="center",
                    fontsize=5.8, color="white" if v > 55 else "#333333")
    ax.set_xlabel("Predicted superclass", fontsize=9)
    ax.set_ylabel("True superclass", fontsize=9)
    return im


def top_pairs(counts: np.ndarray, n: int = 12):
    pairs = []
    for t in range(100):
        for p in range(100):
            if t != p and counts[t, p] > 0:
                pairs.append((counts[t, p], t, p))
    pairs.sort(key=lambda x: -x[0])
    return pairs[:n]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="混淆矩阵可视化（报告 图 5-6）")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    names = get_class_names()
    name_to_idx = {n: i for i, n in enumerate(names)}
    group_of = {m: g for g, members in SUPERCLASSES.items() for m in members}

    full = load_confusion(RUN_FULL)
    alpha = load_confusion(RUN_ALPHA)
    full_g = aggregate_superclass(full, name_to_idx)
    alpha_g = aggregate_superclass(alpha, name_to_idx)

    # ---- 统计（供报告 5.4 正文引用，全部现算） ----
    total_err = full.sum() - np.trace(full)
    intra_err = sum(full[t, p] for t in range(100) for p in range(100)
                    if t != p and group_of[names[t]] == group_of[names[p]])
    diff = np.abs(full_g - alpha_g)
    print(f"同超类混淆占全部错误比例（Full, seed42）: {intra_err / total_err * 100:.1f}% "
          f"({int(intra_err)}/{int(total_err)} 张)")
    print(f"Full vs α 超类混淆矩阵逐格最大差异: {diff.max() * 100:.1f} pp；"
          f"平均 {diff.mean() * 100:.2f} pp")
    print(f"超类对角线（Full）: "
          f"{ {g: round(v * 100, 0) for g, v in zip(SUPERCLASSES, np.diag(full_g))} }")
    pairs = top_pairs(full)
    print("Top-12 类级混淆对（true → pred, count, 是否同超类）:")
    for c, t, p in pairs:
        same = group_of[names[t]] == group_of[names[p]]
        print(f"  {names[t]} -> {names[p]}: {int(c)} "
              f"[{group_of[names[t]]}, {'intra' if same else 'INTER'}]")

    # ---- 画图：上行 1×2 超类热图，下行 top-12 条形 ----
    fig = plt.figure(figsize=(12.5, 11.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.72])
    ax1 = fig.add_subplot(gs[0, 0])
    im = draw_heat(ax1, full_g, list(SUPERCLASSES))
    ax1.set_title("Full model (hsm): superclass confusion (%)", fontsize=10)
    ax2 = fig.add_subplot(gs[0, 1])
    draw_heat(ax2, alpha_g, list(SUPERCLASSES))
    ax2.set_title("α variant (no HSM): superclass confusion (%)", fontsize=10)
    cbar = fig.colorbar(im, ax=[ax1, ax2], shrink=0.85, pad=0.02)
    cbar.ax.tick_params(labelsize=8)

    ax3 = fig.add_subplot(gs[1, :])
    cnt = [c for c, _, _ in pairs]
    labels_pair = [f"{names[t]}  →  {names[p]}" for _, t, p in pairs]
    ys = np.arange(len(pairs))[::-1]
    colors = [GREEN if group_of[names[t]] == group_of[names[p]] else RED
              for _, t, p in pairs]
    ax3.barh(ys, cnt, height=0.62, color=colors, edgecolor="white")
    ax3.set_yticks(ys)
    ax3.set_yticklabels(labels_pair, fontsize=8.5)
    for y, c in zip(ys, cnt):
        ax3.annotate(f"{int(c)}", (c, y), textcoords="offset points",
                     xytext=(4, 0), va="center", fontsize=8)
    ax3.set_xlabel("Misclassified test images (count), EfficientViM-M1, seed 42")
    ax3.set_xlim(0, max(cnt) * 1.15)
    ax3.set_title("Top-12 class-level confusion pairs "
                  "(green = within the same superclass)", fontsize=10)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig7_confusion_analysis.png"
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[图] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
