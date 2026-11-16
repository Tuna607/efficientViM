# -*- coding: utf-8 -*-
"""把 experiments/runs/ 的产物画成报告用图表（全部英文标注，避免跨机器中文字体缺失）。

图（experiments/figures/）：
    fig1_training_curves.png   训练曲线：train/val 的 loss 与 top-1，3 模型 × 3 种子均值±极差带
    fig2_accuracy_vs_params.png 准确率—参数量散点（5 个条件，误差条 = 种子标准差）
    fig3_ablation.png          HSM 消融：4 条件均值±标准差 + 逐种子散点 + Δ 标注
    fig4_per_class.png         逐类准确率：3 模型热图 + EfficientViM 最差 15 类条形图
    fig5_efficiency.png        效率：参数量 / FLOPs / 每 epoch 训练时长 / 准确率-成本
    fig6_overfitting.png       过拟合诊断：final train top-1 vs test top-1（增强配方局限）

所有图只读 experiments/runs/ 与 experiments/summary/efficiency_params_flops.json，
不重训、不改原始产物；缺失数据（如 FLOPs 未统计）自动跳过对应面板。

用法：
    python scripts/make_figures.py
    python scripts/make_figures.py --only fig1 fig3
    python scripts/make_figures.py --dpi 200
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))            # 让 `import src.*` 生效（取类别名用）
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))  # 复用 summarize_results 的读取逻辑

from summarize_results import (  # noqa: E402
    DEFAULT_OUT_DIR, DEFAULT_RUNS_DIR, aggregate, build_group_table,
    find_main_efficientvim, load_runs, attach_flops,
)

FIG_DIR = PROJECT_ROOT / "experiments" / "figures"

# 统一配色（同一模型在所有图里同色，便于横向阅读）
COLORS = {
    "ResNet-18": "#3B6FB6",
    "MobileNetV3-Small": "#E08A3C",
    "EfficientViM-M1": "#2E8B57",
    "EfficientViM-M1 (hsm)": "#2E8B57",
    "EfficientViM-M1 (α: no HSM)": "#7B68A6",
    "EfficientViM-M1 (β: uniform state)": "#B5476B",
}
MAIN_ORDER = ["ResNet-18", "EfficientViM-M1", "MobileNetV3-Small"]
ABL_ORDER = ["EfficientViM-M1", "EfficientViM-M1 (α: no HSM)", "EfficientViM-M1 (β: uniform state)"]

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.autolayout": False,
})


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def read_log(run: dict) -> Dict[str, np.ndarray]:
    """读单个 run 的 log.csv → 各列 ndarray。"""
    rows = []
    with (run["run_dir"] / "log.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def seed_band(runs: List[dict], field: str) -> tuple:
    """把同组多个种子的曲线对齐到相同 epoch 数，返回 (epochs, mean, lo, hi)。"""
    curves = []
    for r in runs:
        log = read_log(r)
        curves.append(log[field])
    n = min(len(c) for c in curves)
    mat = np.vstack([c[:n] for c in curves])
    epochs = np.arange(1, n + 1)
    return epochs, mat.mean(axis=0), mat.min(axis=0), mat.max(axis=0)


def flops_table(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {row["key"]: row for row in data.get("models", [])}


def class_names() -> Optional[List[str]]:
    try:
        from src.data.cifar100 import get_class_names
        return get_class_names()
    except Exception:
        return None


def save(fig, name: str, dpi: int) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[图] {out}")


def _runs_of(runs: List[dict], display: str) -> List[dict]:
    return [r for r in runs if r["display"] == display]


# ---------------------------------------------------------------------------
# 图 1：训练曲线
# ---------------------------------------------------------------------------

def fig_training_curves(runs: List[dict], dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    panels = [("train_loss", "Training loss", axes[0][0], "loss"),
              ("val_loss", "Validation loss", axes[0][1], "loss"),
              ("train_top1", "Training top-1 (%)", axes[1][0], "%"),
              ("val_top1", "Validation top-1 (%)", axes[1][1], "%")]
    for field, title, ax, unit in panels:
        for display in MAIN_ORDER:
            items = _runs_of(runs, display)
            if not items:
                continue
            ep, mu, lo, hi = seed_band(items, field)
            scale = 100.0 if unit == "%" else 1.0
            color = COLORS[display]
            ax.plot(ep, mu * scale, color=color, lw=1.8, label=display)
            ax.fill_between(ep, lo * scale, hi * scale, color=color, alpha=0.18, lw=0)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        if unit == "%":
            ax.set_ylim(0, 100)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle("Training dynamics on CIFAR-100 @ 64×64 "
                 "(mean of 3 seeds; band = min–max across seeds)", fontsize=11)
    save(fig, "fig1_training_curves.png", dpi)


# ---------------------------------------------------------------------------
# 图 2：准确率—参数量散点
# ---------------------------------------------------------------------------

def fig_accuracy_vs_params(runs: List[dict], flops: Dict[str, dict], dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.4), constrained_layout=True)
    # 每个条件的标注偏移（点太近，逐个手工避让）
    offsets = {
        "ResNet-18": (9, 5, "left"),
        "MobileNetV3-Small": (9, -3, "left"),
        "EfficientViM-M1": (-9, -14, "right"),
        "EfficientViM-M1 (α: no HSM)": (9, 5, "left"),
        "EfficientViM-M1 (β: uniform state)": (9, 9, "left"),
    }
    all_rows = build_group_table(runs, "main") + build_group_table(runs, "ablation")
    for row in all_rows:
        display = row["display"]
        color = COLORS.get(display, "#666666")
        is_main = display in MAIN_ORDER
        marker = "o" if is_main else "^"
        ax.errorbar(row["params_M"], row["top1_mean"] * 100,
                    yerr=row["top1_std"] * 100, fmt=marker, ms=9, color=color,
                    capsize=4, lw=1.4, mec="white", mew=1.0,
                    label=f"{display} ({row['epochs']} ep)")
        dx, dy, ha = offsets.get(display, (8, 6, "left"))
        ax.annotate(display.replace("EfficientViM-M1", "EffViM-M1"),
                    (row["params_M"], row["top1_mean"] * 100),
                    textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=8.5, color=color)
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("Test top-1 (%)")
    ax.set_title("Accuracy vs. parameter budget (CIFAR-100, 64×64, 3 seeds)")
    ax.set_xlim(0.8, 12.6)
    ax.set_ylim(44.5, 56.2)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig2_accuracy_vs_params.png", dpi)


# ---------------------------------------------------------------------------
# 图 3：消融
# ---------------------------------------------------------------------------

def fig_ablation(runs: List[dict], dpi: int) -> None:
    rows = build_group_table(runs, "main") + build_group_table(runs, "ablation")
    base = find_main_efficientvim(rows)
    order = [base] + [r for r in rows if r["group"] == "ablation"]
    labels = ["Full\n(hsm, 49/25/9)", "α: no HSM", "β: uniform state\n(9/9/9)"]
    labels = labels[:len(order)]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    xs = np.arange(len(order))
    means = [r["top1_mean"] * 100 for r in order]
    stds = [r["top1_std"] * 100 for r in order]
    bars = ax.bar(xs, means, yerr=stds, capsize=5, width=0.55,
                  color=[COLORS.get(r["display"], "#888") for r in order],
                  edgecolor="white", lw=1.2, error_kw={"lw": 1.2})
    rng = np.random.default_rng(0)
    for i, r in enumerate(order):
        seeds = list(r["per_seed_top1"].items())
        ax.scatter(np.full(len(seeds), xs[i]) + rng.uniform(-0.09, 0.09, len(seeds)),
                   [v * 100 for _, v in seeds], s=22, color="#333333",
                   alpha=0.75, zorder=3, lw=0)
    for i, r in enumerate(order):
        if i == 0:
            continue
        delta = (r["top1_mean"] - order[0]["top1_mean"]) * 100
        ax.annotate(f"{delta:+.2f} pp", (xs[i], means[i] + stds[i] + 0.35),
                    ha="center", fontsize=9.5, fontweight="bold",
                    color="#B22222" if delta > 0 else "#333333")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Test top-1 (%)")
    ax.set_ylim(46, 56)
    ax.axhline(means[0], color="#444444", ls="--", lw=1.0, alpha=0.7,
               label="Full-model reference")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("HSM ablation (mean ± std over 3 seeds; dots = seeds)")

    ax = axes[1]
    params = [r["params_M"] for r in order]
    ax.bar(xs, params, width=0.55,
           color=[COLORS.get(r["display"], "#888") for r in order],
           edgecolor="white", lw=1.2)
    for i, r in enumerate(order):
        ax.annotate(f"{params[i]:.2f}M", (xs[i], params[i] + 0.06), ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Parameters (M)")
    ax.set_ylim(0, 6.8)
    ax.set_title("Parameter budget of each variant")
    fig.suptitle("Negative result: removing HSM improves accuracy at 64×64", fontsize=11)
    save(fig, "fig3_ablation.png", dpi)


# ---------------------------------------------------------------------------
# 图 4：逐类准确率
# ---------------------------------------------------------------------------

def fig_per_class(runs: List[dict], dpi: int) -> None:
    names = class_names()
    per_model: Dict[str, np.ndarray] = {}
    for display in MAIN_ORDER:
        items = _runs_of(runs, display)
        if not items:
            continue
        mats = []
        for r in items:
            met = json.loads((r["run_dir"] / "metrics_test.json").read_text(encoding="utf-8"))
            pca = met["per_class_accuracy"]
            mats.append(np.array([pca[str(i)] for i in range(100)], dtype=float))
        per_model[display] = np.vstack(mats).mean(axis=0)

    if not per_model:
        print("[跳过] 无 per_class_accuracy 数据")
        return

    eff = per_model.get("EfficientViM-M1", list(per_model.values())[0])
    order = np.argsort(eff)                      # 按 EfficientViM 由差到好排序
    labels = ([names[i] for i in order] if names else [str(i) for i in order])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4),
                             gridspec_kw={"width_ratios": [1, 1]})

    # 左：3 模型逐类准确率曲线（按 EfficientViM 排序）
    ax = axes[0]
    for display, acc in per_model.items():
        ax.plot(np.arange(100), acc[order] * 100, lw=1.2, color=COLORS[display], label=display)
    ax.set_xlabel("Classes (sorted by EfficientViM-M1 accuracy, hardest → easiest)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Per-class accuracy over 100 CIFAR-100 classes")

    # 右：EfficientViM 最差 15 类，三模型对比
    ax = axes[1]
    worst = order[:15]
    xs = np.arange(len(worst))
    width = 0.8 / max(len(per_model), 1)
    for k, (display, acc) in enumerate(per_model.items()):
        ax.bar(xs + (k - (len(per_model) - 1) / 2) * width, acc[worst] * 100,
               width=width, color=COLORS[display], label=display, edgecolor="white", lw=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([labels[i] for i in range(len(worst))], rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("15 hardest classes for EfficientViM-M1")
    ax.legend(fontsize=8)
    save(fig, "fig4_per_class.png", dpi)


# ---------------------------------------------------------------------------
# 图 5：效率
# ---------------------------------------------------------------------------

def _short(label: str) -> str:
    return (label.replace("MobileNetV3-Small", "MobileNetV3-S")
                 .replace("EfficientViM-M1 (hsm)", "EffViM-M1")
                 .replace("EfficientViM-M1", "EffViM-M1")
                 .replace("(β: uniform state)", "(β)").replace("(α: no HSM)", "(α)"))


def fig_efficiency(runs: List[dict], flops: Dict[str, dict], dpi: int) -> None:
    """2×2：参数量 / FLOPs / batch-1 延迟 / 吞吐（后两者为 CPU 实测，见标题口径）。"""
    rows = build_group_table(runs, "main") + build_group_table(runs, "ablation")
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), constrained_layout=True)

    def bar_panel(ax, labels, vals, title, fmt="{:.2f}", ylabel=""):
        ax.bar(np.arange(len(vals)), vals, width=0.55,
               color=[COLORS.get(l, "#888") for l in labels], edgecolor="white", lw=1.2)
        for i, v in enumerate(vals):
            ax.annotate(fmt.format(v), (i, v), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8.5)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels([_short(l) for l in labels], rotation=18, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)

    labels = [r["display"] for r in rows]
    bar_panel(axes[0][0], labels, [r["params_M"] for r in rows],
              "Parameters (M)  — device-independent", ylabel="M")
    flops_vals = []
    for r in rows:
        f = flops.get(f"{r['family']}:{r['hsm_mode']}") or flops.get(f"{r['family']}:-")
        flops_vals.append(f["flops_M"] if f else np.nan)
    bar_panel(axes[0][1], labels, flops_vals,
              "FLOPs (M) @ 64×64, 2×MAC convention", fmt="{:.1f}", ylabel="MFLOPs")

    lat = _load_latency(FIG_DIR.parent / "summary" / "efficiency_latency.csv")
    if lat:
        for ax, bs, title, fmt, ylab in (
                (axes[1][0], 1, "batch-1 latency (ms) — CPU, 4 threads", "{:.2f}", "ms"),
                (axes[1][1], 64, "Throughput @ batch 64 (img/s) — CPU, 4 threads", "{:.0f}", "img/s")):
            picks = [r for r in lat if r["batch_size"] == bs]
            if not picks:
                ax.set_visible(False)
                continue
            key = "latency_ms_median" if bs == 1 else "throughput_img_s"
            bar_panel(ax, [p["display"] for p in picks], [p[key] for p in picks],
                      title, fmt=fmt, ylabel=ylab)
    else:
        for ax in axes[1]:
            ax.set_visible(False)
    fig.suptitle("Efficiency summary: params/FLOPs are device-independent; "
                 "latency & throughput are measured on CPU (relative comparison only)", fontsize=10)
    save(fig, "fig5_efficiency.png", dpi)


def _load_latency(path: Path) -> List[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["batch_size"] = int(r["batch_size"])
            for k in ("latency_ms_median", "latency_ms_mean", "latency_ms_std", "throughput_img_s"):
                r[k] = float(r[k])
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# 图 6：过拟合诊断
# ---------------------------------------------------------------------------

def fig_overfitting(runs: List[dict], dpi: int) -> None:
    rows = build_group_table(runs, "main")
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    xs = np.arange(len(rows))
    mean_tr = []
    for r in rows:
        vals = [x["final_train_top1"] * 100 for x in r["runs"] if x["final_train_top1"]]
        mean_tr.append(np.mean(vals) if vals else np.nan)
    te = [r["top1_mean"] * 100 for r in rows]
    te_std = [r["top1_std"] * 100 for r in rows]
    w = 0.36
    ax.bar(xs - w / 2, mean_tr, width=w, label="Final train top-1",
           color="#B9C6DA", edgecolor="white")
    ax.bar(xs + w / 2, te, yerr=te_std, capsize=4, width=w,
           label="Test top-1 (best-val checkpoint)",
           color=[COLORS.get(r["display"], "#888") for r in rows], edgecolor="white")
    for i, (a, b) in enumerate(zip(mean_tr, te)):
        ax.annotate(f"gap {a - b:.1f} pp", (i, max(a, b) + 2.5), ha="center", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["display"].replace("MobileNetV3-Small", "MobileNetV3-S")
                        .replace("EfficientViM-M1", "EffViM-M1") for r in rows], fontsize=9)
    ax.set_ylabel("Top-1 (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Memorisation check: train vs. test accuracy (weak augmentation recipe)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=9)
    save(fig, "fig6_overfitting.png", dpi)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

FIGURES = {
    "fig1": fig_training_curves,
    "fig2": fig_accuracy_vs_params,
    "fig3": fig_ablation,
    "fig4": fig_per_class,
    "fig5": fig_efficiency,
    "fig6": fig_overfitting,
}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="生成报告图表")
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--summary-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES), default=None)
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    runs = [r for r in load_runs(args.runs_dir) if r["status"] == "ok"]
    flops = flops_table(args.summary_dir / "efficiency_params_flops.json")
    todo = args.only or sorted(FIGURES)
    for key in todo:
        fn = FIGURES[key]
        if key in ("fig2", "fig5"):          # 这两张需要 FLOPs 表
            fn(runs, flops, args.dpi)
        else:
            fn(runs, args.dpi)
    print(f"[完成] 共 {len(todo)} 张图 → {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
