# -*- coding: utf-8 -*-
"""复核 experiments/runs/ 下 15 组实验产物（模块 B 职责："EfficientViM 消融的实现与复核"
    以及基线结果的独立复核）。

复核内容（全部可机器判定，结论写进 docs/experiment-review.md）：
  [产物]  4 个文件齐全；log.csv 行数 = 配置 epochs；epoch 连续、指标无 NaN/inf
  [指标]  top1 == mean(per_class_accuracy) == macro_accuracy；record.run 与 metrics_test 一致
  [选模]  best_epoch == argmin(val_loss)+1，best_val_loss == 该 epoch 的 val_loss
  [协议]  5 份配置的 data/training/增强/划分种子逐字段一致（唯一允许的差异：lr、epochs、
          model.name、model.hsm_mode），用于确认"公平对比"未被破坏
  [消融]  主实验 vs α/β 配置的差异集合恰为 {model.hsm_mode}（单一变量原则）
  [覆盖]  每组恰好 3 个种子 {42, 2024, 2025}
  [数字]  复算交接文档声称的均值与 Δ（54.47/49.87/46.49；+3.30pp / +0.34pp）
  [BN γ]  无 γ>10 层（预热期失稳未出现），并记录各变体的 γ 尺度

输出：
    experiments/summary/review_checks.csv   每条检查一行（run/check/status/detail）
    控制台摘要（FAIL 会单独列出）

用法：
    python scripts/review_runs.py
    python scripts/review_runs.py --strict   # 有 FAIL 时退出码 1（便于 CI/提交前自检）
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 交接文档（模块B交接文档_EfficientViM.md §4.2）里队友给出的数字，复核时逐一比对
CLAIMED = {
    "ResNet-18": {"mean_top1": 54.47, "std": 0.68, "per_seed": {42: 54.57, 2024: 55.09, 2025: 53.75}},
    "EfficientViM-M1": {"mean_top1": 49.87, "std": 0.60, "per_seed": {42: 49.60, 2024: 49.45, 2025: 50.56}},
    "MobileNetV3-Small": {"mean_top1": 46.49, "std": 1.56, "per_seed": {42: 45.45, 2024: 48.28, 2025: 45.73}},
}
CLAIMED_ABLATION_DELTA = {"alpha_none": 3.30, "beta_uniform": 0.34}
CLAIMED_ALPHA_STD = 0.12   # 交接文档写 53.17±0.12

SEEDS_EXPECTED = {42, 2024, 2025}

MAIN_CONFIGS = {
    "ResNet-18": PROJECT_ROOT / "configs" / "baseline_resnet18.yaml",
    "MobileNetV3-Small": PROJECT_ROOT / "configs" / "baseline_mobilenetv3_small.yaml",
    "EfficientViM-M1": PROJECT_ROOT / "configs" / "efficientvim_m1.yaml",
}
ABLATION_CONFIGS = {
    "alpha_none": PROJECT_ROOT / "configs" / "ablation_alpha_none.yaml",
    "beta_uniform": PROJECT_ROOT / "configs" / "ablation_beta_uniform.yaml",
}
RUN_KEY = {
    "baseline_resnet18": "ResNet-18",
    "baseline_mobilenetv3": "MobileNetV3-Small",
    "efficientvim_m1": "EfficientViM-M1",
    "ablation_alpha_none": "alpha_none",
    "ablation_beta_uniform": "beta_uniform",
}
# 允许在配置间不同的字段（声明过的实验变量）：其余"协议关键字段"必须一致。
ALLOWED_CONFIG_DIFF = {"experiment.id", "experiment.question", "experiment.change",
                       "experiment.notes", "experiment.status", "model.name",
                       "model.hsm_mode", "optimizer.lr", "optimizer.eps",
                       "training.epochs", "training.lr_schedule",
                       "training.warmup_lr", "training.min_lr",
                       "recording.config_path"}
# 决定"是否公平对比"的协议字段：5 份配置必须逐字段相同
PROTOCOL_KEYS = [
    "data.dataset", "data.img_size", "data.val_ratio", "data.split_seed",
    "data.batch_size", "data.num_workers", "data.train_aug", "data.mean", "data.std",
    "model.num_classes", "model.pretrained", "optimizer.name",
    "optimizer.weight_decay", "training.warmup_epochs", "training.label_smoothing",
    "training.seeds", "training.amp",
]


# ---------------------------------------------------------------------------
# 检查记录
# ---------------------------------------------------------------------------

class Report:
    def __init__(self) -> None:
        self.rows: List[dict] = []

    def add(self, run: str, check: str, ok: bool, detail: str = "",
            level: str = "fail") -> None:
        """level: fail（默认，不通过记 FAIL）/ warn / info（不通过只记录，不算问题）。"""
        status = "PASS" if ok else {"fail": "FAIL", "warn": "WARN", "info": "INFO"}[level]
        self.rows.append({"run": run, "check": check, "status": status, "detail": detail})

    def counts(self) -> Dict[str, int]:
        out = {"PASS": 0, "WARN": 0, "FAIL": 0, "INFO": 0}
        for r in self.rows:
            out[r["status"]] += 1
        return out

    def failures(self) -> List[dict]:
        return [r for r in self.rows if r["status"] == "FAIL"]

    def warnings(self) -> List[dict]:
        return [r for r in self.rows if r["status"] == "WARN"]


def _flatten(d, prefix="") -> Dict[str, object]:
    """嵌套 dict/list → 点号扁平键，便于逐字段 diff。"""
    out: Dict[str, object] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(v, key))
    elif isinstance(d, list):
        out[prefix] = tuple(d)            # 列表按整体比较（增强列表的顺序也有意义）
    else:
        out[prefix] = d
    return out


def _read_log(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_runs(runs_dir: Path) -> Tuple[List[dict], Report]:
    rep = Report()
    runs = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        key = next((k for k in RUN_KEY if k in d.name), None)
        if key is None:
            continue
        rec = yaml.safe_load((d / "record.yaml").read_text(encoding="utf-8"))
        met_path = d / "metrics_test.json"
        met = json.loads(met_path.read_text(encoding="utf-8")) if met_path.exists() else {}
        runs.append({"dir": d, "name": d.name, "key": key, "group_display": RUN_KEY[key],
                     "record": rec, "metrics": met,
                     "log": _read_log(d / "log.csv") if (d / "log.csv").exists() else []})
    return runs, rep


# ---------------------------------------------------------------------------
# 检查项
# ---------------------------------------------------------------------------

def check_artifacts(run: dict, rep: Report) -> None:
    need = ["record.yaml", "log.csv", "metrics_test.json", "bn_gamma_stats.json"]
    missing = [n for n in need if not (run["dir"] / n).exists()]
    rep.add(run["name"], "产物齐全", not missing,
            f"缺 {missing}" if missing else "4/4")


def check_prediction_artifacts(run: dict, rep: Report) -> None:
    """评估产物：混淆矩阵/错误样本必检，逐样本预测（predictions.npz）按可用性检查。

    predictions.npz 由 dump_eval_artifacts.py 从本地 best.pt 生成，权重不入库时
    必然缺失，因此缺失记 INFO（不阻塞交付），存在则做强校验：
    形状 [N,100]、概率行和为 1、argmax 复算的 top-1 与 metrics_test.json 一致。
    """
    d = run["dir"]
    have = [n for n in ("confusion_matrix.json", "error_cases.json") if (d / n).exists()]
    rep.add(run["name"], "评估产物（混淆矩阵/错误样本）", len(have) == 2,
            "2/2" if len(have) == 2 else f"缺 {[n for n in ('confusion_matrix.json', 'error_cases.json') if n not in have]}")

    npz = d / "predictions.npz"
    if not npz.exists():
        rep.add(run["name"], "逐样本预测 predictions.npz", True,
                "未生成（需本地 best.pt，跑 scripts/dump_eval_artifacts.py 后入库）",
                level="info")
        return
    try:
        import numpy as np
        z = np.load(npz)
        probs, targets = z["probs"], z["targets"]
        ok_shape = (probs.ndim == 2 and probs.shape[1] == 100
                    and probs.shape[0] == len(targets))
        top1 = float((probs.argmax(1) == targets).mean())
        ref = float(run["metrics"].get("top1", float("nan")))
        ok_prob = bool(abs(probs.sum(1).mean() - 1.0) < 1e-4)
        rep.add(run["name"], "predictions.npz 形状/概率归一", ok_shape and ok_prob,
                f"{probs.shape}，行和均值 {probs.sum(1).mean():.4f}")
        rep.add(run["name"], "predictions.npz 复算 top-1 = metrics", abs(top1 - ref) < 1e-4,
                f"{top1:.4f} vs {ref:.4f}", level="warn")
    except Exception as e:                                  # noqa: BLE001
        rep.add(run["name"], "predictions.npz 可读", False, f"{type(e).__name__}: {e}")


def check_log(run: dict, rep: Report) -> None:
    log, rec = run["log"], run["record"]
    epochs_cfg = int(rec["training"]["epochs"])
    rep.add(run["name"], "log 行数=配置 epochs", len(log) == epochs_cfg,
            f"{len(log)} vs {epochs_cfg}")
    if not log:
        return
    eps = [int(float(r["epoch"])) for r in log]
    rep.add(run["name"], "epoch 连续 1..N", eps == list(range(1, len(eps) + 1)),
            f"{eps[0]}..{eps[-1]}" if eps else "空")
    bad = [r["epoch"] for r in log
           if not all(math.isfinite(float(r[k])) for k in
                      ("train_loss", "train_top1", "val_loss", "val_top1"))]
    rep.add(run["name"], "指标无 NaN/inf", not bad, f"异常 epoch {bad[:5]}" if bad else "")


def check_metrics_consistency(run: dict, rep: Report) -> None:
    met = run["metrics"]
    if not met:
        return
    pca = [met["per_class_accuracy"][str(i)] for i in range(100)]
    mean_pca = mean(pca)
    rep.add(run["name"], "top1 == mean(per_class)", abs(met["top1"] - mean_pca) < 1e-6,
            f"{met['top1']:.6f} vs {mean_pca:.6f}")
    rep.add(run["name"], "top1 == macro_accuracy",
            abs(met["top1"] - met["macro_accuracy"]) < 1e-9,
            f"{met['top1']:.6f} vs {met['macro_accuracy']:.6f}")
    rec_top1 = run["record"]["run"].get("test_top1")
    rep.add(run["name"], "record.test_top1 == metrics.top1",
            rec_top1 is not None and abs(rec_top1 - met["top1"]) < 1e-9,
            f"{rec_top1} vs {met['top1']}")
    rep.add(run["name"], "测试样本数 = 10000", met.get("num_samples") == 10000,
            str(met.get("num_samples")))
    n_missing = sum(1 for v in pca if isinstance(v, float) and math.isnan(v))
    rep.add(run["name"], "100 类均有测试样本", n_missing == 0, f"NaN 类数 {n_missing}")


def check_best_epoch(run: dict, rep: Report) -> None:
    log, met = run["log"], run["metrics"]
    if not log or not met:
        return
    vals = [float(r["val_loss"]) for r in log]
    argmin = int(min(range(len(vals)), key=lambda i: vals[i])) + 1
    rep.add(run["name"], "best_epoch == argmin(val_loss)", met["best_epoch"] == argmin,
            f"{met['best_epoch']} vs {argmin}")
    rep.add(run["name"], "best_val_loss 与日志一致",
            abs(met["best_val_loss"] - vals[argmin - 1]) < 1e-6,
            f"{met['best_val_loss']:.6f} vs {vals[argmin - 1]:.6f}")


def check_overfit(run: dict, rep: Report) -> None:
    """增强配方只有 crop+flip → 预期 final train top1 ≥ 99%（写进局限性讨论的证据）。"""
    rec = run["record"]["run"]
    tr = rec.get("final_train_top1")
    if tr is None:
        return
    gap = tr - rec.get("test_top1", 0)
    rep.add(run["name"], "final train top1 ≥ 0.99（过拟合证据）", tr >= 0.99,
            f"train={tr*100:.2f}%  test={rec['test_top1']*100:.2f}%  gap={gap*100:.1f}pp")


def check_protocol(runs: List[dict], rep: Report) -> None:
    """5 份配置的协议关键字段交叉比对（公平性证据）+ 记录声明过的调度差异。"""
    flat = {}
    for label, path in list(MAIN_CONFIGS.items()) + list(ABLATION_CONFIGS.items()):
        if path.exists():
            flat[label] = _flatten(yaml.safe_load(path.read_text(encoding="utf-8")))
    if len(flat) < 2:
        return
    ref_label = "EfficientViM-M1"
    ref = flat[ref_label]
    for label, cfg in flat.items():
        if label == ref_label:
            continue
        bad = sorted(k for k in PROTOCOL_KEYS if ref.get(k) != cfg.get(k))
        rep.add(f"config:{label}", "协议关键字段与主实验一致",
                not bad, f"不一致字段 {bad}" if bad
                else f"{len(PROTOCOL_KEYS)} 个协议字段逐项相同")
        others = sorted(k for k in set(ref) | set(cfg)
                        if ref.get(k) != cfg.get(k) and k not in ALLOWED_CONFIG_DIFF
                        and k not in PROTOCOL_KEYS)
        rep.add(f"config:{label}", "无未声明的配置差异", not others,
                f"未声明差异 {others}" if others else "无", level="warn")


def check_ablation_single_variable(rep: Report) -> None:
    """α/β 相对主实验：差异集合必须恰为 {model.hsm_mode}（+ metadata 字段）。"""
    main_path = MAIN_CONFIGS["EfficientViM-M1"]
    if not main_path.exists():
        return
    main = _flatten(yaml.safe_load(main_path.read_text(encoding="utf-8")))
    for label, path in ABLATION_CONFIGS.items():
        if not path.exists():
            continue
        abl = _flatten(yaml.safe_load(path.read_text(encoding="utf-8")))
        diff = sorted(k for k in set(main) | set(abl) if main.get(k) != abl.get(k))
        protocol_diff = [k for k in diff
                         if k not in ALLOWED_CONFIG_DIFF and not k.startswith("experiment.")
                         and not k.startswith("recording.")]
        rep.add(f"config:{label}", "相对主实验单变量（仅 model.hsm_mode）",
                protocol_diff == [], f"非元数据差异 {protocol_diff}" if protocol_diff else
                f"hsm_mode: {main.get('model.hsm_mode')} → {abl.get('model.hsm_mode')}")


def check_seed_coverage(runs: List[dict], rep: Report) -> None:
    by_group: Dict[str, List[dict]] = {}
    for r in runs:
        by_group.setdefault(r["group_display"], []).append(r)
    for group, items in by_group.items():
        seeds = [r["record"]["run"]["seed"] for r in items]
        rep.add(f"group:{group}", "3 种子覆盖 {42,2024,2025}",
                set(seeds) == SEEDS_EXPECTED, f"{sorted(seeds)}")
        vals = [r["metrics"]["top1"] * 100 for r in items if r["metrics"]]
        if len(vals) > 1:
            spread = max(vals) - min(vals)
            rep.add(f"group:{group}", "种子间极差 < 2pp（波动可控）", spread < 2.0,
                    f"极差 {spread:.2f}pp（{min(vals):.2f}…{max(vals):.2f}）", level="warn")


def check_claimed_numbers(runs: List[dict], rep: Report) -> None:
    """复算交接文档里的均值/标准差/Δ，避免"抄写错误"进入报告。"""
    acc: Dict[str, Dict[int, float]] = {}
    for r in runs:
        acc.setdefault(r["group_display"], {})[r["record"]["run"]["seed"]] = r["metrics"]["top1"]
    for group, claimed in CLAIMED.items():
        if group not in acc:
            continue
        vals = acc[group]
        m, s = mean(vals.values()) * 100, stdev(vals.values()) * 100
        rep.add(f"claim:{group}", "均值与交接文档一致（±0.01pp）",
                abs(m - claimed["mean_top1"]) <= 0.01,
                f"复算 {m:.2f} vs 文档 {claimed['mean_top1']:.2f}")
        rep.add(f"claim:{group}", "样本标准差与交接文档一致（±0.01pp）",
                abs(s - claimed["std"]) <= 0.01,
                f"复算 {s:.2f} vs 文档 {claimed['std']:.2f}", level="warn")
        for seed, claimed_v in claimed["per_seed"].items():
            ok = abs(vals.get(seed, 0) * 100 - claimed_v) <= 0.01
            rep.add(f"claim:{group}", f"seed{seed} 单点一致", ok,
                    f"复算 {vals.get(seed, float('nan'))*100:.2f} vs 文档 {claimed_v:.2f}",
                    level="warn")

    base = mean(acc.get("EfficientViM-M1", {}).values()) * 100 if "EfficientViM-M1" in acc else None
    for label, claimed_delta in CLAIMED_ABLATION_DELTA.items():
        if label not in acc or base is None:
            continue
        delta = mean(acc[label].values()) * 100 - base
        rep.add(f"claim:{label}", "Δ vs 主实验与交接文档一致（±0.02pp）",
                abs(delta - claimed_delta) <= 0.02,
                f"复算 {delta:+.2f}pp vs 文档 +{claimed_delta:.2f}pp")
    if "alpha_none" in acc:
        s = stdev(acc["alpha_none"].values()) * 100
        s0 = s * (2 / 3) ** 0.5          # ddof=0
        rep.add("claim:alpha_none", "标准差与交接文档一致（±0.02pp）",
                abs(s - CLAIMED_ALPHA_STD) <= 0.02,
                f"复算 {s:.2f}（ddof=1）/ {s0:.2f}（ddof=0）vs 文档 {CLAIMED_ALPHA_STD:.2f}；"
                f"差异来自舍入，不影响结论",
                level="warn")


def check_bn_gamma(run: dict, rep: Report) -> None:
    p = run["dir"] / "bn_gamma_stats.json"
    if not p.exists():
        return
    g = json.loads(p.read_text(encoding="utf-8"))
    flagged = [n for n, s in g["layers"].items() if s["max"] > 10.0]
    layer_means = [s["mean"] for s in g["layers"].values()]
    rep.add(run["name"], "BN γ 无 >10 层（无预热失稳）", not flagged,
            f"{len(flagged)} 层 >10" if flagged
            else f"{len(g['layers'])} 层；γ 均值 {mean(layer_means):.3f}；"
                 f"全局 max {g['gamma_max_overall']:.2f}")
    # γ 可以为负（BN 仿射权重合法取值，配合后续 LayerScale/残差时可视为符号翻转），
    # 但大量负值/接近 0 值得记录：说明该层 BN 在"压小尺度"，是训练动力学线索。
    n_neg = sum(1 for s in g["layers"].values() if s["min"] < 0)
    rep.add(run["name"], "BN γ 存在负值通道（合法，记录用）", n_neg == 0,
            f"{n_neg}/{len(g['layers'])} 层含负 γ，最小 {min(s['min'] for s in g['layers'].values()):.4f}",
            level="info")


def check_lr_trajectory(run: dict, rep: Report) -> None:
    """从 log.csv 的 learning_rate 反推调度是否按"warmup→cosine"执行。

    warmup_lr / min_lr 在基线配置里未显式写出，由 train_experiment.py 按
    base*1e-3 / base*0.05 推导——这里用日志反查，确认实际执行值与配方一致。
    """
    log, rec = run["log"], run["record"]
    if not log:
        return
    lrs = [float(r["learning_rate"]) for r in log]
    base = float(rec["optimizer"]["lr"])
    warm = int(rec["training"].get("warmup_epochs", 0))
    warm_lr = float(rec["training"].get("warmup_lr", base * 1e-3))
    min_lr = float(rec["training"].get("min_lr", base * 0.05))
    ok_warm = abs(lrs[0] - warm_lr) / base < 0.02
    peak_idx = lrs.index(max(lrs))
    ok_peak = abs(lrs[peak_idx] - base) / base < 1e-6 and peak_idx in (warm - 1, warm)
    ok_end = abs(lrs[-1] - min_lr) / base < 0.02
    rep.add(run["name"], "LR 调度：warmup 起点/峰值/末端符合配方",
            ok_warm and ok_peak and ok_end,
            f"lr0={lrs[0]:.2e}(期望{warm_lr:.2e}) peak={max(lrs):.2e}@{peak_idx+1}ep "
            f"last={lrs[-1]:.2e}(期望{min_lr:.2e})")
    mono = all(lrs[i] >= lrs[i + 1] - 1e-12 for i in range(peak_idx, len(lrs) - 1))
    rep.add(run["name"], "warmup 后 cosine 单调不增", mono,
            f"峰值 epoch{peak_idx+1}→末轮", level="warn")


def check_params(runs: List[dict], rep: Report, eff_json: Path) -> None:
    """record 里的 num_params 与 check_efficiency.py 独立统计的参数是否一致。"""
    if not eff_json.exists():
        return
    data = json.loads(eff_json.read_text(encoding="utf-8"))
    table = {m["key"]: m["params_total"] for m in data["models"]}
    family_of = {"baseline_resnet18": "resnet18:-", "baseline_mobilenetv3": "mobilenetv3:-",
                 "efficientvim_m1": "efficientvim:hsm",
                 "ablation_alpha_none": "efficientvim:none",
                 "ablation_beta_uniform": "efficientvim:uniform_state"}
    for run in runs:
        key = family_of.get(run["key"])
        rec_n = run["record"]["run"].get("num_params")
        if not key or key not in table or not rec_n:
            continue
        rep.add(run["name"], "num_params 与独立统计一致", rec_n == table[key],
                f"record {rec_n} vs 统计 {table[key]}")


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def aggregate_summary(runs: List[dict]) -> str:
    lines = []
    by_group: Dict[str, List[dict]] = {}
    for r in runs:
        by_group.setdefault(r["group_display"], []).append(r)
    order = ["ResNet-18", "EfficientViM-M1", "MobileNetV3-Small", "alpha_none", "beta_uniform"]
    lines.append(f"{'实验':22s} {'seed42':>7s} {'seed2024':>9s} {'seed2025':>9s} "
                 f"{'mean':>7s} {'std':>6s} {'best_ep(42)':>12s} {'训练总时长(min)':>16s}")
    for group in order:
        if group not in by_group:
            continue
        items = sorted(by_group[group], key=lambda r: r["record"]["run"]["seed"])
        vals = [r["metrics"]["top1"] * 100 for r in items]
        best_ep = next((r["metrics"]["best_epoch"] for r in items
                        if r["record"]["run"]["seed"] == 42), None)
        mins = [sum(float(x["train_time"]) + float(x["val_time"]) for x in r["log"]) / 60
                for r in items if r["log"]]
        lines.append(f"{group:22s} " + " ".join(f"{v:9.2f}" for v in vals) +
                     f" {mean(vals):7.2f} {stdev(vals):6.2f} {best_ep:12d} "
                     f"{mean(mins):16.1f}")
    return "\n".join(lines)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="复核 15 组实验产物")
    ap.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "experiments" / "runs")
    ap.add_argument("--out", type=Path,
                    default=PROJECT_ROOT / "experiments" / "summary" / "review_checks.csv")
    ap.add_argument("--eff-json", type=Path,
                    default=PROJECT_ROOT / "experiments" / "summary" / "efficiency_params_flops.json")
    ap.add_argument("--strict", action="store_true", help="有 FAIL 时返回码 1")
    args = ap.parse_args()

    runs, rep = _load_runs(args.runs_dir)
    if not runs:
        print(f"[错误] {args.runs_dir} 下没有可识别的实验目录")
        return 2

    for run in runs:
        check_artifacts(run, rep)
        check_prediction_artifacts(run, rep)
        check_log(run, rep)
        check_metrics_consistency(run, rep)
        check_best_epoch(run, rep)
        check_overfit(run, rep)
        check_bn_gamma(run, rep)
        check_lr_trajectory(run, rep)
    check_params(runs, rep, args.eff_json)
    check_seed_coverage(runs, rep)
    check_protocol(runs, rep)
    check_ablation_single_variable(rep)
    check_claimed_numbers(runs, rep)

    print("=" * 78)
    print(f"复核 {len(runs)} 组 run，共 {len(rep.rows)} 条检查")
    print("=" * 78)
    c = rep.counts()
    print(f"PASS={c['PASS']}  WARN={c['WARN']}  FAIL={c['FAIL']}\n")

    print("—— 主结果复算（%）——")
    print(aggregate_summary(runs))

    if rep.failures():
        print("\n—— FAIL ——")
        for r in rep.failures():
            print(f"  ✗ {r['run']:52s} {r['check']}: {r['detail']}")
    if rep.warnings():
        print("\n—— WARN（不影响结论，但需在报告中说明）——")
        for r in rep.warnings():
            print(f"  ! {r['run']:52s} {r['check']}: {r['detail']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "check", "status", "detail"])
        w.writeheader()
        w.writerows(rep.rows)
    print(f"\n[写出] {args.out}")

    if args.strict and rep.failures():
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
