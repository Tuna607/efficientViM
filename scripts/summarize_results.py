# -*- coding: utf-8 -*-
"""汇总 experiments/runs/ 下全部实验产物 → 论文主表 / 消融表 / 效率表。

数据来源（只读，不改动原始产物）：
    experiments/runs/<实验编号>/record.yaml      实验配置 + run 元信息（seed/device/params/commit）
    experiments/runs/<实验编号>/metrics_test.json 测试集指标（evaluate_model 输出）
    experiments/runs/<实验编号>/log.csv           epoch 级训练日志（算时长与 best epoch 的 val_top1）
    experiments/runs/<实验编号>/bn_gamma_stats.json  BN γ 统计（消融诊断）

输出（experiments/summary/）：
    runs_all.csv            每个 run 一行（含 results_seeds_template.csv 全部列 + 复核扩展列）
    main_results.csv        主表：模型 × 种子 + 均值 ± 样本标准差
    ablation_results.csv    消融表：4 个条件（主实验/α/β）+ 差值
    efficiency.csv          效率表：参数量 / FLOPs（若已跑 check_efficiency.py）/ 训练时长
    summary_tables.md       以上三张表的 Markdown 版（可直接贴进报告）

约定：
- 标准差用**样本标准差**（ddof=1，n=3），与指导书"多种子报告均值与波动"一致；
- 均值/标准差一律由脚本从原始 JSON 现算，禁止手工抄写（experiments/README.md 规则 2）；
- 缺产物（metrics_test.json 不存在）的 run 记为 incomplete 并跳过聚合，不静默补零。

用法：
    python scripts/summarize_results.py                 # 扫描默认目录并写出全部汇总
    python scripts/summarize_results.py --runs-dir ... --out-dir ...
    python scripts/summarize_results.py --print-only     # 只打印，不写文件
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_DIR = PROJECT_ROOT / "experiments" / "runs"
DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "summary"

# 实验编号子串 → (分组, 展示名, 家族, 表内排序)
# 顺序即论文表格里的固定顺序，新增实验只需在此登记。
RUN_SPECS = [
    ("baseline_resnet18",  "main",     "ResNet-18",              "resnet18",        0),
    ("efficientvim_m1",    "main",     "EfficientViM-M1",        "efficientvim",    1),
    ("baseline_mobilenetv3", "main",   "MobileNetV3-Small",      "mobilenetv3",     2),
    ("ablation_alpha_none", "ablation", "EfficientViM-M1 (α: no HSM)",     "efficientvim", 3),
    ("ablation_beta_uniform", "ablation", "EfficientViM-M1 (β: uniform state)", "efficientvim", 4),
]

# results_seeds_template.csv 的列顺序（主表列，必须保持）
TEMPLATE_FIELDS = ["experiment_id", "model", "seed", "val_top1", "test_top1",
                   "test_top5", "macro_acc", "epochs", "params_M", "flops_M",
                   "train_time_min", "peak_mem_MB", "device", "commit", "notes"]
# 复核/分析扩展列（追加在模板列之后）
EXTRA_FIELDS = ["group", "display", "hsm_mode", "img_size", "batch_size", "lr",
                "weight_decay", "best_epoch", "best_val_loss", "val_top1_at_best",
                "final_train_top1", "final_val_top1", "train_val_time_min",
                "sec_per_epoch", "overfit_gap", "status"]


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------

def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _read_log(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def classify(run_id: str) -> Optional[tuple]:
    """按实验编号子串判定 (分组, 展示名, 家族, 排序)。未登记的实验返回 None。"""
    for key, group, display, family, order in RUN_SPECS:
        if key in run_id:
            return group, display, family, order
    return None


def load_runs(runs_dir: Path = DEFAULT_RUNS_DIR) -> List[dict]:
    """扫描 runs 目录，返回按 (组内顺序, 种子) 排好序的 run 记录列表。"""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"找不到 runs 目录：{runs_dir}")

    runs: List[dict] = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        spec = classify(run_dir.name)
        if spec is None:
            print(f"[跳过] 未登记的实验目录：{run_dir.name}")
            continue
        group, display, family, order = spec

        rec_path = run_dir / "record.yaml"
        met_path = run_dir / "metrics_test.json"
        log_path = run_dir / "log.csv"
        missing = [p.name for p in (rec_path, met_path, log_path) if not p.exists()]

        rec = _read_yaml(rec_path) if rec_path.exists() else {}
        run_meta = rec.get("run", {}) or {}
        train_cfg = rec.get("training", {}) or {}
        opt_cfg = rec.get("optimizer", {}) or {}
        data_cfg = rec.get("data", {}) or {}
        model_cfg = rec.get("model", {}) or {}

        met = _read_json(met_path) if met_path.exists() else {}
        log = _read_log(log_path) if log_path.exists() else []

        # 主实验配置未显式写 hsm_mode（走 build_model 默认值 "hsm"），
        # 这里按代码默认值归一化，避免消融对照时被误读成"未设置"。
        hsm_mode = model_cfg.get("hsm_mode")
        if not hsm_mode:
            hsm_mode = "hsm" if family == "efficientvim" else "-"

        best_epoch = met.get("best_epoch") or run_meta.get("best_epoch")
        val_top1_at_best = None
        if log and best_epoch and 1 <= int(best_epoch) <= len(log):
            val_top1_at_best = float(log[int(best_epoch) - 1]["val_top1"])

        # 时长：train_time / val_time 每 epoch 已记录（秒），逐 epoch 求和
        train_sec = sum(float(r["train_time"]) for r in log) if log else None
        val_sec = sum(float(r["val_time"]) for r in log) if log else None
        n_epoch_logged = len(log)

        test_top1 = met.get("top1")
        final_train_top1 = run_meta.get("final_train_top1")
        overfit_gap = (final_train_top1 - test_top1
                       if final_train_top1 is not None and test_top1 is not None else None)

        runs.append({
            "experiment_id": run_dir.name,
            "group": group,
            "display": display,
            "family": family,
            "order": order,
            "model": model_cfg.get("name", "?"),
            "hsm_mode": hsm_mode,
            "seed": run_meta.get("seed", "?"),
            "epochs": train_cfg.get("epochs"),
            "img_size": data_cfg.get("img_size"),
            "batch_size": data_cfg.get("batch_size"),
            "lr": opt_cfg.get("lr"),
            "weight_decay": opt_cfg.get("weight_decay"),
            "val_top1": val_top1_at_best,
            "test_top1": test_top1,
            "test_top5": met.get("top5"),
            "macro_acc": met.get("macro_accuracy"),
            "params_M": (run_meta.get("num_params") / 1e6
                         if run_meta.get("num_params") else None),
            "flops_M": None,          # 由 check_efficiency.py 的产物回填
            "train_time_min": train_sec / 60 if train_sec is not None else None,
            "train_val_time_min": ((train_sec + val_sec) / 60
                                   if train_sec is not None and val_sec is not None else None),
            "sec_per_epoch": (train_sec / n_epoch_logged if train_sec else None),
            "peak_mem_MB": None,      # 训练机器上补测（handover §5-B6），本脚本不回填
            "device": run_meta.get("device", "?"),
            "commit": (run_meta.get("git_commit") or "?")[:7],
            "best_epoch": best_epoch,
            "best_val_loss": met.get("best_val_loss"),
            "val_top1_at_best": val_top1_at_best,
            "final_train_top1": final_train_top1,
            "final_val_top1": run_meta.get("final_val_top1"),
            "n_epoch_logged": n_epoch_logged,
            "overfit_gap": overfit_gap,
            "status": "ok" if not missing else f"missing:{','.join(missing)}",
            "notes": "",
            "run_dir": run_dir,
        })

    runs.sort(key=lambda r: (r["order"], r["seed"] if isinstance(r["seed"], int) else 0))
    return runs


def attach_flops(runs: List[dict], flops_json: Path) -> None:
    """把 check_efficiency.py 产出的 FLOPs 回填到 run 记录（按 family+hsm_mode 匹配）。"""
    if not flops_json.exists():
        return
    data = _read_json(flops_json)
    table = {row["key"]: row for row in data.get("models", [])}
    for r in runs:
        key = f"{r['family']}:{r['hsm_mode']}"
        if key in table:
            r["flops_M"] = table[key].get("flops_M")


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------

def _clean(values: List[Optional[float]]) -> List[float]:
    return [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]


def aggregate(runs: List[dict], metric: str) -> Dict[str, float]:
    vals = _clean([r[metric] for r in runs])
    if not vals:
        return {"n": 0}
    out = {"n": len(vals), "mean": mean(vals),
           "std": stdev(vals) if len(vals) > 1 else 0.0,
           "min": min(vals), "max": max(vals)}
    out["spread_pp"] = (out["max"] - out["min"]) * 100  # 三个种子的极差（百分点）
    return out


def build_group_table(runs: List[dict], group: str) -> List[dict]:
    """按展示名聚合某一组（main / ablation）的多种子结果。"""
    by_display: Dict[str, List[dict]] = {}
    for r in runs:
        if r["group"] == group:
            by_display.setdefault(r["display"], []).append(r)
    ordered = sorted(by_display.items(),
                     key=lambda kv: min(r["order"] for r in kv[1]))
    rows = []
    for display, items in ordered:
        items.sort(key=lambda r: r["seed"] if isinstance(r["seed"], int) else 0)
        acc = aggregate(items, "test_top1")
        top5 = aggregate(items, "test_top5")
        macro = aggregate(items, "macro_acc")
        val = aggregate(items, "val_top1")
        tmin = aggregate(items, "train_time_min")
        ttotal = aggregate(items, "train_val_time_min")
        params = aggregate(items, "params_M")
        flops = aggregate(items, "flops_M")
        rows.append({
            "display": display,
            "group": group,
            "family": items[0]["family"],
            "hsm_mode": items[0]["hsm_mode"],
            "seeds": [r["seed"] for r in items],
            "per_seed_top1": {r["seed"]: r["test_top1"] for r in items},
            "n": acc["n"],
            "top1_mean": acc.get("mean"), "top1_std": acc.get("std"),
            "top1_min": acc.get("min"), "top1_max": acc.get("max"),
            "top1_spread_pp": acc.get("spread_pp"),
            "top5_mean": top5.get("mean"), "top5_std": top5.get("std"),
            "macro_mean": macro.get("mean"), "macro_std": macro.get("std"),
            "val_mean": val.get("mean"), "val_std": val.get("std"),
            "params_M": params.get("mean"), "flops_M": flops.get("mean"),
            "train_time_min": tmin.get("mean"), "train_time_std": tmin.get("std"),
            "train_val_time_min": ttotal.get("mean"),
            "epochs": items[0]["epochs"],
            "device": ",".join(sorted({str(r["device"]) for r in items})),
            "commit": ",".join(sorted({str(r["commit"]) for r in items})),
            "runs": items,
        })
    return rows


# ---------------------------------------------------------------------------
# 写文件
# ---------------------------------------------------------------------------

def _fmt(v, nd=4) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_runs_csv(runs: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TEMPLATE_FIELDS + EXTRA_FIELDS,
                           extrasaction="ignore")
        w.writeheader()
        for r in runs:
            row = {k: r.get(k) for k in TEMPLATE_FIELDS + EXTRA_FIELDS}
            for k in ("val_top1", "test_top1", "test_top5", "macro_acc",
                      "params_M", "flops_M", "train_time_min", "train_val_time_min",
                      "sec_per_epoch", "overfit_gap", "best_val_loss",
                      "val_top1_at_best", "final_train_top1", "final_val_top1"):
                if isinstance(row.get(k), float):
                    row[k] = round(row[k], 6)
            w.writerow(row)


def write_result_csv(rows: List[dict], path: Path, group: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["display", "family", "hsm_mode", "epochs", "n", "seeds"] + \
             [f"top1_seed{s}" for s in (42, 2024, 2025)] + \
             ["top1_mean", "top1_std", "top1_min", "top1_max", "top1_spread_pp",
              "top5_mean", "top5_std", "macro_mean", "macro_std",
              "val_mean", "val_std", "params_M", "flops_M",
              "train_time_min", "train_time_std", "device", "commit"]
    # 消融表额外补一列相对主实验的差值（在 markdown 里算，CSV 保持原始量）
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            flat = dict(row)
            for s in (42, 2024, 2025):
                flat[f"top1_seed{s}"] = row["per_seed_top1"].get(s)
            flat["seeds"] = "/".join(str(s) for s in row["seeds"])
            w.writerow({k: (round(flat[k], 6) if isinstance(flat.get(k), float) else flat.get(k))
                        for k in fields})


def _md_main(rows: List[dict]) -> str:
    lines = ["| 模型 | 参数量 (M) | FLOPs (M) | seeds | Top-1 逐种子 (%) | Top-1 均值±样本标准差 (%) | 极差 (pp) | Top-5 (%) | 训练时长 (min, train_time 累计) |",
             "|---|---:|---:|---|---|---|---:|---|---:|"]
    for r in rows:
        per_seed = " / ".join(f"{r['per_seed_top1'][s]*100:.2f}" if r['per_seed_top1'].get(s) is not None else "-"
                              for s in r["seeds"])
        lines.append(
            f"| **{r['display']}** | {_fmt(r['params_M'], 2)} | {_fmt(r['flops_M'], 1)} | "
            f"{'/'.join(str(s) for s in r['seeds'])} | {per_seed} | "
            f"**{r['top1_mean']*100:.2f} ± {r['top1_std']*100:.2f}** | "
            f"{r['top1_spread_pp']:.2f} | {r['top5_mean']*100:.2f} ± {r['top5_std']*100:.2f} | "
            f"{_fmt(r['train_time_min'], 1)} |")
    return "\n".join(lines)


def _md_ablation(rows: List[dict], base: Optional[dict] = None) -> str:
    """base 为主实验 EfficientViM-M1 的聚合行（由主表传入），用于算 Δ 与参照行。"""
    lines = ["| 实验 | 与主实验的唯一差异 | 参数量 (M) | Top-1 逐种子 (%) | Top-1 均值±标准差 (%) | Δ vs 主实验 (pp) |",
             "|---|---|---:|---|---|---:|"]
    table = ([base] if base else []) + rows
    for r in table:
        per_seed = " / ".join(f"{r['per_seed_top1'][s]*100:.2f}" if r['per_seed_top1'].get(s) is not None else "-"
                              for s in r["seeds"])
        if base is None or r is base:
            delta_s = "参照" if r is base else "—"
        else:
            delta_s = f"{(r['top1_mean'] - base['top1_mean']) * 100:+.2f}"
        if r is base:
            change = "—（主实验参照）"
        elif "α" in r["display"]:
            change = "hsm_mode: hsm → none（去掉 HSM 混合器）"
        elif "β" in r["display"]:
            change = "hsm_mode: hsm → uniform_state（state 49/25/9 → 9/9/9）"
        else:
            change = r["hsm_mode"]
        lines.append(
            f"| {r['display']} | {change} | {_fmt(r['params_M'], 2)} | {per_seed} | "
            f"{r['top1_mean']*100:.2f} ± {r['top1_std']*100:.2f} | {delta_s} |")
    return "\n".join(lines)


def _md_efficiency(rows: List[dict]) -> str:
    lines = ["| 模型 | 参数量 (M) | FLOPs (M, 64×64) | 每 epoch 训练 (s) | 总时长 (min, train+val) | 轮数 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        sec_epoch = None
        if r["train_time_min"] and r["epochs"]:
            sec_epoch = r["train_time_min"] * 60 / r["epochs"]
        lines.append(f"| {r['display']} | {_fmt(r['params_M'], 2)} | {_fmt(r['flops_M'], 1)} | "
                     f"{_fmt(sec_epoch, 1)} | {_fmt(r['train_val_time_min'], 1)} | {r['epochs']} |")
    return "\n".join(lines)


def find_main_efficientvim(main_rows: List[dict]) -> Optional[dict]:
    """主表里的 EfficientViM-M1 行（消融的参照基准）。"""
    return next((r for r in main_rows if r["display"] == "EfficientViM-M1"), None)


def write_markdown(runs: List[dict], main_rows: List[dict], abl_rows: List[dict],
                   path: Path) -> None:
    dev = ",".join(sorted({str(r["device"]) for r in runs}))
    commits = sorted({str(r["commit"]) for r in runs})
    parts = [
        "# 实验结果汇总（自动生成）",
        "",
        f"> 由 `scripts/summarize_results.py` 从 `experiments/runs/*/metrics_test.json` 现算，"
        f"共 {len(runs)} 组 run；标准差为**样本标准差**（ddof=1, n=3）。",
        f"> 训练设备：{dev}；产物 git commit：{', '.join(commits)}。",
        "",
        "## 1. 主实验（3 模型 × 3 种子，CIFAR-100 / 64×64）",
        "",
        _md_main(main_rows),
        "",
        "## 2. HSM 消融（3 种子，与主实验单变量）",
        "",
        _md_ablation(abl_rows, base=find_main_efficientvim(main_rows)),
        "",
        "## 3. 效率表（参数量 / FLOPs / 训练时长）",
        "",
        _md_efficiency(main_rows + abl_rows),
        "",
        "> 注：FLOPs 为 `torch.utils.flop_counter` 在 CPU 上以 64×64 输入单张前向的统计口径"
        "（仅计 conv/matmul/bmm/sdpa），与论文 ImageNet 224×224 口径不可直接比较。"
        "延迟/吞吐见 `scripts/check_efficiency.py --latency` 的单独产物。",
        "",
    ]
    path.write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="汇总 experiments/runs 下的全部实验结果")
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--print-only", action="store_true", help="只打印表格，不写文件")
    args = ap.parse_args()

    runs = load_runs(args.runs_dir)
    attach_flops(runs, args.out_dir / "efficiency_params_flops.json")

    ok = [r for r in runs if r["status"] == "ok"]
    bad = [r for r in runs if r["status"] != "ok"]
    main_rows = build_group_table(ok, "main")
    abl_rows = build_group_table(ok, "ablation")

    for label, rows in (("主实验", main_rows), ("消融", abl_rows)):
        print(f"\n===== {label} =====")
        if label == "主实验":
            print(_md_main(rows))
        else:
            print(_md_ablation(rows, base=find_main_efficientvim(main_rows)))
    print("\n===== 效率 =====")
    print(_md_efficiency(main_rows + abl_rows))

    if bad:
        print("\n[警告] 以下 run 产物不完整，未参与聚合：")
        for r in bad:
            print(f"  - {r['experiment_id']}: {r['status']}")

    if args.print_only:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_runs_csv(runs, args.out_dir / "runs_all.csv")
    write_result_csv(main_rows, args.out_dir / "main_results.csv", "main")
    write_result_csv(abl_rows, args.out_dir / "ablation_results.csv", "ablation")
    write_markdown(runs, main_rows, abl_rows, args.out_dir / "summary_tables.md")
    print(f"\n[写出] {args.out_dir}")
    for name in ("runs_all.csv", "main_results.csv", "ablation_results.csv",
                 "summary_tables.md"):
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
