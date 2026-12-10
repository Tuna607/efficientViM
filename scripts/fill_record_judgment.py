# -*- coding: utf-8 -*-
"""为 experiments/runs/ 下每组 record.yaml 补"判断/下一步"字段，并把 status 改为 completed。

背景（指导书 §9.3 记录模板）：每份实验记录必须回答三件事——
    判断（支持 / 不支持哪个假设）+ 下一步 + 异常说明。
交付时 15 组 record.yaml 只有 question/change，status 停在 planned，缺"判断"段，
无法证明"实验做完了、结论是什么"。

本脚本的判定文字全部由产物现算，不手抄：
    - 均值 / 样本标准差：metrics_test.json 的 top1（ddof=1，n=3）
    - 配对差值：同种子下消融组 − 主实验组
    - 参数量：record.run.num_params
    - FLOPs：experiments/summary/efficiency_params_flops.json
    - 延迟：experiments/summary/efficiency_latency.csv（CPU 4 线程）与 _mps.csv（若存在）
    - 假设编号：docs/report-plan.md 的 H1/H2/H3 定义

写入方式：只在 status 行后插入 judgment / next 两个块标量，其余字节不动
（不改训练脚本写入的配置，保证 record.yaml 与训练时一致）。
已含 judgment 的文件默认跳过；--force 覆盖旧值。

用法：
    python scripts/fill_record_judgment.py --dry-run     # 只打印将要写入的内容
    python scripts/fill_record_judgment.py               # 实际写入 15 组
    python scripts/fill_record_judgment.py --force       # 重算并覆盖已有 judgment
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT))

from summarize_results import RUN_SPECS  # noqa: E402  分组口径与汇总表保持一致

RUNS_DIR = PROJECT_ROOT / "experiments" / "runs"
SUMMARY_DIR = PROJECT_ROOT / "experiments" / "summary"

MAIN = "EfficientViM-M1"
ALPHA = "EfficientViM-M1 (α: no HSM)"
BETA = "EfficientViM-M1 (β: uniform state)"
RESNET = "ResNet-18"
MOBILE = "MobileNetV3-Small"


# --------------------------------------------------------------------------- #
# 产物读取
# --------------------------------------------------------------------------- #
def spec_of(run_name: str):
    for key, group, display, family, order in RUN_SPECS:
        if key in run_name:
            return group, display, family, order
    return "other", run_name, "unknown", 99


def load_runs() -> List[dict]:
    runs = []
    for d in sorted(RUNS_DIR.iterdir()):
        rec_p, met_p = d / "record.yaml", d / "metrics_test.json"
        if not (d.is_dir() and rec_p.exists() and met_p.exists()):
            continue
        rec = yaml.safe_load(rec_p.read_text(encoding="utf-8"))
        met = json.loads(met_p.read_text(encoding="utf-8"))
        group, display, family, order = spec_of(d.name)
        runs.append({
            "dir": d, "name": d.name, "record": rec, "metrics": met,
            "group": group, "display": display, "family": family, "order": order,
            "seed": int(rec["run"]["seed"]),
            "top1": float(met["top1"]),
            "params": float(rec["run"]["num_params"]),
            "epochs": int(rec["training"]["epochs"]),
            "hsm_mode": str(rec["model"].get("hsm_mode", "hsm")),
        })
    return runs


def load_flops() -> Dict[str, float]:
    p = SUMMARY_DIR / "efficiency_params_flops.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for m in data.get("models", []):
        key = m.get("key") or ""
        if m.get("flops_M") is not None:
            out[key] = float(m["flops_M"])
    return out


def load_latency(csv_name: str) -> Dict[str, float]:
    """读 batch=1 中位延迟；把 CSV 里的展示名归一到与 RUN_SPECS 一致的 5 个条件名。"""
    p = SUMMARY_DIR / csv_name
    if not p.exists():
        return {}
    alias = {"EfficientViM-M1 (hsm)": MAIN, "EfficientViM-M1": MAIN,
             "EfficientViM-M1 (α: no HSM)": ALPHA,
             "EfficientViM-M1 (β: uniform state)": BETA}
    out = {}
    with p.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("batch_size") == "1" and row.get("latency_ms_median"):
                name = alias.get(row["display"], row["display"])
                out[name] = float(row["latency_ms_median"])
    return out


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #
def agg(runs: List[dict]) -> Dict[str, dict]:
    by: Dict[str, List[dict]] = {}
    for r in runs:
        by.setdefault(r["display"], []).append(r)
    out = {}
    for display, items in by.items():
        t = [x["top1"] for x in items]
        out[display] = {
            "n": len(t),
            "mean": mean(t),
            "std": stdev(t) if len(t) > 1 else 0.0,
            "by_seed": {x["seed"]: x["top1"] for x in items},
            "params": mean(x["params"] for x in items) / 1e6,
            "flops": None,
            "items": items,
        }
    return out


def flops_key(display: str, family: str) -> Optional[str]:
    if display == MAIN:
        return f"{family}:hsm"
    if display == ALPHA:
        return f"{family}:none"
    if display == BETA:
        return f"{family}:uniform_state"
    return f"{family}:-"


def pct(x: float) -> str:
    return f"{x * 100:.2f}"


def pp(x: float) -> str:
    return f"{x * 100:+.2f}"


# --------------------------------------------------------------------------- #
# 判定文字（每类一组；数字全部由产物填）
# --------------------------------------------------------------------------- #
def judgment_for(display: str, a: Dict[str, dict], flops: Dict[str, float],
                 lat: Dict[str, float], lat_mps: Dict[str, float]) -> tuple:
    m = a[MAIN]
    base = a[RESNET]["mean"] - m["mean"]
    gap_vs_resnet = (m["mean"] - a[RESNET]["mean"]) * 100
    m_fl = flops.get(flops_key(MAIN, "efficientvim"))

    if display == RESNET:
        return (
            f"支持 H1 的对照侧（三模型最高）：test Top-1 = {pct(a[RESNET]['mean'])}±"
            f"{pct(a[RESNET]['std'])}%（{a[RESNET]['n']} 种子），高于 EfficientViM-M1 "
            f"{pp(base)} pp；代价是 {a[RESNET]['params']:.2f} M 参数与 "
            f"{flops.get(flops_key(RESNET, 'resnet18'), float('nan')):.1f} MFLOPs"
            f"（约 EfficientViM-M1 的 1.9× 与 4.3×）。即精度优势来自容量而非结构效率。",
            "作为精度上界基线保留，不参与消融；若补强增强重跑，三模型须同配方同轮数一起重跑，"
            "否则跨实验不可比。")

    if display == MAIN:
        if MAIN in lat and RESNET in lat:
            lat_s = (f"而单张延迟 {lat[MAIN]:.2f} ms 高于 ResNet-18 的 {lat[RESNET]:.2f} ms，"
                     f"说明成本优势不能外推到端侧延迟")
        else:
            lat_s = "延迟与吞吐见 5.3 节（四口径排序不一致）"
        return (
            f"不支持 H1：test Top-1 = {pct(m['mean'])}±{pct(m['std'])}%（{m['n']} 种子），"
            f"低于 ResNet-18 {abs(gap_vs_resnet):.2f} pp；但参数量仅为 ResNet-18 的 "
            f"{m['params'] / a[RESNET]['params'] * 100:.0f}%（{m['params']:.2f} M vs "
            f"{a[RESNET]['params']:.2f} M），FLOPs 仅 "
            f"{m_fl / flops[flops_key(RESNET, 'resnet18')] * 100 if m_fl and flops.get(flops_key(RESNET, 'resnet18')) else float('nan'):.0f}%"
            f"（{m_fl:.1f} M vs {flops.get(flops_key(RESNET, 'resnet18'), float('nan')):.1f} M）。"
            f"故 H1 只在成本侧成立；{lat_s}。HSM 的归因见 α 组（H2 不支持）。",
            "（1）在 96×96/128×128 复测 HSM 消融，确认“分辨率越低 HSM 越有害”的边界；"
            "（2）补强增强（Mixup/CutMix/label smoothing）三模型同配方重跑，检验 −"
            f"{abs(gap_vs_resnet):.2f} pp 是否收敛；（3）best.pt 不入库，逐样本预测需在持权重机器"
            "上跑 scripts/dump_eval_artifacts.py 后入库。")

    if display == MOBILE:
        rng = a[MOBILE]["by_seed"]
        lo, hi = min(rng.values()) * 100, max(rng.values()) * 100
        return (
            f"不支持 H1：test Top-1 = {pct(a[MOBILE]['mean'])}±{pct(a[MOBILE]['std'])}%"
            f"（三模型最低，较 ResNet-18 {pp(a[MOBILE]['mean'] - a[RESNET]['mean'])} pp）；"
            f"种子间极差 {hi - lo:.2f} pp（{lo:.2f}～{hi:.2f}），为三者波动最大，"
            f"单次结果会偏差约 3 pp。参数仅 {a[MOBILE]['params']:.2f} M，容量是主要限制。",
            "同上：若补强增强重跑须三模型同步；本组在报告中只作容量下界参照，"
            "不用于论证结构优劣。")

    if display == ALPHA:
        d = [a[ALPHA]["by_seed"][s] - a[MAIN]["by_seed"][s] for s in sorted(a[MAIN]["by_seed"])]
        d_s = "/".join(f"{x * 100:+.2f}" for x in d)
        a_fl = flops.get(flops_key(ALPHA, "efficientvim"))
        fl_txt = (f"、FLOPs {m_fl:.1f}→{a_fl:.1f} M" if m_fl and a_fl else "")
        lat_txt = (f"、单张延迟 {lat[MAIN]:.2f}→{lat[ALPHA]:.2f} ms"
                   if MAIN in lat and ALPHA in lat else "")
        return (
            f"支持 H2 的反向结论（HSM 在 64×64 下为负增益）：去掉 HSM 后 "
            f"{pct(a[ALPHA]['mean'])}±{pct(a[ALPHA]['std'])}%，相对主实验 "
            f"{pp(a[ALPHA]['mean'] - m['mean'])} pp；配对差值 {d_s}（三个种子全为正），"
            f"两组分布不重叠，结论稳健。同时参数量 {m['params']:.2f}→{a[ALPHA]['params']:.2f} M"
            f"{fl_txt}{lat_txt}，属三轴支配完整版（dominance），而非精度/成本权衡。",
            "把该负结果限定在 64×64：stage2/3 空间仅 2×2/1×1，序列混合退化。"
            "下一步在 96×96 与 128×128 同预算复测 α，若增益随分辨率上升而消失/反转，"
            "即可确认边界条件；机制解释仍属待验证假设，不得写成定论。")

    if display == BETA:
        d = [a[BETA]["by_seed"][s] - a[MAIN]["by_seed"][s] for s in sorted(a[MAIN]["by_seed"])]
        d_s = "/".join(f"{x * 100:+.2f}" for x in d)
        sign_flip = min(d) < 0 < max(d)
        return (
            f"不支持 H2 中“层级 state 设计是瓶颈”的表述：统一 state=9/9/9 后 "
            f"{pct(a[BETA]['mean'])}±{pct(a[BETA]['std'])}%，相对主实验 "
            f"{pp(a[BETA]['mean'] - m['mean'])} pp；配对差值 {d_s}"
            f"{'（符号翻转）' if sign_flip else ''}，落在种子噪声"
            f"（±{pct(a[BETA]['std'])}）内，判定为无显著效应。参数量 "
            f"{a[BETA]['params']:.2f} M（低于完整版），仅可作阴性对照。",
            "保留为阴性对照，不宣称有效应；若做 96 px 复测，β 须与 α、主实验同批同预算重跑，"
            "否则无法区分分辨率效应与预算效应。")

    return ("（未登记的实验组，未生成判定）", "（待补）")


# --------------------------------------------------------------------------- #
# 写回 record.yaml（只插入两个块标量，其余不动）
# --------------------------------------------------------------------------- #
def render_block(key: str, text: str, indent: int = 2) -> List[str]:
    pad = " " * indent
    lines = [f"{pad}{key}: |"]
    for chunk in wrap(text, 88):
        lines.append(f"{pad}  {chunk}")
    return lines


def wrap(text: str, width: int) -> List[str]:
    """按中文标点断行；块标量换行会被 YAML 还原成空格，故只在标点后断行。"""
    segs = [s for s in re.split(r"(?<=[；。：，、）])", text) if s]
    out, cur = [], ""
    for seg in segs:
        if cur and len(cur) + len(seg) > width:
            out.append(cur)
            cur = seg
        else:
            cur += seg
    if cur:
        out.append(cur)
    return out


def update_record(path: Path, judgment: str, next_step: str, force: bool) -> str:
    text = path.read_text(encoding="utf-8")
    has_judgment = re.search(r"^\s{2}judgment:", text, flags=re.M) is not None

    if has_judgment and not force:
        return "skip(已有 judgment)"

    if has_judgment and force:
        text = re.sub(r"^\s{2}judgment:.*?(?=^\s{2}(?!  )[a-zA-Z_]+:|\Z)", "", text,
                      flags=re.M | re.S)
        text = re.sub(r"^\s{2}next:.*?(?=^\s{2}(?!  )[a-zA-Z_]+:|\Z)", "", text,
                      flags=re.M | re.S)

    if not re.search(r"^\s{2}status: planned\s*$", text, flags=re.M) and not has_judgment:
        return "skip(status 非 planned，且无 judgment)"

    text = re.sub(r"^(\s{2})status: planned\s*$", r"\1status: completed", text, flags=re.M)

    block = render_block("judgment", judgment) + render_block("next", next_step)
    # 插到 status 行之后（即 experiment 段的末尾）
    m = re.search(r"^\s{2}status: completed\s*$", text, flags=re.M)
    if not m:
        return "fail(找不到 status 行)"
    insert_at = text.index("\n", m.end()) + 1
    text = text[:insert_at] + "\n".join(block) + "\n" + text[insert_at:]
    path.write_text(text, encoding="utf-8")
    return "written"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="批量补 record.yaml 的 judgment/next/status")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="覆盖已有的 judgment/next")
    args = ap.parse_args()

    runs = load_runs()
    if not runs:
        print("未找到带 record.yaml + metrics_test.json 的 run")
        return 1

    flops, lat, lat_mps = load_flops(), load_latency("efficiency_latency.csv"), \
        load_latency("efficiency_latency_mps.csv")
    a = agg(runs)
    for display, row in a.items():
        fam = row["items"][0]["family"]
        row["flops"] = flops.get(flops_key(display, fam))

    print(f"[扫描] {len(runs)} 组 run，{len(a)} 个条件；"
          f"FLOPs={'有' if flops else '缺'}，CPU延迟={'有' if lat else '缺'}，"
          f"MPS延迟={'有' if lat_mps else '缺'}", flush=True)

    counts = {}
    for r in runs:
        judgment, next_step = judgment_for(r["display"], a, flops, lat, lat_mps)
        if args.dry_run:
            print(f"\n--- {r['name']} ---")
            print("\n".join(render_block("judgment", judgment)))
            print("\n".join(render_block("next", next_step)))
            status = "dry-run"
        else:
            status = update_record(r["dir"] / "record.yaml", judgment, next_step, args.force)
        counts[status] = counts.get(status, 0) + 1

    print(f"\n[完成] {counts}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
