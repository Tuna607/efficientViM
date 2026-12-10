# -*- coding: utf-8 -*-
"""把多次独立进程的延迟测量合并成一张正式表（取各进程中位数的中位数）。

为什么需要它：`check_efficiency.py --repeat N` 只能消除**同一进程内**的轮间抖动；
Windows 桌面机在不同进程之间仍有系统性差异（实测 ResNet-18 batch-1 的进程级中位数
在 5.43–9.49 ms 之间漂移，主因是 CPU 频率/后台占用不同）。报告里的延迟数字因此必须
是**多个独立进程 × 多轮**的中位，否则换个时间跑就复现不出来。

协议（写进报告 §4.5）：
    每个进程：--warmup 50 --reps 50 --repeat 3（进程内 3 轮）
    进程数：3（顺序执行，避免互相抢 CPU）
    合并：latency_ms_median = median(3 个进程的中位数)；throughput = batch / 该值
    附列 run_spread_ms = 进程间极差，用来说明该数字的稳定程度

用法：
    python scripts/merge_latency_runs.py out.csv in1.csv in2.csv in3.csv
    # 默认写 experiments/summary/efficiency_latency.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "experiments" / "summary" / "efficiency_latency.csv"

FIELDS = ["display", "key", "device", "img_size", "batch_size",
          "latency_ms_median", "latency_ms_mean", "latency_ms_std",
          "latency_ms_range", "run_spread_ms", "throughput_img_s",
          "peak_mem_MB", "warmup", "reps", "repeat", "process_runs"]


def load(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser(description="合并多进程延迟测量（取中位数）")
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    tables = [load(p) for p in args.inputs]
    key = lambda r: (r["display"], int(r["batch_size"]))  # noqa: E731

    base: Dict[tuple, List[dict]] = {}
    for t in tables:
        for r in t:
            base.setdefault(key(r), []).append(r)

    rows = []
    for (display, bs), group in base.items():
        meds = [float(r["latency_ms_median"]) for r in group]
        med = statistics.median(meds)
        first = group[0]
        rows.append({
            "display": display, "key": first["key"], "device": first["device"],
            "img_size": first["img_size"], "batch_size": bs,
            "latency_ms_median": round(med, 3),
            "latency_ms_mean": round(statistics.fmean(
                float(r["latency_ms_mean"]) for r in group), 3),
            "latency_ms_std": round(statistics.fmean(
                float(r["latency_ms_std"]) for r in group), 3),
            "latency_ms_range": round(statistics.fmean(
                float(r.get("latency_ms_range") or 0) for r in group), 3),
            "run_spread_ms": round(max(meds) - min(meds), 3),
            "throughput_img_s": round(bs / (med / 1000.0), 1),
            "peak_mem_MB": first.get("peak_mem_MB", ""),
            "warmup": first["warmup"], "reps": first["reps"],
            "repeat": first.get("repeat", "1"), "process_runs": len(group),
        })

    order = ["ResNet-18", "MobileNetV3-Small", "EfficientViM-M1 (hsm)",
             "EfficientViM-M1 (α: no HSM)", "EfficientViM-M1 (β: uniform state)"]
    rows.sort(key=lambda r: (order.index(r["display"]) if r["display"] in order else 99,
                             r["batch_size"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"[合并] {len(tables)} 个进程 × {len(rows)} 行 → {args.out}")
    for r in rows:
        print(f"  {r['display']:38s} bs={r['batch_size']:3d}  "
              f"{r['latency_ms_median']:7.2f} ms  进程间极差 {r['run_spread_ms']:.2f} ms  "
              f"{r['throughput_img_s']:8.1f} img/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
