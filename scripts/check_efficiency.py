# -*- coding: utf-8 -*-
"""效率统计：参数量 / FLOPs / 延迟与吞吐（回答假设 H3 的数据来源）。

口径（三个模型完全一致，否则数字不可比——指导书点名风险）：
- 输入固定 64×64、fp32、eval 模式、batch 见参数；
- FLOPs：`torch.utils.flop_counter.FlopCounterMode` 单张前向统计，口径为 2×MAC
  （与 fvcore/thop 一致，conv/matmul/bmm/sdpa 计入；官方 model.flops() 硬编码
  cuda，MPS/CPU 机器不可用，故在此自实现，见交接文档 §3.7）；
- 延迟：预热 `--warmup` 次（默认 20）后测 `--reps` 次（默认 50），取中位数与均值，
  每次前向之间不做设备同步的补偿（CPU/MPS 上以 time.perf_counter 计时）；
- 显存峰值：本机无 GPU，`peak_mem_MB` 仅在 CUDA 下给出（torch.cuda.max_memory_allocated），
  其余设备留空并由训练机器补测（交接文档 §5-B6）。

输出（experiments/summary/）：
    efficiency_params_flops.json   参数量/FLOPs（summarize_results.py 会回填 FLOPs 列）
    efficiency_latency.csv         batch-1 延迟 + 多 batch 吞吐（--latency 时）

用法：
    python scripts/check_efficiency.py                  # 参数量 + FLOPs
    python scripts/check_efficiency.py --latency        # 追加延迟/吞吐测量
    python scripts/check_efficiency.py --device cpu --threads 4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import build_model  # noqa: E402
from src.models.baselines import count_parameters  # noqa: E402

DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "summary"

# 待统计的 5 个条件（主实验 3 + 消融 2），key 与 summarize_results.py 的
# f"{family}:{hsm_mode}" 对齐，用于把 FLOPs 回填进汇总表。
SPECS = [
    {"key": "resnet18:-", "display": "ResNet-18",
     "build": dict(model_name="resnet18")},
    {"key": "mobilenetv3:-", "display": "MobileNetV3-Small",
     "build": dict(model_name="mobilenetv3_small")},
    {"key": "efficientvim:hsm", "display": "EfficientViM-M1 (hsm)",
     "build": dict(model_name="efficientvim_m1", hsm_mode="hsm")},
    {"key": "efficientvim:none", "display": "EfficientViM-M1 (α: no HSM)",
     "build": dict(model_name="efficientvim_m1", hsm_mode="none")},
    {"key": "efficientvim:uniform_state", "display": "EfficientViM-M1 (β: uniform state)",
     "build": dict(model_name="efficientvim_m1", hsm_mode="uniform_state")},
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def count_flops(model: nn.Module, img_size: int, device: torch.device) -> Optional[int]:
    """单张前向 FLOPs（2×MAC 口径）。未注册的算子不计入，返回值附带说明。"""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception as exc:  # pragma: no cover - 旧版 torch
        print(f"  [警告] 当前 torch 无 flop_counter，跳过 FLOPs：{exc}")
        return None
    x = torch.randn(1, 3, img_size, img_size, device=device)
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return int(fc.get_total_flops())


def measure_latency(model: nn.Module, img_size: int, device: torch.device,
                    batch_size: int, warmup: int, reps: int) -> Dict[str, float]:
    """固定 batch 的推理延迟（ms/次前向）与吞吐（img/s）。"""
    model.eval()
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):                      # 预热：触发算子选择/缓存
            model(x)
        _sync(device)
        times: List[float] = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model(x)
            _sync(device)
            times.append((time.perf_counter() - t0) * 1000.0)
    med_ms = statistics.median(times)
    return {
        "batch_size": batch_size,
        "latency_ms_median": med_ms,
        "latency_ms_mean": statistics.fmean(times),
        "latency_ms_std": statistics.stdev(times) if len(times) > 1 else 0.0,
        "throughput_img_s": batch_size / (med_ms / 1000.0),
    }


def peak_mem_mb(device: torch.device) -> Optional[float]:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1024 ** 2
    return None


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="参数量 / FLOPs / 延迟吞吐统计")
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | mps（默认 cpu）")
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU 线程数（0=不改，>0 时 torch.set_num_threads）")
    ap.add_argument("--latency", action="store_true", help="追加延迟/吞吐测量")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64],
                    help="延迟测的 batch 列表（batch-1 = H3 关心的单图延迟）")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    print(f"[环境] device={device}  torch={torch.__version__}  "
          f"threads={torch.get_num_threads()}  img={args.img_size}×{args.img_size}", flush=True)

    models: List[dict] = []
    for spec in SPECS:
        model = build_model(num_classes=100, **spec["build"]).to(device)
        n_params = count_parameters(model)
        # HSM 混合器单独计数（假设 H2 要看"增益能否仅由参数量解释"）
        hsm_params = sum(p.numel() for n, p in model.named_parameters() if "mixer" in n)
        flops = count_flops(model, args.img_size, device)
        row = {
            "key": spec["key"], "display": spec["display"],
            "params_total": n_params, "params_M": n_params / 1e6,
            "params_hsm": hsm_params,
            "params_nohsm_M": (n_params - hsm_params) / 1e6,
            "flops": flops, "flops_M": (flops / 1e6 if flops else None),
            "flops_G": (flops / 1e9 if flops else None),
            "img_size": args.img_size, "device": str(device),
        }
        models.append(row)
        flops_s = f"{row['flops_G']:.3f}G" if flops else "n/a"
        print(f"  {spec['display']:38s} params={row['params_M']:.3f}M  "
              f"（HSM 部分 {hsm_params/1e6:.3f}M）  FLOPs={flops_s}", flush=True)
        del model

    args.out_dir.mkdir(parents=True, exist_ok=True)
    flops_path = args.out_dir / "efficiency_params_flops.json"
    payload = {"img_size": args.img_size, "device": str(device),
               "flops_convention": "2xMAC, torch.utils.flop_counter (conv/matmul/bmm/sdpa)",
               "models": models}
    flops_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[写出] {flops_path}")

    if args.latency:
        rows = []
        for spec in SPECS:
            model = build_model(num_classes=100, **spec["build"]).to(device)
            for bs in args.batches:
                stat = measure_latency(model, args.img_size, device, bs,
                                       args.warmup, args.reps)
                stat.update({"display": spec["display"], "key": spec["key"],
                             "device": str(device), "img_size": args.img_size,
                             "warmup": args.warmup, "reps": args.reps,
                             "peak_mem_MB": peak_mem_mb(device)})
                rows.append(stat)
                print(f"  {spec['display']:38s} bs={bs:3d}  "
                      f"median={stat['latency_ms_median']:8.2f}ms  "
                      f"throughput={stat['throughput_img_s']:8.1f} img/s", flush=True)
            del model
        csv_path = args.out_dir / "efficiency_latency.csv"
        fields = ["display", "key", "device", "img_size", "batch_size",
                  "latency_ms_median", "latency_ms_mean", "latency_ms_std",
                  "throughput_img_s", "peak_mem_MB", "warmup", "reps"]
        import csv
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"[写出] {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
