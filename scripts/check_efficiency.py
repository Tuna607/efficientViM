# -*- coding: utf-8 -*-
"""效率统计：参数量 / FLOPs / 延迟与吞吐（回答假设 H3 的数据来源）。

口径（三个模型完全一致，否则数字不可比——指导书点名风险）：
- 输入固定 64×64、fp32、eval 模式、batch 见参数；
- FLOPs：`torch.utils.flop_counter.FlopCounterMode` 单张前向统计，口径为 2×MAC
  （与 fvcore/thop 一致，conv/matmul/bmm/sdpa 计入；官方 model.flops() 硬编码
  cuda，MPS/CPU 机器不可用，故在此自实现，见交接文档 §3.7）；
- 延迟：预热 `--warmup` 次（默认 50，指导书建议 50–100）后测 `--reps` 次（默认 50），
  取中位数与均值；`--repeat N` 把整轮测量重复 N 次并取各轮中位数的中位数，
  同时记录轮间极差（CPU 桌面机单轮漂移可达 ±30%，正式数字用 `--repeat 3`）；
- 显存峰值：`peak_mem_MB` 仅在 CUDA 下给出（torch.cuda.max_memory_allocated）；
  MPS 无对应 API（平台硬限制）。`--mem-proxy` 在 CPU 上用 psutil 记录进程 RSS
  在推理期间的峰值增量，作为"谁更吃内存"的**相对代理**，不可当显存绝对值引用。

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
                    batch_size: int, warmup: int, reps: int,
                    repeat: int = 1) -> Dict[str, float]:
    """固定 batch 的推理延迟（ms/次前向）与吞吐（img/s）。

    repeat > 1 时整轮测量重复 repeat 次，取各轮中位数的中位数作为最终值，
    并把轮间极差记入 latency_ms_range。原因：Windows 桌面机受后台进程/降频影响，
    单轮中位数在相邻两次运行间可漂移 ±30%（实测 EfficientViM 11.77～19.01 ms），
    单次结果不足以支撑报告结论；多轮重复是可复现的最低要求。
    """
    model.eval()
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    all_times: List[float] = []
    per_repeat_med: List[float] = []
    with torch.no_grad():
        for _ in range(warmup):                      # 预热：触发算子选择/缓存
            model(x)
        _sync(device)
        for _ in range(max(1, repeat)):
            times: List[float] = []
            for _ in range(reps):
                t0 = time.perf_counter()
                model(x)
                _sync(device)
                times.append((time.perf_counter() - t0) * 1000.0)
            all_times.extend(times)
            per_repeat_med.append(statistics.median(times))
    med_ms = statistics.median(per_repeat_med)
    return {
        "batch_size": batch_size,
        "latency_ms_median": med_ms,
        "latency_ms_mean": statistics.fmean(all_times),
        "latency_ms_std": statistics.stdev(all_times) if len(all_times) > 1 else 0.0,
        "latency_ms_range": (max(per_repeat_med) - min(per_repeat_med))
                            if len(per_repeat_med) > 1 else 0.0,
        "throughput_img_s": batch_size / (med_ms / 1000.0),
        "repeat": max(1, repeat),
    }


def peak_rss_mb(model: nn.Module, img_size: int, batch_size: int,
                reps: int = 20) -> Optional[float]:
    """CPU 侧"峰值内存"代理：进程 RSS 在推理期间的增量（MB）。

    显存峰值在 MPS 上无 API（torch.mps 无 max_memory_allocated），CUDA 机器才能
    直接读。作为替代，在 CPU 上测同一进程推理前后 RSS 的峰值增量：口径是
    "激活值 + 输入张量的峰值占用"，与显存语义接近但不含 allocator 碎片与显存池，
    只能作为相对比较（谁更吃内存），不能当成显存绝对值写进报告。
    """
    try:
        import os

        import psutil
    except ImportError:
        return None
    proc = psutil.Process(os.getpid())
    model.eval()                     # 必须 eval：train 模式 batch=1 在 1×1 特征上 BN 会崩（README 已知问题）
    x = torch.randn(batch_size, 3, img_size, img_size)
    # 基线必须在**第一次前向之前**采样：PyTorch 的 CPU 分配器会复用已释放的块，
    # 若在预热之后再取基线，推理期间的增量会被算成 0（实测踩过）。
    base = proc.memory_info().rss
    peak = base
    with torch.no_grad():
        for _ in range(3):                           # 预热，同时完成首轮分配
            model(x)
            peak = max(peak, proc.memory_info().rss)
        for _ in range(max(1, reps)):
            model(x)
            peak = max(peak, proc.memory_info().rss)
    return (peak - base) / 1024 ** 2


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
    ap.add_argument("--warmup", type=int, default=50,
                    help="预热次数（默认 50，与报告 4.5 节声明的口径一致；指导书建议 50–100）")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--repeat", type=int, default=1,
                    help="整轮测量重复次数，取各轮中位数的中位数（抖动大时用 3）")
    ap.add_argument("--mem-proxy", action="store_true",
                    help="追加 CPU 进程 RSS 峰值增量（显存峰值的代理口径，仅相对可比）")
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

    if args.mem_proxy:
        if device.type != "cpu":
            print("[跳过] --mem-proxy 仅实现 CPU 侧（进程 RSS）；CUDA 请直接用 peak_mem_MB")
        else:
            import csv
            mem_rows = []
            for spec in SPECS:
                model = build_model(num_classes=100, **spec["build"]).to(device)
                mb = peak_rss_mb(model, args.img_size, 1)
                mem_rows.append({"display": spec["display"], "key": spec["key"],
                                 "device": str(device), "img_size": args.img_size,
                                 "batch_size": 1,
                                 "mem_proxy_MB": round(mb, 1) if mb is not None else "",
                                 "note": "进程 RSS 峰值增量（激活值口径，非显存绝对值）"})
                print(f"  {spec['display']:38s} RSS 峰值增量="
                      f"{mb:.1f} MB（CPU 代理口径，batch=1）", flush=True)
                del model
            mem_path = args.out_dir / "efficiency_mem_proxy.csv"
            with mem_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(mem_rows[0].keys()))
                w.writeheader()
                w.writerows(mem_rows)
            print(f"[写出] {mem_path}")

    if args.latency:
        rows = []
        for spec in SPECS:
            model = build_model(num_classes=100, **spec["build"]).to(device)
            for bs in args.batches:
                stat = measure_latency(model, args.img_size, device, bs,
                                       args.warmup, args.reps, args.repeat)
                stat.update({"display": spec["display"], "key": spec["key"],
                             "device": str(device), "img_size": args.img_size,
                             "warmup": args.warmup, "reps": args.reps,
                             "peak_mem_MB": peak_mem_mb(device)})
                rows.append(stat)
                print(f"  {spec['display']:38s} bs={bs:3d}  "
                      f"median={stat['latency_ms_median']:8.2f}ms  "
                      f"throughput={stat['throughput_img_s']:8.1f} img/s"
                      + (f"  轮间极差={stat['latency_ms_range']:.2f}ms"
                         if args.repeat > 1 else ""), flush=True)
            del model
        csv_path = args.out_dir / "efficiency_latency.csv"
        fields = ["display", "key", "device", "img_size", "batch_size",
                  "latency_ms_median", "latency_ms_mean", "latency_ms_std",
                  "latency_ms_range", "throughput_img_s", "peak_mem_MB",
                  "warmup", "reps", "repeat"]
        import csv
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"[写出] {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
