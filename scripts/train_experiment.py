"""阶段 5 实验训练入口：一份 YAML 配置 → 训练 → 测试集评估 → 实验记录。

用法：
    python scripts/train_experiment.py configs/efficientvim_m1.yaml
    python scripts/train_experiment.py configs/efficientvim_m1.yaml --seed 2024
    python scripts/train_experiment.py configs/efficientvim_m1.yaml --smoke   # 合成数据冒烟

流程（docs/model-design.md §3/§6 与队友数据模块约定）：
1. 读 YAML（configs/experiment_template.yaml 的实例）；
2. CIFAR100DataModule：统一划分（experiments/splits 索引锁定）+ 统一增强；
3. build_model + 官方超参骨架优化器（AdamW）+ 每 epoch cosine 退火含 warmup
   （官方为逐步 timm cosine；本项目 engine 为每 epoch step() 契约，按 epoch 等价实现）；
4. src.engine.fit：逐 epoch CSV 日志 + 最佳 checkpoint（val_loss 最低）
   + 断点续训快照 last.pt（每 epoch 重写，training.resume 可恢复续训）
   + 可选 patience 早停（training.patience，默认不启用）；
5. 任一 epoch 出现非有限损失 → 立即中止并给出 BN γ 诊断提示（已知失稳现象，
   docs/model-design.md §6；正式 batch≥64 预期不发生，发生即需人工复核）；
6. evaluate_model 测试集全量评估 → metrics_test.json；
7. BN γ 统计（LayerScale 预热期失稳监测）→ bn_gamma_stats.json；
8. record.yaml：config/git commit/命令/输出物清单（指导书"每次实验必须记录"）。

--smoke：不触数据模块，合成 TensorDataset 小样本在 CPU 上走通全链路（秒级）。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import CIFAR100DataModule
from src.engine import fit
from src.evaluation import evaluate_model
from src.models import build_model


# ---------------------------------------------------------------------------
# 配置与优化器
# ---------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section in ("experiment", "model", "data", "optimizer", "training"):
        if section not in cfg:
            raise ValueError(f"配置缺少 {section} 段：{path}")
    return cfg


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(cfg_opt: dict, model: nn.Module) -> nn.Module:
    name = str(cfg_opt["name"]).lower()
    lr = float(cfg_opt["lr"])
    wd = float(cfg_opt["weight_decay"])
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=wd,
            betas=tuple(cfg_opt.get("betas", (0.9, 0.999))),
            eps=float(cfg_opt.get("eps", 1e-8)))
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, weight_decay=wd, momentum=0.9, nesterov=True)
    raise ValueError(f"不支持的 optimizer.name: {name}（支持 adamw / sgd）")


def build_scheduler(optimizer, cfg_train: dict):
    """每 epoch cosine 退火含线性 warmup（epoch 为单位）。

    engine 契约：epoch1 用构造后的初始 lr（= fn(0)），此后每 epoch 验证后
    step() 一次 ⇒ epoch k（1 起）用 fn(k-1)。与官方 warmup_prefix cosine 等价。
    """
    import math

    epochs = int(cfg_train["epochs"])
    warmup = int(cfg_train.get("warmup_epochs", 0))
    base = float(cfg_train.get("lr", optimizer.param_groups[0]["lr"]))
    warmup_lr = float(cfg_train.get("warmup_lr", base * 0.001))
    min_lr = float(cfg_train.get("min_lr", base * 0.05))

    def fn(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return (warmup_lr + (base - warmup_lr) * epoch / warmup) / base
        t = (epoch - warmup) / max(epochs - warmup, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
        return (min_lr + (base - min_lr) * cosine) / base

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


# ---------------------------------------------------------------------------
# BN γ 统计与非有限损失诊断
# ---------------------------------------------------------------------------

def _bn_gamma_stats(model: nn.Module) -> dict:
    """收集全部 BatchNorm 层的 γ（weight）统计，监测 LayerScale 预热期失稳。"""
    stats = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) \
                and mod.weight is not None:
            w = mod.weight.detach().float().cpu()
            stats[name] = {
                "mean": w.mean().item(), "std": w.std().item(),
                "max": w.max().item(), "min": w.min().item(),
            }
    return stats


def _check_finite(record: dict) -> None:
    bad = [k for k in ("train_loss", "val_loss", "train_top1", "val_top1")
           if not math.isfinite(record[k])]
    if bad:
        raise RuntimeError(
            f"epoch={record['epoch']} 出现非有限指标（字段：{', '.join(bad)}）。"
            "已知现象：LayerScale 预热期 BN γ 失稳 → eval 前向溢出（docs/"
            "model-design.md §6）。请检查 bn_gamma_stats 是否异常、批量大小是否≥64，"
            "必要时降 lr 或增大 warmup 后重试。CSV 日志与已保存 checkpoint 保留原样。")


# ---------------------------------------------------------------------------
# 冒烟数据
# ---------------------------------------------------------------------------

def _smoke_loaders(img_size: int, batch_size: int) -> tuple:
    g = torch.Generator().manual_seed(0)
    images = torch.randn(16, 3, img_size, img_size, generator=g)
    targets = torch.randint(0, 100, (16,), generator=g)
    train = DataLoader(TensorDataset(images, targets), batch_size=batch_size)
    val = DataLoader(TensorDataset(images, targets), batch_size=batch_size)
    return train, val


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="按 YAML 配置跑一次完整实验")
    parser.add_argument("config", type=Path, help="configs/ 下的实验 YAML")
    parser.add_argument("--seed", type=int, default=None,
                        help="覆盖 training.seeds[0]（多种子=多次运行）")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--device", default=None, help="覆盖 training.device")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="输出目录（默认 experiments/runs/<experiment.id>）")
    parser.add_argument("--smoke", action="store_true",
                        help="合成数据冒烟：不下载 CIFAR-100，CPU 小样本走通全链路")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["training"]["seeds"][0])
    epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    device = resolve_device(args.device or cfg["training"].get("device", "auto"))
    exp_id = cfg["experiment"]["id"]
    # 实际种子写入实验 ID（模板命名 P1_..._seed<种子>）：--seed 覆盖时
    # 避免多种子结果写进同一目录互相覆盖
    exp_id = re.sub(r"_seed\d+$", f"_seed{seed}", exp_id)
    if args.smoke:
        exp_id += "_smoke"
    out_dir = args.output_dir or (PROJECT_ROOT / "experiments" / "runs" / exp_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 指导书要求四类种子全设：PyTorch(/CUDA) + Python random + NumPy
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    print(f"[实验] {exp_id}  seed={seed}  epochs={epochs}  device={device}"
          f"{'  (smoke)' if args.smoke else ''}", flush=True)

    # ---- 模型 ----
    model_cfg = dict(cfg["model"])
    model = build_model(
        model_cfg["name"], num_classes=int(model_cfg["num_classes"]),
        pretrained=bool(model_cfg.get("pretrained", False)),
        hsm_mode=str(model_cfg.get("hsm_mode", "hsm")))
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    hsm_mode = str(model_cfg.get("hsm_mode", "hsm"))
    print(f"[模型] {model_cfg['name']}  hsm_mode={hsm_mode}  参数量 {n_params/1e6:.2f}M",
          flush=True)

    # ---- 数据 ----
    data_cfg = cfg["data"]
    if args.smoke:
        train_loader, val_loader = _smoke_loaders(
            int(data_cfg["img_size"]), min(int(data_cfg["batch_size"]), 8))
        test_loader = val_loader
    else:
        dm = CIFAR100DataModule(
            data_root=data_cfg["data_root"], split_dir=data_cfg["split_dir"],
            seed=int(data_cfg["split_seed"]), val_ratio=float(data_cfg["val_ratio"]),
            img_size=int(data_cfg["img_size"]), batch_size=int(data_cfg["batch_size"]),
            num_workers=int(data_cfg["num_workers"]),
            train_aug=tuple(data_cfg.get("train_aug", ("random_crop", "horizontal_flip"))),
            mean=data_cfg.get("mean"), std=data_cfg.get("std"))
        dm.prepare()
        train_loader, val_loader, test_loader = (
            dm.train_loader(), dm.val_loader(), dm.test_loader())
        s = dm.summary()
        print(f"[数据] train={s['n_train']} val={s['n_val']} test={s['n_test']}"
              f"  img_size={data_cfg['img_size']}", flush=True)

    # ---- 优化器 / 调度器 / 损失 ----
    optimizer = build_optimizer(cfg["optimizer"], model)
    scheduler = build_scheduler(optimizer, {**cfg["training"], "lr": cfg["optimizer"]["lr"],
                                            "epochs": epochs})
    label_smoothing = float(cfg["training"].get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # ---- 训练 ----
    resume_cfg = str(cfg["training"].get("resume") or "").strip()
    resume_from = Path(resume_cfg) if resume_cfg else None
    patience_cfg = cfg["training"].get("patience")
    patience = int(patience_cfg) if patience_cfg is not None else None
    history = fit(model, train_loader, val_loader, criterion, optimizer, device,
                  epochs=epochs, scheduler=scheduler,
                  log_path=out_dir / "log.csv",
                  best_ckpt_path=out_dir / "best.pt",
                  last_ckpt_path=out_dir / "last.pt",
                  resume_from=resume_from,
                  patience=patience)
    if not history:
        raise RuntimeError(
            f"resume 无剩余 epoch 可训练：快照已达到目标轮数 epochs={epochs}"
            f"（resume_from={resume_from}）；如需继续训练请调大 --epochs")
    for record in history:
        _check_finite(record)  # 任一 epoch 非有限 → 中止（不静默继续烧机时）
    last = history[-1]
    if last["epoch"] < epochs:
        print(f"[早停] patience={patience}：val_loss 连续无刷新最佳，"
              f"在 epoch{last['epoch']} 提前终止（目标 {epochs}）", flush=True)
    print(f"[训练完成] train_top1={last['train_top1']:.4f} val_top1={last['val_top1']:.4f}"
          f"  最佳 val_loss={min(h['val_loss'] for h in history):.4f}", flush=True)

    # ---- BN γ 统计（失稳监测）----
    gamma = _bn_gamma_stats(model)
    gamma_out = {"seed": seed, "epochs": epochs, "layers": gamma,
                 "gamma_max_overall": max((s["max"] for s in gamma.values()), default=0.0)}
    (out_dir / "bn_gamma_stats.json").write_text(
        json.dumps(gamma_out, ensure_ascii=False, indent=2), encoding="utf-8")
    flagged = [n for n, s in gamma.items() if s["max"] > 10.0]
    print(f"[BN γ] 层数={len(gamma)}  全局 max={gamma_out['gamma_max_overall']:.3f}"
          + (f"  ⚠ {len(flagged)} 层 γ>10：{flagged[:5]}{'…' if len(flagged) > 5 else ''}"
             if flagged else "（无 γ>10 层，预热期失稳未出现）"), flush=True)

    # ---- 测试集评估（用最佳 checkpoint 权重）----
    best = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(best["model_state_dict"])
    metrics = evaluate_model(model, test_loader, device=device,
                             num_classes=int(cfg["model"]["num_classes"]),
                             top_k_errors=None)
    metrics_serializable = {
        "num_samples": metrics["num_samples"],
        "top1": metrics["top1"], "top5": metrics["top5"],
        "macro_accuracy": metrics["macro_accuracy"],
        "per_class_accuracy": {str(i): float(a) for i, a in
                               enumerate(metrics["per_class_accuracy"])},
        "best_epoch": best["epoch"], "best_val_loss": float(best["best_val_loss"]),
    }
    (out_dir / "metrics_test.json").write_text(
        json.dumps(metrics_serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[测试集] top1={metrics['top1']:.4f} top5={metrics['top5']:.4f}"
          f"  （载入 epoch{best['epoch']} 最佳权重）", flush=True)

    # ---- 实验记录（指导书：每次实验必须记录）----
    def _git_commit() -> str:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return "unknown"

    record = {
        "experiment": {**cfg["experiment"], "id": exp_id},
        "model": model_cfg,
        "data": data_cfg,
        "optimizer": cfg["optimizer"],
        "training": {**cfg["training"], "epochs": epochs},
        "run": {
            "seed": seed, "device": str(device),
            "num_params": n_params,
            "git_commit": _git_commit(),
            "command": " ".join(["python"] + sys.argv),
            "config_path": str(args.config),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "outputs": ["log.csv", "best.pt", "last.pt", "metrics_test.json",
                        "bn_gamma_stats.json", "record.yaml"],
            "final_train_top1": last["train_top1"],
            "final_val_top1": last["val_top1"],
            "test_top1": metrics["top1"], "test_top5": metrics["top5"],
            "best_epoch": best["epoch"],
        },
    }
    (out_dir / "record.yaml").write_text(
        yaml.safe_dump(record, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"[记录] {out_dir / 'record.yaml'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
