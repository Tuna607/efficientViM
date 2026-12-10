# -*- coding: utf-8 -*-
"""补齐评估产物：混淆矩阵 + 高置信错误样本 + 全量预测概率（队友复核缺口 §8-1）。

背景：metrics_test.json 只存了逐类准确率；best.pt 因体积不入库，混淆矩阵与
错误样本分析必须由持有权重的训练机执行一次纯推理评估后落盘。

对 experiments/runs/ 下每个含 best.pt 的 run 目录：
1. 读 record.yaml 恢复模型构建参数（name / hsm_mode / num_classes）与数据配置；
2. CIFAR100DataModule 重建统一测试集（与训练同划分索引，不打乱）；
3. evaluate_model(..., keep_predictions=True)：纯推理，返回混淆矩阵、
   按置信度排序的全部误分类样本、全量 softmax 概率；
4. 一致性校验：重算 top1 必须与 metrics_test.json 逐位一致（同权重同数据，
   eval 模式确定性前向），不一致立即报错；
5. 落盘（写入 run 目录）：
   - confusion_matrix.json : 计数矩阵 + 按真实类归一化矩阵（fig 热图直接可用）
   - error_cases.json      : 全部误分类 {index,true,pred,prob,true_prob}
   - predictions.npz       : probs [N,C] + targets [N]（校准/分位分析用；
                             压缩后每组约 0.3–0.6 MB，.gitignore 白名单放行入库）

用法：python scripts/dump_eval_artifacts.py [--device mps]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import CIFAR100DataModule          # noqa: E402
from src.evaluation import evaluate_model        # noqa: E402
from src.models import build_model               # noqa: E402

RUNS_DIR = PROJECT_ROOT / "experiments" / "runs"


def process_run(run_dir: Path, device: torch.device) -> dict:
    record = yaml.safe_load((run_dir / "record.yaml").read_text(encoding="utf-8"))
    model_cfg = record["model"]
    data_cfg = record["data"]

    # ---- 数据：统一划分的测试集 ----
    dm = CIFAR100DataModule(
        data_root=str((PROJECT_ROOT / data_cfg["data_root"]).resolve()),
        split_dir=str((PROJECT_ROOT / data_cfg["split_dir"]).resolve()),
        seed=int(data_cfg["split_seed"]), val_ratio=float(data_cfg["val_ratio"]),
        img_size=int(data_cfg["img_size"]), batch_size=int(data_cfg["batch_size"]),
        num_workers=0,
        train_aug=tuple(data_cfg.get("train_aug", ())),
        mean=data_cfg.get("mean"), std=data_cfg.get("std"))
    dm.prepare()
    test_loader = dm.test_loader()

    # ---- 模型：best.pt 权重 ----
    num_classes = int(model_cfg["num_classes"])
    model = build_model(model_cfg["name"], num_classes=num_classes,
                        pretrained=False,
                        hsm_mode=str(model_cfg.get("hsm_mode", "hsm")))
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    # ---- 纯推理评估 ----
    result = evaluate_model(model, test_loader, device=device,
                            num_classes=num_classes, top_k_errors=None,
                            keep_predictions=True)

    # ---- 一致性校验（同权重同数据应逐位复现）----
    metrics_path = run_dir / "metrics_test.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if abs(result["top1"] - metrics["top1"]) > 1e-9:
        raise RuntimeError(
            f"{run_dir.name}: 重算 top1={result['top1']:.6f} 与 "
            f"metrics_test.json top1={metrics['top1']:.6f} 不一致，中止写出")

    # ---- 落盘 ----
    cm = result["confusion_matrix"]              # [C,C] int64，行=真实类
    denom = cm.sum(axis=1, keepdims=True)
    row_norm = np.divide(cm, denom, out=np.zeros_like(cm, dtype=np.float64),
                         where=denom > 0)
    (run_dir / "confusion_matrix.json").write_text(json.dumps({
        "num_classes": num_classes, "num_samples": result["num_samples"],
        "top1": result["top1"], "top5": result["top5"],
        "counts": cm.tolist(), "row_normalized": row_norm.tolist(),
    }, ensure_ascii=False), encoding="utf-8")

    cases = result["error_cases"]
    (run_dir / "error_cases.json").write_text(json.dumps({
        "num_samples": result["num_samples"], "num_errors": len(cases),
        "cases": cases,
    }, ensure_ascii=False), encoding="utf-8")

    preds = result["predictions"]
    np.savez_compressed(run_dir / "predictions.npz",
                        probs=preds["probs"], targets=preds["targets"])

    return {"run": run_dir.name, "top1": result["top1"],
            "num_errors": len(cases),
            "max_wrong_prob": max((c["prob"] for c in cases), default=0.0)}


def main() -> int:
    ap = argparse.ArgumentParser(description="补齐混淆矩阵/错误样本/全量概率产物")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    device = torch.device(args.device)

    run_dirs = sorted(p for p in RUNS_DIR.iterdir()
                      if p.is_dir() and (p / "best.pt").exists()
                      and (p / "record.yaml").exists())
    if not run_dirs:
        print("未找到含 best.pt + record.yaml 的 run 目录", flush=True)
        return 1
    print(f"[计划] {len(run_dirs)} 个 run，device={device}", flush=True)

    rows = []
    for i, rd in enumerate(run_dirs, 1):
        row = process_run(rd, device)
        rows.append(row)
        print(f"[{i:2d}/{len(run_dirs)}] {row['run']:52s} "
              f"top1={row['top1']:.4f}  错误样本={row['num_errors']:5d}  "
              f"最高错误置信度={row['max_wrong_prob']:.3f}", flush=True)

    print("\n[汇总] 全部 run 重算 top1 与 metrics_test.json 一致", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
