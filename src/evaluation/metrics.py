# -*- coding: utf-8 -*-
"""评测指标模块。

职责（模块 B 第二部分）：
1. Top-1（及 Top-5）准确率；
2. 每类准确率、宏平均准确率、混淆矩阵；
3. 错误案例接口（按置信度排序的误分类样本，为后续错误案例分析预留）；
4. 对统一格式模型输出的完整评估入口 evaluate_model。

统一接口约定 v1：
- 模型输出 logits [B, C]（未归一化），标签 targets [B]（int64，取值 [0, C)）。
- 纯函数在 CPU/GPU 张量上均可运行；evaluate_model 返回 numpy 结果，
  便于直接落盘为 JSON/CSV（指导书要求原始结果可追溯）。
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "accuracy",
    "per_class_accuracy",
    "confusion_matrix",
    "error_cases",
    "MetricAccumulator",
    "evaluate_model",
]


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def _check_inputs(logits: torch.Tensor, targets: torch.Tensor) -> None:
    if logits.ndim != 2:
        raise ValueError(f"logits 必须是 [B, C] 二维张量, 实际 shape={tuple(logits.shape)}")
    if targets.ndim != 1:
        raise ValueError(f"targets 必须是 [B] 一维张量, 实际 shape={tuple(targets.shape)}")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            f"logits 与 targets 的 batch 维度不一致: {logits.shape[0]} != {targets.shape[0]}"
        )
    if len(logits) == 0:
        raise ValueError("logits 不能为空（batch 大小至少为 1）")
    if targets.dtype not in (torch.int64, torch.int32):
        raise TypeError(f"targets 应为整型标签, 实际 dtype={targets.dtype}")


# ---------------------------------------------------------------------------
# 纯函数：单批计算
# ---------------------------------------------------------------------------

def accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: Sequence[int] = (1,),
) -> List[float]:
    """Top-k 准确率。

    参数
    ----
    logits : [B, C] 未归一化 logits（统一模型输出）。
    targets : [B] 类标签。
    topk : 需要统计的 k（如 (1,) 或 (1, 5)）。

    返回
    ----
    与 topk 等长的 float 列表（0~1），顺序与 topk 一致。
    """
    _check_inputs(logits, targets)
    maxk = max(topk)
    if maxk > logits.shape[1]:
        raise ValueError(f"topk={topk} 超过类别数 {logits.shape[1]}")
    if maxk <= 0:
        raise ValueError(f"topk 必须为正整数, 实际 {topk}")

    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    correct = pred.eq(targets.view(-1, 1))
    # 每个样本只要 top-k 里命中一次即算对（按样本 any，再取均值）
    return [correct[:, :k].any(dim=1).float().mean().item() for k in topk]


def per_class_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """每类准确率（召回率，即混淆矩阵对角 / 各类真实样本数）。

    返回 numpy 数组 [C]；某类在批内无样本时为 NaN（与 sklearn 约定一致），
    调用方可用 nanmean 等自行处理。
    """
    _check_inputs(logits, targets)
    num_classes = num_classes or int(logits.shape[1])
    if int(targets.max()) >= num_classes or int(targets.min()) < 0:
        raise ValueError(
            f"标签超出范围 [0, {num_classes}): min={int(targets.min())}, max={int(targets.max())}"
        )
    pred = logits.argmax(dim=1)
    correct = (pred == targets).cpu().numpy().astype(np.int64)
    targets_np = targets.cpu().numpy().astype(np.int64)
    per_cls_correct = np.bincount(targets_np[correct == 1], minlength=num_classes)
    per_cls_total = np.bincount(targets_np, minlength=num_classes)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (per_cls_correct / per_cls_total).astype(np.float64)


def confusion_matrix(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: Optional[int] = None,
    normalize: Optional[str] = None,
) -> np.ndarray:
    """混淆矩阵。

    参数
    ----
    logits / targets : 同 accuracy。
    num_classes : 类别数（默认取 logits 的 C）。
    normalize : None（计数）| "true"（按真实类归一化）| "pred"（按预测类归一化）。

    返回
    ----
    numpy [C, C] 矩阵，行=真实类，列=预测类。
    """
    _check_inputs(logits, targets)
    num_classes = num_classes or int(logits.shape[1])
    pred = logits.argmax(dim=1).cpu().numpy().astype(np.int64)
    tgt = targets.cpu().numpy().astype(np.int64)
    if int(tgt.max()) >= num_classes or int(tgt.min()) < 0:
        raise ValueError(
            f"标签超出范围 [0, {num_classes}): min={int(tgt.min())}, max={int(tgt.max())}"
        )
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (tgt, pred), 1)

    if normalize is None:
        return cm
    if normalize == "true":
        denom = cm.sum(axis=1, keepdims=True)
    elif normalize == "pred":
        denom = cm.sum(axis=0, keepdims=True)
    else:
        raise ValueError(f"normalize 只支持 None/'true'/'pred', 实际 {normalize}")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (cm / denom).astype(np.float64)


def error_cases(
    logits: torch.Tensor,
    targets: torch.Tensor,
    top_k: Optional[int] = None,
) -> List[Dict]:
    """提取误分类样本（错误案例分析接口）。

    参数
    ----
    logits / targets : 同 accuracy。
    top_k : 只返回置信度最高的前 k 个错误（None = 全部）。

    返回
    ----
    list[dict]，按预测置信度（softmax 概率）从高到低排序，每项字段：
    {"index": 批内样本序号, "true": 真实类, "pred": 预测类,
     "prob": 预测类置信度(0~1), "true_prob": 真实类置信度(0~1)}。
    """
    _check_inputs(logits, targets)
    probs = F.softmax(logits.float(), dim=1)
    pred = logits.argmax(dim=1)
    wrong_mask = (pred != targets).cpu().numpy()

    cases = []
    for i in np.nonzero(wrong_mask)[0]:
        p, t = int(pred[i]), int(targets[i])
        cases.append(
            {
                "index": int(i),
                "true": t,
                "pred": p,
                "prob": float(probs[i, p]),
                "true_prob": float(probs[i, t]),
            }
        )
    cases.sort(key=lambda c: c["prob"], reverse=True)
    return cases[:top_k] if top_k is not None else cases


# ---------------------------------------------------------------------------
# 累积器：跨批次聚合（验证/测试循环用）
# ---------------------------------------------------------------------------

class MetricAccumulator:
    """跨批次累积指标（内存占用与类别数成正比，与样本数无关）。

    用法::

        acc = MetricAccumulator(num_classes=100)
        for images, targets in loader:
            logits = model(images)
            acc.update(logits, targets)
        result = acc.compute()   # top1/top5/per_class/confusion_matrix/macro_acc
    """

    def __init__(self, num_classes: int = 100):
        self.num_classes = int(num_classes)
        self.reset()

    def reset(self) -> None:
        self._cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self._top1_correct = 0
        self._top5_correct = 0
        self._num_samples = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        _check_inputs(logits, targets)
        if int(logits.shape[1]) != self.num_classes:
            raise ValueError(
                f"logits 类别数 {int(logits.shape[1])} 与初始化 num_classes={self.num_classes} 不符"
            )
        self._cm += confusion_matrix(logits, targets, num_classes=self.num_classes)
        self._top1_correct += _count_topk_correct(logits, targets, k=1)
        # top5 在类别数 < 5 时退化为 top-C（小样本单测/二分类场景）
        self._top5_correct += _count_topk_correct(
            logits, targets, k=min(5, int(logits.shape[1]))
        )
        self._num_samples += int(logits.shape[0])

    def compute(self) -> Dict:
        if self._num_samples == 0:
            raise RuntimeError("尚未 update 任何样本，无法计算指标")
        n = self._num_samples
        with np.errstate(divide="ignore", invalid="ignore"):
            per_class = np.diag(self._cm) / np.maximum(self._cm.sum(axis=1), 1)
        per_class = per_class.astype(np.float64)
        per_class[self._cm.sum(axis=1) == 0] = np.nan  # 未出现类别标 NaN
        return {
            "num_samples": n,
            "top1": self._top1_correct / n,
            "top5": self._top5_correct / n,
            "per_class_accuracy": per_class,
            "macro_accuracy": float(np.nanmean(per_class)),
            "confusion_matrix": self._cm.copy(),
        }


def _count_topk_correct(logits: torch.Tensor, targets: torch.Tensor, k: int) -> int:
    if logits.shape[1] < k:
        raise ValueError(f"top{k} 超过类别数 {logits.shape[1]}")
    _, pred = logits.topk(k, dim=1, largest=True, sorted=True)
    return int(pred.eq(targets.view(-1, 1)).any(dim=1).sum().item())


# ---------------------------------------------------------------------------
# 完整评估入口
# ---------------------------------------------------------------------------

def evaluate_model(
    model: torch.nn.Module,
    data_loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    device: Optional[Union[str, torch.device]] = None,
    num_classes: int = 100,
    top_k_errors: Optional[int] = 50,
    keep_predictions: bool = False,
    progress: Union[bool, Callable[[int, int], None]] = False,
) -> Dict:
    """对统一格式模型做完整评估（val 或 test）。

    约定：模型输入 [B,3,H,W]、输出 [B,C] logits。若模型输出为元组
    （如蒸馏模式 (z, z_dist)），取第一个元素。

    返回 dict 字段：
    - num_samples / top1 / top5 / per_class_accuracy / macro_accuracy
      / confusion_matrix（均来自 MetricAccumulator）
    - error_cases : 按置信度排序的误分类样本（至多 top_k_errors 条；
      传 None 则保留全部）
    - predictions : keep_predictions=True 时额外给出
      {"probs": [N,C] float32, "targets": [N] int64}，供错误案例分析/校准分析

    progress : False 静默；True 打印每批进度；或回调 fn(batch_idx, n_batches)。
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)

    acc = MetricAccumulator(num_classes=num_classes)
    cases: List[Dict] = []
    probs_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    n_batches = len(data_loader) if hasattr(data_loader, "__len__") else None
    global_offset = 0

    with torch.inference_mode():
        for i, (images, targets) in enumerate(data_loader):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]  # 统一约定：元组输出取第一项（蒸馏模式）
            logits = logits.detach().float().cpu()
            targets_cpu = targets.detach().cpu()

            acc.update(logits, targets_cpu)
            # error_cases 的批内 index 换算为评估循环中的全局样本序号
            batch_cases = error_cases(logits, targets_cpu, top_k=None)
            for c in batch_cases:
                c["index"] += global_offset
            cases.extend(batch_cases)
            global_offset += int(len(targets_cpu))

            if keep_predictions:
                probs_all.append(F.softmax(logits, dim=1).numpy().astype(np.float32))
                targets_all.append(targets_cpu.numpy().astype(np.int64))

            if progress:
                if callable(progress):
                    progress(i, n_batches)
                elif n_batches is not None:
                    print(f"[evaluate] batch {i + 1}/{n_batches}", flush=True)

    result = acc.compute()
    # 跨批排序后按置信度取 top-k（错误案例分析接口）
    cases.sort(key=lambda c: c["prob"], reverse=True)
    result["error_cases"] = cases[:top_k_errors] if top_k_errors is not None else cases
    if keep_predictions:
        result["predictions"] = {
            "probs": np.concatenate(probs_all, axis=0),
            "targets": np.concatenate(targets_all, axis=0),
        }
    return result
