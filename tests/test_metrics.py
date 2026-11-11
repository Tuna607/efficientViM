# -*- coding: utf-8 -*-
"""评测指标模块测试（人工构造小样本，逐项核对期望值）。"""
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation import (
    MetricAccumulator,
    accuracy,
    confusion_matrix,
    error_cases,
    evaluate_model,
    per_class_accuracy,
)

# 手工构造：4 样本 4 类
# 样本0 pred0(对) / 样本1 pred1(对) / 样本2 pred2(对) / 样本3 pred1(错, 真值2)
LOGITS = torch.tensor(
    [
        [40.0, 1.0, 2.0, 3.0],
        [1.0, 40.0, 2.0, 3.0],
        [1.0, 2.0, 40.0, 3.0],
        [1.0, 40.0, 20.0, 3.0],
    ]
)
TARGETS = torch.tensor([0, 1, 2, 2])


# ---------------------------------------------------------------------------
# 纯函数
# ---------------------------------------------------------------------------

def test_accuracy_top1_and_topk():
    assert accuracy(LOGITS, TARGETS, topk=(1,)) == pytest.approx([0.75])
    assert accuracy(LOGITS, TARGETS, topk=(1, 2)) == pytest.approx([0.75, 1.0])


def test_per_class_accuracy():
    per_cls = per_class_accuracy(LOGITS, TARGETS, num_classes=4)
    assert per_cls[0] == pytest.approx(1.0)   # 类0: 1/1
    assert per_cls[1] == pytest.approx(1.0)   # 类1: 1/1
    assert per_cls[2] == pytest.approx(0.5)   # 类2: 1/2（样本3 错分为类1）
    assert np.isnan(per_cls[3])               # 类3 未出现 → NaN


def test_confusion_matrix():
    cm = confusion_matrix(LOGITS, TARGETS, num_classes=4)
    expected = np.array(
        [
            [1, 0, 0, 0],  # 真值0 全对
            [0, 1, 0, 0],  # 真值1 全对
            [0, 1, 1, 0],  # 真值2 → 1 个错分为1，1 个正确
            [0, 0, 0, 0],
        ]
    )
    assert np.array_equal(cm, expected)
    # 归一化：按真实类
    cm_true = confusion_matrix(LOGITS, TARGETS, num_classes=4, normalize="true")
    assert cm_true[2, 1] == pytest.approx(0.5)
    assert cm_true[2, 2] == pytest.approx(0.5)
    assert np.isnan(cm_true[3]).all()
    # 非法参数
    with pytest.raises(ValueError):
        confusion_matrix(LOGITS, TARGETS, num_classes=4, normalize="bad")


def test_error_cases_contents_and_order():
    cases = error_cases(LOGITS, TARGETS)
    assert len(cases) == 1
    c = cases[0]
    assert c["index"] == 3 and c["true"] == 2 and c["pred"] == 1
    # softmax([1,40,20,3]) 的最高概率是类1（float32 下可能恰好取到 1.0）
    assert c["prob"] > c["true_prob"]
    assert 0.0 < c["prob"] <= 1.0


def test_error_cases_sorted_by_confidence():
    logits = torch.tensor(
        [
            [100.0, 0.0, 0.0],    # 对
            [10.0, 1.0, 9.0],     # 错: pred0(中等置信) true2
            [5.0, 9.0, 10.0],     # 对
            [9.0, 100.0, 1.0],    # 错: pred1(高置信) true0
        ]
    )
    targets = torch.tensor([0, 2, 2, 0])
    cases = error_cases(logits, targets)
    assert [c["index"] for c in cases] == [3, 1]  # 置信度高者在前
    assert cases[0]["prob"] >= cases[1]["prob"]


def test_input_validation():
    with pytest.raises(ValueError):
        accuracy(torch.randn(4), TARGETS)  # logits 非二维
    with pytest.raises(ValueError):
        accuracy(LOGITS, TARGETS[:3])  # batch 不匹配
    with pytest.raises(ValueError):
        accuracy(torch.randn(0, 4), torch.zeros(0, dtype=torch.long))  # 空批
    with pytest.raises(ValueError):
        accuracy(LOGITS, TARGETS, topk=(5,))  # topk 超过类别数
    with pytest.raises(ValueError):
        per_class_accuracy(LOGITS, torch.tensor([0, 1, 2, 4]))  # 标签越界
    with pytest.raises(TypeError):
        accuracy(LOGITS, TARGETS.float())  # 标签应为整型


# ---------------------------------------------------------------------------
# 累积器
# ---------------------------------------------------------------------------

def test_accumulator_matches_single_batch():
    acc = MetricAccumulator(num_classes=4)
    acc.update(LOGITS[:2], TARGETS[:2])
    acc.update(LOGITS[2:], TARGETS[2:])
    r = acc.compute()
    assert r["num_samples"] == 4
    assert r["top1"] == pytest.approx(0.75)
    assert r["top5"] == pytest.approx(1.0)
    assert r["per_class_accuracy"][1] == pytest.approx(1.0)
    assert np.array_equal(
        r["confusion_matrix"],
        confusion_matrix(LOGITS, TARGETS, num_classes=4),
    )
    # 宏平均 = nanmean([1, 1, 0.5, nan]) = 5/6
    assert r["macro_accuracy"] == pytest.approx(5.0 / 6.0)


def test_accumulator_reset_and_empty():
    acc = MetricAccumulator(num_classes=4)
    with pytest.raises(RuntimeError):
        acc.compute()  # 未 update 即 compute
    acc.update(LOGITS, TARGETS)
    acc.reset()
    with pytest.raises(RuntimeError):
        acc.compute()  # reset 后同样视为空


def test_accumulator_class_count_mismatch():
    acc = MetricAccumulator(num_classes=5)
    with pytest.raises(ValueError):
        acc.update(LOGITS, TARGETS)


# ---------------------------------------------------------------------------
# evaluate_model（统一模型输出格式）
# ---------------------------------------------------------------------------

class _DummyModel(nn.Module):
    """按评估顺序返回固定 logits 的假模型（跨批次按全局样本序号对齐）。

    模拟真实模型的顺序前向：第 k 次调用返回 LOGITS[offset : offset+n]，
    offset 随调用推进，与 DataLoader 顺序流出的样本一一对应。
    """

    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", logits)
        self._offset = 0

    def forward(self, x):
        n = x.shape[0]
        z = self.logits[self._offset : self._offset + n]
        self._offset += n
        return z


class _TupleModel(_DummyModel):
    """返回 (logits, logits) 元组（蒸馏模式），约定取第一项。"""

    def forward(self, x):
        z = super().forward(x)
        return z, z


def _make_loader(batch_size=2):
    data = torch.randn(4, 3, 32, 32)
    return DataLoader(TensorDataset(data, TARGETS), batch_size=batch_size)


def test_evaluate_model_basic():
    model = _DummyModel(LOGITS)
    result = evaluate_model(model, _make_loader(), device="cpu", num_classes=4)
    assert result["num_samples"] == 4
    assert result["top1"] == pytest.approx(0.75)
    assert result["top5"] == pytest.approx(1.0)
    # 错误案例跨批全局序号：唯一错误样本是第 4 个（index=3）
    assert len(result["error_cases"]) == 1
    assert result["error_cases"][0]["index"] == 3
    assert result["error_cases"][0]["true"] == 2
    assert result["error_cases"][0]["pred"] == 1


def test_evaluate_model_tuple_output():
    result = evaluate_model(_TupleModel(LOGITS), _make_loader(), device="cpu",
                            num_classes=4)
    assert result["top1"] == pytest.approx(0.75)


def test_evaluate_model_keep_predictions():
    result = evaluate_model(_DummyModel(LOGITS), _make_loader(batch_size=1),
                            device="cpu", num_classes=4, keep_predictions=True,
                            top_k_errors=None)
    preds = result["predictions"]
    assert preds["probs"].shape == (4, 4)
    assert preds["targets"].shape == (4,)
    assert np.allclose(preds["probs"].sum(axis=1), 1.0)
    assert len(result["error_cases"]) == 1  # top_k_errors=None → 全部错误


def test_evaluate_model_top_k_errors_cap():
    # 4 样本里制造 2 个错误（置信度不同）
    logits = torch.tensor(
        [
            [100.0, 0.0, 0.0],
            [10.0, 1.0, 9.0],
            [5.0, 9.0, 10.0],
            [9.0, 100.0, 1.0],
        ]
    )
    targets = torch.tensor([0, 2, 2, 0])
    loader = DataLoader(TensorDataset(torch.randn(4, 3, 8, 8), targets), batch_size=4)
    result = evaluate_model(_DummyModel(logits), loader, device="cpu",
                            num_classes=3, top_k_errors=1)
    assert len(result["error_cases"]) == 1
    assert result["error_cases"][0]["index"] == 3  # 置信度最高的错误
