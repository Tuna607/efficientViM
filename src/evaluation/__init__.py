"""评测指标模块（模块 B / 数据与评测负责人）。

统一接口约定 v1：
- 指标函数接受统一模型输出：logits [B, C]（未归一化）、targets [B]（int64 类标签）。
- 提供纯函数（单批计算）+ MetricAccumulator（跨批累积）+ evaluate_model
  （对统一格式模型做完整评估）三种用法。
- 错误案例接口：按预测置信度排序的误分类样本列表，供后续错误案例分析。
"""
from .metrics import (
    MetricAccumulator,
    accuracy,
    confusion_matrix,
    error_cases,
    evaluate_model,
    per_class_accuracy,
)

__all__ = [
    "MetricAccumulator",
    "accuracy",
    "confusion_matrix",
    "error_cases",
    "evaluate_model",
    "per_class_accuracy",
]
