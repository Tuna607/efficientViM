# -*- coding: utf-8 -*-
"""基线模型模块（torchvision 实现）。

职责（模块 B 第三部分）：
1. ResNet-18、MobileNetV3-Small 的构建（torchvision 官方实现，分类头替换为 100 类）。
2. 统一输入输出接口：输入 [B, 3, H, W]（H=W 任意，内部自适应池化），输出 [B, 100]。
3. 统一构建接口 build_baseline(name, num_classes=100, ...)。

注意事项：
- 本模块**不自行启动正式训练**（等全组统一训练框架与实验配置）。
- 不修改 torchvision 官方 stem：ResNet-18 保留 7×7/stride=2 卷积、MobileNetV3-Small
  保留全部 stem/中间层，仅替换最后的分类头；这样两个基线都是"官方结构+官方默认
  初始化"，全组一致、可复现。
- 输入分辨率未拍板（32 或 64 待定）：两个模型都是全卷积+自适应池化，任何方形
  输入都可前向，实验配置的 img_size 由 src/data 模块统一传入。

统一构建入口约定（v1，供整合用）：
    build_baseline("resnet18" | "mobilenet_v3_small", num_classes=100)
最终的统一入口建议（待全组确认后实现，可放在本包 __init__.py）：
    def build_model(name, num_classes=100, **kw):
        if name in BASELINE_MODELS: return build_baseline(name, num_classes, **kw)
        if name in EFFICIENTVIM_MODELS: return <队友的 EfficientViM 构建函数>(...)
"""
from __future__ import annotations

from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torchvision
from torchvision import models

__all__ = [
    "BASELINE_MODELS",
    "build_baseline",
    "build_resnet18",
    "build_mobilenet_v3_small",
    "count_parameters",
]

BASELINE_MODELS = ("resnet18", "mobilenet_v3_small")


def _torchvision_weights(model_name: str):
    """跨 torchvision 版本取官方 ImageNet 预训练权重枚举（0.13~0.29 通用）。"""
    if model_name == "resnet18":
        cls = getattr(models, "ResNet18_Weights", None)
        return cls.IMAGENET1K_V1 if cls is not None else None
    if model_name == "mobilenet_v3_small":
        cls = getattr(models, "MobileNet_V3_Small_Weights", None)
        return cls.IMAGENET1K_V1 if cls is not None else None
    raise ValueError(f"未知模型名: {model_name}")


def build_resnet18(
    num_classes: int = 100,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    """构建 ResNet-18（torchvision 官方结构，替换分类头）。

    输入 [B,3,H,W] -> 输出 [B, num_classes]（logits）。
    kwargs 中不支持的项会被忽略（保证统一构建接口的兼容性）。
    """
    weights = _torchvision_weights("resnet18") if pretrained else None
    model = torchvision.models.resnet18(weights=weights, **kwargs)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_mobilenet_v3_small(
    num_classes: int = 100,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    """构建 MobileNetV3-Small（torchvision 官方结构，替换分类头）。

    输入 [B,3,H,W] -> 输出 [B, num_classes]（logits）。
    """
    weights = _torchvision_weights("mobilenet_v3_small") if pretrained else None
    model = torchvision.models.mobilenet_v3_small(weights=weights, **kwargs)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


_BUILDERS: Dict[str, object] = {
    "resnet18": build_resnet18,
    "mobilenet_v3_small": build_mobilenet_v3_small,
}


def build_baseline(
    name: str,
    num_classes: int = 100,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    """统一的基线模型构建接口。

    参数
    ----
    name : "resnet18" | "mobilenet_v3_small"（未知名称抛 ValueError）。
    num_classes : 分类头输出维度（CIFAR-100 为 100）。
    pretrained : 是否加载 ImageNet 预训练权重（CIFAR 复现默认 False，
                 团队 Mac 环境下载权重需网络；仅做对比实验时才开启）。

    返回
    ----
    nn.Module：输入 [B,3,H,W]、输出 [B,num_classes] 的模型（train 模式）。
    """
    if name not in _BUILDERS:
        raise ValueError(
            f"未知基线模型 '{name}'，可选: {sorted(_BUILDERS.keys())}"
        )
    return _BUILDERS[name](num_classes=num_classes, pretrained=pretrained, **kwargs)


def count_parameters(model: nn.Module) -> int:
    """可训练参数量（效率统计用）。"""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
