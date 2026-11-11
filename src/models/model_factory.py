"""统一模型构建入口（docs/model-design.md §3）。

约定：
- 输入 [B, 3, H, W]（H=W 正方形），输出 [B, num_classes] logits（无 softmax，直接配 CE）；
- EfficientViM 直接实例化，不走 timm 注册表；恒从零训练（实验设计③）；
- torchvision 基线（resnet18 / mobilenet_v3_small）委托队友模块 src.models.baselines
  的 build_baseline（单一事实来源，含跨版本权重枚举兼容）；本文件只做分发与别名；
- 模型本身尺寸无关，输入分辨率由训练配置决定（实验设计①：已定 64×64，docs §6）；
- "mobilenetv3_small" 与 "mobilenet_v3_small" 均接受（别名，指向同一构建器）。
"""

import torch

from .baselines import build_baseline
from .efficientvim import (
    EfficientViM_M1,
    EfficientViM_M2,
    EfficientViM_M3,
    EfficientViM_M4,
)

__all__ = ["build_model"]

# EfficientViM 系列（含消融开关 hsm_mode，见 efficientvim.py 模块文档）
_EFFICIENTVIM_FACTORIES = {
    "efficientvim_m1": EfficientViM_M1,
    "efficientvim_m2": EfficientViM_M2,
    "efficientvim_m3": EfficientViM_M3,
    "efficientvim_m4": EfficientViM_M4,
}

_BASELINES = ("resnet18", "mobilenet_v3_small")
_BASELINE_ALIASES = {"mobilenetv3_small": "mobilenet_v3_small"}

_AVAILABLE = sorted(_EFFICIENTVIM_FACTORIES) + sorted(
    set(_BASELINES) | set(_BASELINE_ALIASES))


def build_model(
    model_name: str,           # "efficientvim_m1" | "resnet18" | "mobilenet_v3_small"（含别名）
    num_classes: int = 100,
    pretrained: bool = False,  # 仅对 torchvision 基线有意义；EfficientViM 恒从零训练
    hsm_mode: str = "hsm",     # EfficientViM 消融开关："hsm" | "none"(α) | "uniform_state"(β)
    **kwargs,                  # 透传（embed_dim/depths/state_dim/uniform_state_dim 等）
) -> torch.nn.Module:
    name = str(model_name).strip().lower()
    name = _BASELINE_ALIASES.get(name, name)  # mobilenetv3_small → mobilenet_v3_small

    if name in _EFFICIENTVIM_FACTORIES:
        if pretrained:
            raise ValueError(
                "EfficientViM 恒从零训练（实验设计③），不支持 pretrained=True；"
                "官方 ImageNet 预训练权重与 CIFAR-100 头也不兼容")
        return _EFFICIENTVIM_FACTORIES[name](
            num_classes=num_classes, hsm_mode=hsm_mode, **kwargs)

    if name in _BASELINES:
        if hsm_mode != "hsm":
            raise ValueError("hsm_mode 消融开关仅对 EfficientViM 有效，基线模型不接受该参数")
        return build_baseline(name, num_classes=num_classes, pretrained=pretrained, **kwargs)

    raise ValueError(
        f"未知 model_name: {model_name!r}；可选：{', '.join(_AVAILABLE)}")
