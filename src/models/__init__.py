"""模型模块：适配版 EfficientViM + 统一构建入口。

用法：
    from src.models import build_model
    model = build_model("efficientvim_m1", num_classes=100)          # 完整 HSM
    model = build_model("efficientvim_m1", hsm_mode="none")          # 消融 α：去 HSM
    model = build_model("efficientvim_m1", hsm_mode="uniform_state") # 消融 β：去层级 state_dim
    model = build_model("resnet18")                                   # torchvision 基线
"""

from .efficientvim import (
    HSMSSD,
    EfficientViM,
    EfficientViM_M1,
    EfficientViM_M2,
    EfficientViM_M3,
    EfficientViM_M4,
    EfficientViMBlock,
    EfficientViMStage,
)
from .model_factory import build_model

__all__ = [
    "build_model",
    "HSMSSD",
    "EfficientViM",
    "EfficientViMBlock",
    "EfficientViMStage",
    "EfficientViM_M1",
    "EfficientViM_M2",
    "EfficientViM_M3",
    "EfficientViM_M4",
]
